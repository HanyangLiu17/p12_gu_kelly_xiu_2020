"""Bounded-memory WRDS extraction with append-only, auditable checkpoints.

Only parts accompanied by a complete JSON receipt count as downloaded. Failed
parts are retained for diagnosis, and never silently deleted or overwritten.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .wrds_access import inspect_source


def arrow_schema(source, column_types):
    """Use database types, so an all-null first batch cannot corrupt the schema."""
    types = {
        "smallint": pa.int16(), "integer": pa.int32(), "bigint": pa.int64(),
        "real": pa.float32(), "double precision": pa.float64(), "numeric": pa.float64(),
        "decimal": pa.float64(), "date": pa.date32(), "boolean": pa.bool_(),
        "timestamp without time zone": pa.timestamp("us"),
        "timestamp with time zone": pa.timestamp("us", tz="UTC"),
        "character varying": pa.string(), "character": pa.string(), "text": pa.string(),
    }
    unsupported = {name: column_types[name] for name in source.columns
                   if column_types[name] not in types}
    if unsupported:
        raise ValueError(f"Unsupported WRDS column types: {unsupported}")
    return pa.schema([(name, types[column_types[name]]) for name in source.columns])


def query_spec(source, year=None):
    """Build parameterized date filters; table and fields are checked-in constants."""
    predicates, params = [], []
    if source.date_column:
        if year is None or not 1900 <= year <= 2100:
            raise ValueError("Dated sources require a valid extraction year.")
        predicates.append(f"{source.date_column} >= %s AND {source.date_column} < %s")
        params.extend([date(year, 1, 1), date(year + 1, 1, 1)])
    elif year is not None:
        raise ValueError("Undated source snapshots must not be mislabeled as one year.")
    if source.filters:
        predicates.append(source.filters)
    query = f"SELECT {', '.join(source.columns)} FROM {source.table}"
    if predicates:
        query += " WHERE " + " AND ".join(f"({p})" for p in predicates)
    identity = {"query": query, "params": [str(p) for p in params], "format_version": 1}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return query, tuple(params), fingerprint


def completed_receipt(directory, fingerprint):
    """Resume only matching complete parts, checking the Parquet footer/row count."""
    matches = []
    for path in sorted(Path(directory).glob("receipt_*.json")):
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            # A process may have stopped while writing its receipt. Retain it.
            continue
        if receipt.get("query_sha256") != fingerprint or receipt.get("complete") is not True:
            continue
        filename = receipt.get("file", "")
        if not filename or Path(filename).name != filename:
            raise ValueError(f"Invalid receipt file path: {path}")
        part = Path(directory) / filename
        if not part.is_file() or part.stat().st_size != receipt["file_bytes"]:
            raise ValueError(f"Completed raw part is missing or changed: {part}")
        if pq.ParquetFile(part).metadata.num_rows != receipt["rows"]:
            raise ValueError(f"Raw part row count differs from its receipt: {part}")
        matches.append(receipt)
    if len(matches) > 1:
        raise ValueError(f"Multiple complete parts for one query in {directory}; resolve explicitly.")
    return matches[0] if matches else None


def extract_partition(connection, source, directory, year=None, fetch_size=20_000,
                      source_info=None):
    """Stream rows from a server-side cursor; no full history is loaded into memory."""
    if fetch_size < 1:
        raise ValueError("fetch_size must be positive.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    query, params, fingerprint = query_spec(source, year)
    previous = completed_receipt(directory, fingerprint)
    if previous is not None:
        return {**previous, "resumed": True}
    source_info = source_info or inspect_source(connection, source)
    if not source_info["ok"]:
        raise ValueError(f"Source check failed: {source_info}")
    schema = arrow_schema(source, source_info["column_types"])
    token = uuid.uuid4().hex
    path = directory / f"part_{token}.parquet"
    started = datetime.now(timezone.utc).isoformat()
    rows = 0
    # Exclusive creation protects all earlier files, including failed attempts.
    with path.open("xb") as stream, pq.ParquetWriter(stream, schema, compression="zstd") as writer:
        with connection:
            with connection.cursor() as settings_cursor:
                settings_cursor.execute("SET LOCAL statement_timeout = '30min'")
            with connection.cursor(name=f"p12_{token}") as cursor:
                cursor.itersize = fetch_size
                cursor.execute(query, params)
                while True:
                    batch = cursor.fetchmany(fetch_size)
                    if not batch:
                        break
                    frame = pd.DataFrame.from_records(batch, columns=source.columns, coerce_float=True)
                    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False, safe=True)
                    writer.write_table(table)
                    rows += len(batch)
    if pq.ParquetFile(path).metadata.num_rows != rows:
        raise RuntimeError(f"Parquet footer verification failed: {path}")
    receipt = {
        "complete": True, "table": source.table, "year": year,
        "file": path.name, "file_bytes": path.stat().st_size, "rows": rows,
        "query_sha256": fingerprint, "query": query, "params": [str(p) for p in params],
        "columns": list(source.columns), "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "source_latest_date_at_pull": source_info.get("latest_date"),
    }
    with (directory / f"receipt_{token}.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
    return {**receipt, "resumed": False}
