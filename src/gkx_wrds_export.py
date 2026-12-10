"""Export a local GKX snapshot from WRDS with explicit connection opt-in."""

import argparse
import getpass
import hashlib
import json
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import date
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from gkx_accounting_features import _ANNUAL_FIELDS, _QUARTERLY_FIELDS

WRDS_HOST = "wrds-pgdata.wharton.upenn.edu"
WRDS_PORT = 9737


@dataclass(frozen=True)
class Pull:
    """SQL and Arrow schema for one input."""

    sql: str
    fields: dict
    by_year: bool = True


def _catalog(connection):
    """Read accessible column definitions before picking release-specific views."""
    schemas = (
        "crsp",
        "crspm",
        "crspa",
        "crsp_a_stock",
        "crsp_a_indexes",
        "crsp_a_ccm",
        "comp",
    )
    with connection.cursor() as cursor:
        cursor.execute(
            "select table_schema, table_name, column_name "
            "from information_schema.columns "
            "where table_schema in %s",
            (schemas,),
        )
        columns = {}
        for schema, table, column in cursor:
            columns.setdefault(f"{schema}.{table}", set()).add(column)
    return columns


def _resolve(catalog, candidates, fields):
    missing = set(fields)
    for name in candidates:
        columns = catalog.get(name, set())
        if missing <= columns and columns:
            return name
    raise RuntimeError(
        f"WRDS catalog lacks a supported view for {', '.join(candidates)} "
        f"with {', '.join(fields)}"
    )


def _column(columns, *possibilities):
    return next((name for name in possibilities if name in columns), None)


def _security_query(catalog, period):
    """Build monthly or daily CIZ SQL using date-valid security metadata."""
    prefix = "mth" if period == "monthly" else "dly"
    table = "msf_v2" if period == "monthly" else "dsf_v2"
    schema_order = ("crsp", "crspm", "crsp_a_stock", "crspa")
    date_col, ret_col, price_col, volume_col = (
        prefix + tag for tag in ("caldt", "ret", "prc", "vol")
    )
    relation = _resolve(
        catalog,
        [f"{schema}.{table}" for schema in schema_order],
        ("permno", date_col, ret_col, price_col, volume_col, "shrout"),
    )
    base = [
        "s.permno::bigint as permno",
        f"s.{date_col} as date",
        f"s.{ret_col}::float8 as ret",
        f"abs(s.{price_col})::float8 as price",
        f"s.{volume_col}::float8 as volume",
        "s.shrout::float8 * 1000 as shares",
    ]
    fields = {
        "permno": pa.int64(),
        "date": pa.date32(),
        "ret": pa.float64(),
        "price": pa.float64(),
        "volume": pa.float64(),
        "shares": pa.float64(),
    }
    if period == "daily":
        cols = catalog[relation]
        high = _column(cols, "dlyhigh", "askhi")
        low = _column(cols, "dlylow", "bidlo")
        bid = _column(cols, "dlybid", "bid")
        ask = _column(cols, "dlyask", "ask")
        if not ((high and low) or (bid and ask)):
            raise RuntimeError(
                f"{relation} lacks daily high/low or bid/ask columns required for spread"
            )
        extra_select = []
        extra_fields = {}
        for alias, col in (
            ("high", high),
            ("low", low),
            ("bid", bid),
            ("ask", ask),
        ):
            if col:
                extra_select.append(f"s.{col}::float8 as {alias}")
                extra_fields[alias] = pa.float64()
        for flag in ("dlyprcflg",):
            if flag in cols:
                extra_select.append(f"s.{flag}::text as {flag}")
                extra_fields[flag] = pa.string()
        select = ", ".join([*base, *extra_select])
        return Pull(
            f"select {select} from {relation} s "
            f"where s.{date_col} >= %s and s.{date_col} < %s",
            {**fields, **extra_fields},
        )

    # Separate formation-month active metadata from last-known metadata so
    # terminal/delisting return rows in msf_v2 are never dropped by an inner
    # join when secinfoenddt precedes mthcaldt or when securitytype changes.
    formation_date = f"s.{date_col}"
    metadata_fields = (
        "primaryexch",
        "siccd",
        "securitytype",
        "securitysubtype",
        "sharetype",
        "usincflg",
    )
    metadata = _resolve(
        catalog,
        [f"{schema}.stksecurityinfohist" for schema in schema_order],
        ("permno", "secinfostartdt", "secinfoenddt", *metadata_fields),
    )
    meta_cols = catalog[metadata]
    rel_cols = catalog[relation]
    optional_meta = [
        name
        for name in (
            "issuertype",
            "naics",
            "permco",
            "conditionaltype",
            "tradingstatusflg",
        )
        if name in meta_cols
    ]
    selected_meta = (*metadata_fields, *optional_meta, "secinfostartdt", "secinfoenddt")
    members = _resolve(
        catalog,
        (
            "crsp_a_indexes.dsp500list_v2",
            "crsp.dsp500list_v2",
            "crsp_a_indexes.dsp500list",
            "crsp.dsp500list",
        ),
        ("permno",),
    )
    cols = catalog[members]
    member_start = _column(cols, "mbrstartdt", "start")
    member_end = _column(cols, "mbrenddt", "ending", "end")
    if member_start is None or member_end is None:
        raise RuntimeError(f"{members} lacks recognized S&P membership dates")

    issuer_check = (
        " and h.issuertype in ('ACOR', 'CORP')"
        if "issuertype" in meta_cols
        else ""
    )
    exch_expr = "upper(h.primaryexch)"
    sic_raw = "trim(h.siccd::text)"
    select_parts = [
        *base,
        f"abs(s.{price_col})::float8 * s.shrout::float8 / 1000 as market_cap",
        f"case {exch_expr} when 'N' then 1 when 'A' then 2 "
        "when 'Q' then 3 else 0 end as exchcd",
        f"case when {sic_raw} ~ '^[0-9]+$' then {sic_raw}::int end as siccd",
        f"case when {sic_raw} ~ '^[0-9]+$' then {sic_raw}::int / 100 end as sic2",
        "h.securitytype::text as securitytype",
        "h.securitysubtype::text as securitysubtype",
        "h.sharetype::text as sharetype",
        "h.usincflg::text as usincflg",
        "h.primaryexch::text as primaryexch",
        f"""exists (select 1 from {members} m where m.permno = s.permno
          and m.{member_start} <= s.{date_col}
          and (m.{member_end} >= s.{date_col} or m.{member_end} is null)
          ) as sp500""",
        "coalesce(h.securitytype = 'EQTY' "
        "and h.securitysubtype = 'COM' "
        "and h.sharetype = 'NS' "
        f"and h.usincflg = 'Y'{issuer_check}, false) as ff_eligible",
        f"coalesce(h.secinfoenddt >= {formation_date} or (h.secinfostartdt is not null and h.secinfoenddt is null), false) as is_active",
        "h.secinfostartdt as secinfostartdt",
        "h.secinfoenddt as secinfoenddt",
    ]
    out_fields = {
        **fields,
        "market_cap": pa.float64(),
        "exchcd": pa.int32(),
        "siccd": pa.int32(),
        "sic2": pa.int32(),
        "securitytype": pa.string(),
        "securitysubtype": pa.string(),
        "sharetype": pa.string(),
        "usincflg": pa.string(),
        "primaryexch": pa.string(),
        "sp500": pa.bool_(),
        "ff_eligible": pa.bool_(),
        "is_active": pa.bool_(),
        "secinfostartdt": pa.date32(),
        "secinfoenddt": pa.date32(),
    }
    for col in optional_meta:
        if col == "permco":
            select_parts.append("h.permco::bigint as permco")
            out_fields["permco"] = pa.int64()
        else:
            select_parts.append(f"h.{col}::text as {col}")
            out_fields[col] = pa.string()
    for col in (
        "mthprcdt",
        "mthprcflg",
        "mthdtflg",
        "mthdelflg",
        "mthretflg",
        "mthcompflg",
        "mthcompsubflg",
    ):
        if col in rel_cols:
            if col == "mthprcdt":
                select_parts.append(f"s.{col} as {col}")
                out_fields[col] = pa.date32()
            else:
                select_parts.append(f"s.{col}::text as {col}")
                out_fields[col] = pa.string()

    meta_select = ", ".join(selected_meta)
    select = ", ".join(select_parts)
    return Pull(
        f"""
        select {select}
        from {relation} s
        left join lateral (
            select {meta_select}
            from {metadata} h
            where h.permno = s.permno and h.secinfostartdt <= {formation_date}
            order by h.secinfostartdt desc, h.secinfoenddt desc nulls first
            limit 1
        ) h on true
        where s.{date_col} >= %s and s.{date_col} < %s
        """,
        out_fields,
    )


def _delist_query(catalog):
    """Export CRSP CIZ stkdelists when available for exact terminal reconciliation."""
    schema_order = ("crsp", "crspm", "crsp_a_stock", "crspa")
    candidates = [f"{schema}.stkdelists" for schema in schema_order]
    relation = dt_col = ret_col = None
    for name in candidates:
        cols = catalog.get(name, set())
        dt = _column(cols, "delistingdt", "deldt", "dlstdt")
        ret = _column(cols, "delret", "dlret")
        if "permno" in cols and dt and ret:
            relation, dt_col, ret_col = name, dt, ret
            break
    if relation is None:
        return None
    cols = catalog[relation]
    select_parts = ["d.permno::bigint as permno", f"d.{dt_col} as delistingdt"]
    fields = {"permno": pa.int64(), "delistingdt": pa.date32()}
    if "deldlydt" in cols:
        select_parts.append("d.deldlydt as deldlydt")
        fields["deldlydt"] = pa.date32()
    select_parts.append(f"d.{ret_col}::float8 as delret")
    fields["delret"] = pa.float64()
    for name in (
        "delretmisstype",
        "delactiontype",
        "delstatustype",
        "delreasontype",
    ):
        if name in cols:
            select_parts.append(f"d.{name}::text as {name}")
            fields[name] = pa.string()
    return Pull(
        f"select {', '.join(select_parts)} from {relation} d "
        f"where d.{dt_col} >= %s and d.{dt_col} < %s",
        fields,
        by_year=False,
    )


def _fundamentals(catalog, quarterly):
    table = "comp.fundq" if quarterly else "comp.funda"
    currency = "curcdq" if quarterly else "curcd"
    primary_column = "atq" if quarterly else "at"
    required = [
        "gvkey",
        "datadate",
        currency,
        "indfmt",
        "datafmt",
        "popsrc",
        "consol",
        primary_column,
    ]
    if quarterly:
        required.append("rdq")
    _resolve(catalog, [table], required)
    cols = catalog[table]
    numeric = [
        x
        for x in (_QUARTERLY_FIELDS if quarterly else _ANNUAL_FIELDS)
        if x not in ("ear", "aeavol")
    ]
    missing = sorted(set(numeric) - cols)
    if missing:
        raise RuntimeError(
            f"{table} lacks required Compustat fields: {', '.join(missing)}"
        )
    values = [f"f.{name}::float8 as {name}" for name in numeric]
    dates = [
        "f.gvkey::text as gvkey",
        "f.datadate",
        "f.rdq as rdq" if "rdq" in cols else "null::date as rdq",
        f"f.{currency}::text as {currency}",
    ]
    fields = {
        "gvkey": pa.string(),
        "datadate": pa.date32(),
        "rdq": pa.date32(),
        currency: pa.string(),
    }
    company_join = ""
    if not quarterly:
        fiscal = _column(cols, "fyear")
        fyr = _column(cols, "fyr")
        sic = _column(cols, "sich")
        naics = _column(cols, "naicsh")
        for name, col in (("fyear", fiscal), ("sic", sic), ("naics", naics)):
            dates.append(f"f.{col}::text as {name}" if col else f"null::text as {name}")
            fields[name] = pa.string()
        if fyr:
            dates.append(f"f.{fyr}::int4 as fyr")
            fields["fyr"] = pa.int32()
        company_cols = catalog.get("comp.company", set())
        if {"gvkey", "sic", "naics"} <= company_cols:
            company_join = " left join comp.company c on c.gvkey = f.gvkey"
            dates.append("c.sic::text as company_sic")
            dates.append("c.naics::text as company_naics")
            fields["company_sic"] = pa.string()
            fields["company_naics"] = pa.string()
    else:
        for col in ("fyearq", "fqtr", "fyr"):
            if col in cols:
                dates.append(f"f.{col}::int4 as {col}")
                fields[col] = pa.int32()
    sql = f"""
        select {", ".join([*dates, *values])}
        from {table} f{company_join}
        where f.datadate >= %s and f.datadate < %s
            and f.indfmt = 'INDL' and f.datafmt = 'STD'
            and f.popsrc = 'D' and f.consol = 'C' and f.{currency} = 'USD'
        """
    return (
        Pull(sql, {**fields, **dict.fromkeys(numeric, pa.float64())}, by_year=False),
        missing,
    )


def _other_queries(catalog):
    links = _resolve(
        catalog,
        ("crsp.ccmxpf_lnkhist", "crsp_a_ccm.ccmxpf_lnkhist"),
        ("lpermno", "gvkey", "linkdt", "linkenddt", "linkprim", "linktype"),
    )
    link_pull = Pull(
        f"""
        select distinct lpermno::bigint as permno, gvkey::text as gvkey,
                        linkdt, linkenddt, linkprim, linktype
        from {links}
        where lpermno is not null and linktype in ('LC', 'LU')
            and linkprim in ('P', 'C')
            and (linkenddt >= %s or linkenddt is null)
            and (linkdt < %s or linkdt is null)
        """,
        {
            "permno": pa.int64(),
            "gvkey": pa.string(),
            "linkdt": pa.date32(),
            "linkenddt": pa.date32(),
            "linkprim": pa.string(),
            "linktype": pa.string(),
        },
        by_year=False,
    )

    candidates = (
        ("crsp.wrds_dailyindexret_query", ("dlycaldt", "caldt", "date")),
        ("crsp_a_indexes.wrds_dailyindexret_query", ("dlycaldt", "caldt", "date")),
        ("crsp.dsi", ("date", "caldt")),
        ("crsp_a_indexes.dsi", ("date", "caldt")),
    )
    for table, dates in candidates:
        cols = catalog.get(table, set())
        day = _column(cols, *dates)
        if day and "ewretd" in cols:
            return link_pull, Pull(
                f"select {day} as date, ewretd::float8 as market_ret from {table} "
                f"where {day} >= %s and {day} < %s",
                {"date": pa.date32(), "market_ret": pa.float64()},
            )
    raise RuntimeError(
        "WRDS catalog lacks a supported CRSP daily equal-weighted market return view"
    )


def _time_ranges(start, stop, by_year):
    if not by_year:
        yield start, stop
        return
    for year in range(start.year, stop.year + 1):
        lo = max(start, date(year, 1, 1))
        hi = min(stop, date(year + 1, 1, 1))
        if lo < hi:
            yield lo, hi


def _write_slice(connection, path, pull, lo, hi, *, cursor_name):
    """Stream one date range into a Parquet file and return row/date metadata."""
    schema = pa.schema(pull.fields)
    rows_total = 0
    first_day = last_day = None
    date_column = next(
        (
            i
            for i, name in enumerate(pull.fields)
            if name in ("date", "datadate", "delistingdt")
        ),
        None,
    )
    tmp_path = path.with_suffix(".parquet.tmp")
    try:
        with pq.ParquetWriter(tmp_path, schema, compression="zstd") as out:
            with connection.cursor(name=cursor_name) as cursor:
                cursor.execute(pull.sql, (lo, hi))
                while rows := cursor.fetchmany(100_000):
                    arrays = [
                        pa.array(column, type=field.type)
                        for column, field in zip(zip(*rows), schema)
                    ]
                    out.write_table(pa.Table.from_arrays(arrays, schema=schema))
                    rows_total += len(rows)
                    if date_column is not None:
                        first = min(row[date_column] for row in rows)
                        last = max(row[date_column] for row in rows)
                        first_day = (
                            first if first_day is None else min(first_day, first)
                        )
                        last_day = last if last_day is None else max(last_day, last)
        if hasattr(connection, "commit"):
            connection.commit()
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    if rows_total:
        tmp_path.replace(path)
    else:
        tmp_path.unlink(missing_ok=True)
    return {
        "rows": rows_total,
        "first_day": first_day.isoformat() if first_day is not None else None,
        "last_day": last_day.isoformat() if last_day is not None else None,
    }


def _write_pull(connection, path, pull, start, stop):
    """Stream rows into dated row groups with one read-only server cursor."""
    schema = pa.schema(pull.fields)
    rows_total = 0
    first_day = last_day = None
    date_column = next(
        (
            i
            for i, name in enumerate(pull.fields)
            if name in ("date", "datadate", "delistingdt")
        ),
        None,
    )
    with pq.ParquetWriter(path, schema, compression="zstd") as out:
        for lo, hi in _time_ranges(start, stop, pull.by_year):
            with connection.cursor(name=f"p12_{path.stem}") as cursor:
                cursor.execute(pull.sql, (lo, hi))
                while rows := cursor.fetchmany(100_000):
                    arrays = [
                        pa.array(column, type=field.type)
                        for column, field in zip(zip(*rows), schema)
                    ]
                    out.write_table(pa.Table.from_arrays(arrays, schema=schema))
                    rows_total += len(rows)
                    if date_column is not None:
                        first = min(row[date_column] for row in rows)
                        last = max(row[date_column] for row in rows)
                        first_day = (
                            first if first_day is None else min(first_day, first)
                        )
                        last_day = last if last_day is None else max(last_day, last)
            if hasattr(connection, "commit"):
                connection.commit()
    if not rows_total:
        raise RuntimeError(f"No WRDS rows returned for {path.stem}")
    return {
        "rows": rows_total,
        "first_day": first_day,
        "last_day": last_day,
        "sql": pull.sql.strip(),
    }


def _is_connection_error(exc):
    name = type(exc).__name__
    return name in {"OperationalError", "InterfaceError"} or isinstance(
        exc, (ConnectionError, TimeoutError)
    )


def _write_slice_with_retry(
    conn_box, path, pull, lo, hi, *, cursor_name, connect_fn=None, max_retries=3
):
    """Run one slice with automatic reconnect on transient SSL/TCP drops."""
    attempt = 0
    while True:
        try:
            return _write_slice(
                conn_box[0], path, pull, lo, hi, cursor_name=cursor_name
            )
        except Exception as exc:
            if connect_fn is None or not _is_connection_error(exc) or attempt >= max_retries:
                raise
            attempt += 1
            print(
                f"  Connection dropped during {cursor_name} ({lo}..{hi}): {exc}; "
                f"reconnecting (attempt {attempt}/{max_retries})",
                flush=True,
            )
            try:
                conn_box[0].close()
            except Exception:
                pass
            time.sleep(5)
            conn_box[0] = connect_fn()


def _export_pull_resumable(conn_box, staging, key, pull, start, stop, *, connect_fn=None):
    """Export one table into staging, resuming finished tables and yearly shards."""
    target = staging / f"{key}.parquet"
    receipt_path = staging / f"{key}.receipt.json"
    if target.is_file() and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        print(f"Resuming {key} (already complete: {receipt['rows']:,} rows)", flush=True)
        return receipt

    print(f"Exporting {key}", flush=True)
    if not pull.by_year:
        t0 = time.monotonic()
        info = _write_slice_with_retry(
            conn_box,
            target,
            pull,
            start,
            stop,
            cursor_name=f"p12_{key}",
            connect_fn=connect_fn,
        )
        if not info["rows"]:
            raise RuntimeError(f"No WRDS rows returned for {key}")
        receipt = {**info, "sql": pull.sql.strip()}
        receipt_path.write_text(json.dumps(receipt, indent=2, default=str) + "\n")
        print(
            f"  Completed {key}: {receipt['rows']:,} rows in {time.monotonic() - t0:.1f}s",
            flush=True,
        )
        return receipt

    parts_dir = staging / f"{key}_parts"
    parts_dir.mkdir(mode=0o700, exist_ok=True)
    ranges = list(_time_ranges(start, stop, True))
    rows_total = 0
    first_day = last_day = None
    part_paths = []
    for idx, (lo, hi) in enumerate(ranges, start=1):
        tag = f"{lo.isoformat()}_{hi.isoformat()}"
        part_path = parts_dir / f"{tag}.parquet"
        meta_path = parts_dir / f"{tag}.json"
        if meta_path.is_file():
            info = json.loads(meta_path.read_text())
            if info["rows"] == 0 or part_path.is_file():
                rows_total += info["rows"]
                if info["first_day"]:
                    first_day = (
                        info["first_day"]
                        if first_day is None
                        else min(first_day, info["first_day"])
                    )
                if info["last_day"]:
                    last_day = (
                        info["last_day"]
                        if last_day is None
                        else max(last_day, info["last_day"])
                    )
                if info["rows"] > 0:
                    part_paths.append(part_path)
                continue
        t0 = time.monotonic()
        info = _write_slice_with_retry(
            conn_box,
            part_path,
            pull,
            lo,
            hi,
            cursor_name=f"p12_{key}_{lo.year}",
            connect_fn=connect_fn,
        )
        meta_tmp = meta_path.with_suffix(".json.tmp")
        meta_tmp.write_text(json.dumps(info) + "\n")
        meta_tmp.replace(meta_path)
        rows_total += info["rows"]
        if info["first_day"]:
            first_day = (
                info["first_day"]
                if first_day is None
                else min(first_day, info["first_day"])
            )
        if info["last_day"]:
            last_day = (
                info["last_day"]
                if last_day is None
                else max(last_day, info["last_day"])
            )
        if info["rows"] > 0:
            part_paths.append(part_path)
        if key in {"daily", "stocks"}:
            print(
                f"  {key} [{idx}/{len(ranges)}] {lo.year}: "
                f"{info['rows']:,} rows in {time.monotonic() - t0:.1f}s "
                f"(cum {rows_total:,})",
                flush=True,
            )

    if not rows_total:
        raise RuntimeError(f"No WRDS rows returned for {key}")

    schema = pa.schema(pull.fields)
    tmp_target = target.with_suffix(".parquet.tmp")
    try:
        with pq.ParquetWriter(tmp_target, schema, compression="zstd") as writer:
            for part_path in part_paths:
                pf = pq.ParquetFile(part_path)
                for batch in pf.iter_batches(batch_size=250_000):
                    writer.write_batch(batch.cast(schema))
        tmp_target.replace(target)
    except BaseException:
        tmp_target.unlink(missing_ok=True)
        raise

    receipt = {
        "rows": rows_total,
        "first_day": first_day,
        "last_day": last_day,
        "sql": pull.sql.strip(),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, default=str) + "\n")
    shutil.rmtree(parts_dir, ignore_errors=True)
    print(f"  Completed {key}: {rows_total:,} rows merged", flush=True)
    return receipt


def export_snapshot(
    connection, destination, first_return, last_return, *, after=None, connect_fn=None
):
    """Write WRDS inputs as one snapshot with resumable staging and coverage manifest."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Choose an unused snapshot directory: {destination}")
    first = pd.Period(first_return, freq="M")
    last = pd.Period(last_return, freq="M")
    if last < first:
        raise ValueError("The snapshot cutoff precedes the first return month")
    previous_cutoff = pd.Period(after, freq="M") if after else None
    if previous_cutoff is not None and not first <= previous_cutoff < last:
        raise ValueError("The previous snapshot cutoff must be within the study period")
    destination.parent.mkdir(parents=True, exist_ok=True)
    catalog = _catalog(connection)
    if hasattr(connection, "commit"):
        connection.commit()
    annual, missing_annual = _fundamentals(catalog, False)
    quarterly, missing_quarterly = _fundamentals(catalog, True)
    links, market = _other_queries(catalog)
    pulls = {
        "stocks": _security_query(catalog, "monthly"),
        "annual": annual,
        "quarterly": quarterly,
        "links": links,
        "market": market,
    }
    delists = _delist_query(catalog)
    if delists is not None:
        pulls["delists"] = delists
    pulls["daily"] = _security_query(catalog, "daily")
    market_start = date(first.year - 4, 1, 1)
    stops = (last + 1).start_time.date()

    spec = {
        "first_return": str(first),
        "requested_last_month": str(last),
        "after_month": str(previous_cutoff) if previous_cutoff is not None else None,
        "sql_sha256": hashlib.sha256(
            json.dumps(
                {k: p.sql.strip() for k, p in pulls.items()}, sort_keys=True
            ).encode()
        ).hexdigest(),
    }
    staging = destination.parent / f".{destination.name}.staging"
    spec_path = staging / "export_spec.json"
    if staging.exists():
        if spec_path.is_file() and json.loads(spec_path.read_text()) == spec:
            print(f"Resuming existing WRDS staging directory: {staging}", flush=True)
        else:
            shutil.rmtree(staging)
    staging.mkdir(mode=0o700, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")

    conn_box = [connection]
    results = {}
    for key, pull in pulls.items():
        start = date(1900, 1, 1) if key in {"annual", "quarterly"} else market_start
        if previous_cutoff is not None and key != "links":
            start = (previous_cutoff + 1).start_time.date()
        results[key] = _export_pull_resumable(
            conn_box, staging, key, pull, start, stops, connect_fn=connect_fn
        )
    manifest = {
        "requested_last_month": str(last),
        "after_month": (
            str(previous_cutoff) if previous_cutoff is not None else None
        ),
        "inputs": results,
        "missing_annual_fields": missing_annual,
        "missing_quarterly_fields": missing_quarterly,
    }
    (staging / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n"
    )
    spec_path.unlink(missing_ok=True)
    for receipt_file in staging.glob("*.receipt.json"):
        receipt_file.unlink(missing_ok=True)
    staging.rename(destination)
    return conn_box[0]


def combine_snapshots(original, delta, destination):
    """Combine contiguous local exports while retaining both source manifests."""
    original, delta, destination = map(Path, (original, delta, destination))
    original_info = json.loads((original / "export_manifest.json").read_text())
    delta_info = json.loads((delta / "export_manifest.json").read_text())
    if delta_info.get("after_month") != original_info["requested_last_month"]:
        raise ValueError("Snapshot cutoffs must be contiguous")
    if destination.exists():
        raise FileExistsError(f"Choose an unused snapshot directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".gkx-combine-", dir=destination.parent
    ) as temporary:
        staging = Path(temporary) / "snapshot"
        staging.mkdir(mode=0o700)
        coverage = {}
        for key in delta_info["inputs"]:
            name = f"{key}.parquet"
            later = pq.ParquetFile(delta / name)
            target = staging / name
            if key == "links" or (key == "delists" and not (original / name).is_file()):
                target.hardlink_to(delta / name)
                coverage[key] = delta_info["inputs"][key]
                continue
            earlier = pq.ParquetFile(original / name)
            with pq.ParquetWriter(
                target, earlier.schema_arrow, compression="zstd"
            ) as writer:
                for batch in chain(earlier.iter_batches(), later.iter_batches()):
                    writer.write_batch(batch.cast(earlier.schema_arrow))
            first_input, last_input = (
                original_info["inputs"][key],
                delta_info["inputs"][key],
            )
            coverage[key] = {
                "rows": first_input["rows"] + last_input["rows"],
                "first_day": first_input["first_day"],
                "last_day": last_input["last_day"],
            }
        manifest = {
            "requested_last_month": delta_info["requested_last_month"],
            "inputs": coverage,
            "base_export_manifest_sha256": hashlib.sha256(
                (original / "export_manifest.json").read_bytes()
            ).hexdigest(),
            "original_export": original_info,
            "incremental_export": delta_info,
        }
        (staging / "export_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        staging.rename(destination)


def wrds_connector(settings, driver):
    """Authenticate once in the user's terminal and reuse the login on reconnect."""
    username = (settings("WRDS_USERNAME") or "").strip()
    if username.lower() in {"", "your_wrds_username"}:
        if not sys.stdin.isatty():
            raise SystemExit(
                "Set WRDS_USERNAME in your local .env or run in a terminal."
            )
        username = input("WRDS username: ").strip()
        if not username:
            raise SystemExit("WRDS username is required.")

    options = dict(
        host=WRDS_HOST,
        port=WRDS_PORT,
        dbname="wrds",
        user=username,
        sslmode="require",
        connect_timeout=90,
        keepalives=1,
        keepalives_idle=30,
        keepalives_interval=10,
        keepalives_count=5,
        application_name="FINM 32800 GKX replication",
    )
    passfile = settings("PGPASSFILE")
    if passfile:
        options["passfile"] = str(Path(passfile).expanduser().resolve())
    password = settings("WRDS_PASSWORD")
    if password:
        options["password"] = password

    def connect():
        try:
            connection = driver.connect(**options)
        except driver.OperationalError as exc:
            if "password" in options or "no password supplied" not in str(exc).lower():
                raise
            if not sys.stdin.isatty():
                raise SystemExit(
                    "WRDS needs a password. Configure a PostgreSQL password file "
                    "or WRDS_PASSWORD locally, or rerun in an interactive terminal."
                ) from None
            options["password"] = getpass.getpass("WRDS password: ")
            connection = driver.connect(**options)
        connection.set_session(readonly=True)
        return connection

    return connect


def main():
    """Parse the request before any settings lookup or network connection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--connect", action="store_true", help="explicitly connect and export WRDS data"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--after", help="export months after this previous snapshot cutoff"
    )
    parser.add_argument("--combine", nargs=2, type=Path, metavar=("ORIGINAL", "DELTA"))
    parser.add_argument(
        "--through",
        help="candidate snapshot cutoff in YYYY-MM, defaults to study END_DATE",
    )
    args = parser.parse_args()
    if args.combine:
        if args.output is None or args.connect or args.through or args.after:
            parser.error("--combine requires only --output and the two local snapshots")
        combine_snapshots(*args.combine, args.output)
        return
    if not args.connect:
        parser.error("include --connect when you are ready to authenticate to WRDS")

    import psycopg2

    from settings import config

    destination = args.output or config("DATA_DIR") / "gkx-historical"
    if destination.exists():
        parser.error(f"choose an unused output directory: {destination}")
    first = config("START_DATE")
    last = pd.Period(args.through or config("END_DATE"), freq="M")
    if last < pd.Period(first, freq="M"):
        parser.error("the snapshot cutoff precedes the first return month")
    if args.after and not pd.Period(first, "M") <= pd.Period(args.after, "M") < last:
        parser.error("--after must fall within the study period and before --through")
    connect_wrds = wrds_connector(config, psycopg2)
    print("Connecting to WRDS (90-second timeout; approve Duo if prompted)", flush=True)
    connection = connect_wrds()
    try:
        connection = export_snapshot(
            connection,
            destination,
            first,
            last,
            after=args.after,
            connect_fn=connect_wrds,
        )
    finally:
        try:
            connection.close()
        except Exception:
            pass
    print(f"WRDS snapshot written to {destination}")


if __name__ == "__main__":
    main()
