"""WRDS query catalogue and typed COPY/Parquet conversion from the project Midway tools."""

import csv, hashlib, os, tempfile, zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class Query:
    name: str
    sql: str
    first: int
    last: int

    @property
    def prefix(self):
        return self.name + "_" + hashlib.sha256(self.sql.encode()).hexdigest()[:12]

    def dates(self):
        return {"lo": date(self.first, 1, 1), "hi": date(self.last + 1, 1, 1)}

    def years(self):
        return range(self.first, self.last + 1)


def catalog():
    from gkx.accounting import ANNUAL_FIELDS, QUARTERLY_FIELDS
    from gkx.data import DAILY_SQL, LINK_SQL, MONTHLY_SQL
    from settings import START_DATE, END_DATE

    first, last = START_DATE.year, END_DATE.year
    history = first - 4
    queries = [
        Query(k, sql, history, last)
        for k, sql in (
            ("monthly", MONTHLY_SQL),
            ("daily", DAILY_SQL),
            ("ccm", LINK_SQL),
        )
    ]
    # The repository keys each Parquet by the exact query text used in _accounts.
    for table, fields, currency, begin in (
        ("funda", ANNUAL_FIELDS, "curcd", min(1950, first - 8)),
        ("fundq", QUARTERLY_FIELDS, "curcdq", first - 6),
    ):
        sql = f"""select {", ".join(fields)} from comp.{table}
                  where datadate >= %(lo)s and datadate < %(hi)s and indfmt='INDL'
                    and datafmt='STD' and popsrc='D' and consol='C' and {currency}='USD'"""
        queries.append(Query(table, sql, begin, last))
    indexes = [
        Query(
            "ewindex_ciz",
            "select dlycaldt as date, ewretd as mkt_ret from "
            "crsp.wrds_dailyindexret_query where dlycaldt >= %(lo)s and dlycaldt < %(hi)s",
            history,
            last,
        ),
        Query(
            "ewindex",
            "select date, ewretd as mkt_ret from crsp.dsi "
            "where date >= %(lo)s and date < %(hi)s",
            history,
            last,
        ),
    ]
    return queries, indexes


@contextmanager
def staged(path):
    with tempfile.NamedTemporaryFile(
        prefix="." + path.name + "-", dir=path.parent, delete=False
    ) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def check_public(path, name):
    if name.endswith((".xlsx", ".zip")):
        with zipfile.ZipFile(path) as z:
            contents = z.namelist()
            valid = (
                "xl/workbook.xml" in contents
                if name.endswith(".xlsx")
                else any(item.lower().endswith(".csv") for item in contents)
            )
    else:
        with path.open(encoding="utf-8-sig") as f:
            header = next(csv.reader(f), [])
        valid = ("CPIAUCNS" if name == "cpi.csv" else "USREC") in header
    if not valid:
        raise ValueError(f"Unexpected file format for {name}: {path}")


def convert(path, target, info):
    import pyarrow as pa
    import pyarrow.csv as pcsv
    import pyarrow.parquet as pq

    if target.is_file():
        schema = pq.read_schema(target)
        if (schema.metadata or {}).get(b"wrds_copy_sha256") == info["sha256"].encode():
            return
        raise FileExistsError(
            f"Existing different source vintage: {target}. Use a separate run root."
        )
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
            raise ValueError(
                f"Transfer checksum mismatch for {path}. Replace this CSV and receipt from the source."
            )
    # Preserve leading zeros in GVKEY and distinguish NULL from ordinary text.
    numeric = {
        16: pa.bool_(),
        20: pa.int64(),
        21: pa.int16(),
        23: pa.int32(),
        26: pa.uint32(),
        700: pa.float64(),
        701: pa.float64(),
        1700: pa.float64(),
        1082: pa.date32(),
    }
    types = {name: numeric.get(oid, pa.string()) for name, oid in info["fields"]}
    opts = pcsv.ConvertOptions(
        column_types=types,
        strings_can_be_null=True,
        quoted_strings_can_be_null=False,
        null_values=["#GKX_NULL#"],
        true_values=["t", "true"],
        false_values=["f", "false"],
    )
    rows = 0
    with (
        staged(target) as tmp,
        pcsv.open_csv(
            path,
            convert_options=opts,
            read_options=pcsv.ReadOptions(block_size=4 * 1024**2),
        ) as reader,
    ):
        if reader.schema.names != list(types):
            raise ValueError(f"Unexpected CSV columns: {path}")
        schema = reader.schema.with_metadata(
            {b"wrds_copy_sha256": info["sha256"].encode()}
        )
        with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
            for batch in reader:
                writer.write_batch(batch)
                rows += batch.num_rows
        if info["rows"] >= 0 and rows != info["rows"]:
            raise ValueError(
                f"Row count mismatch for {path}: got {rows}, expected {info['rows']}"
            )
