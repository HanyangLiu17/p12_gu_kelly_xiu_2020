"""Export a local GKX snapshot from WRDS with explicit connection opt-in."""

import argparse
import hashlib
import json
from contextlib import closing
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
        bid = _column(cols, "dlybid", "bid") or "dlybid"
        ask = _column(cols, "dlyask", "ask") or "dlyask"
        if not {bid, ask} <= cols:
            raise RuntimeError(
                f"{relation} lacks daily bid/ask columns required for spread"
            )
        select = ", ".join(
            [*base, f"s.{bid}::float8 as bid", f"s.{ask}::float8 as ask"]
        )
        return Pull(
            f"select {select} from {relation} s "
            f"where s.{date_col} >= %s and s.{date_col} < %s",
            {**fields, "bid": pa.float64(), "ask": pa.float64()},
        )

    # A final-month return can be dated after the last day on which the
    # security traded. Keep the realized outcome, and exclude it as a
    # formation-month holding when the security-history record has ended.
    formation_date = f"s.{date_col}"
    security_date = (
        f"coalesce(s.mthprcdt, {formation_date})"
        if "mthprcdt" in catalog[relation]
        else formation_date
    )
    metadata_fields = (
        "primaryexch",
        "siccd",
        "securitytype",
        "securitysubtype",
        "sharetype",
        "usincflg",
    )
    # Monthly file fields can vary by release. The CRSP date-valid metadata file
    # keeps the security identifiers aligned with the observation, including delistings.
    metadata = _resolve(
        catalog,
        [f"{schema}.stksecurityinfohist" for schema in schema_order],
        ("permno", "secinfostartdt", "secinfoenddt", *metadata_fields),
    )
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

    select = ", ".join(
        [
            *base,
            f"abs(s.{price_col})::float8 * s.shrout::float8 / 1000 as market_cap",
            "case upper(h.primaryexch) when 'N' then 1 when 'A' then 2 "
            "when 'Q' then 3 else 0 end as exchcd",
            "case when trim(h.siccd::text) ~ '^[0-9]+$' "
            "then trim(h.siccd::text)::int / 100 end as sic2",
            f"""exists (select 1 from {members} m where m.permno = s.permno
              and m.{member_start} <= s.{date_col}
              and (m.{member_end} >= s.{date_col} or m.{member_end} is null)
              ) as sp500""",
            "coalesce(h.securitysubtype = 'COM' and h.sharetype = 'NS' "
            "and h.usincflg = 'Y', false) as ff_eligible",
            f"(h.secinfoenddt >= {formation_date} "
            "or h.secinfoenddt is null) as is_active",
        ]
    )
    return Pull(
        f"""
        select {select}
        from {relation} s
        join lateral (
            select {", ".join(metadata_fields)}, h.secinfoenddt
            from {metadata} h
            where h.permno = s.permno and h.secinfostartdt <= {formation_date}
                and (h.secinfoenddt >= {security_date} or h.secinfoenddt is null)
            order by h.secinfostartdt desc, h.secinfoenddt desc nulls first
            limit 1
        ) h on true
        where s.{date_col} >= %s and s.{date_col} < %s and h.securitytype = 'EQTY'
        """,
        {
            **fields,
            "market_cap": pa.float64(),
            "exchcd": pa.int32(),
            "sic2": pa.int32(),
            "sp500": pa.bool_(),
            "ff_eligible": pa.bool_(),
            "is_active": pa.bool_(),
        },
    )


def _fundamentals(catalog, quarterly):
    table = "comp.fundq" if quarterly else "comp.funda"
    currency = "curcdq" if quarterly else "curcd"
    primary_column = "atq" if quarterly else "at"
    required = (
        "gvkey",
        "datadate",
        currency,
        "indfmt",
        "datafmt",
        "popsrc",
        "consol",
        primary_column,
    )
    _resolve(catalog, [table], required)
    cols = catalog[table]
    numeric = [
        x
        for x in (_QUARTERLY_FIELDS if quarterly else _ANNUAL_FIELDS)
        if x not in ("ear", "aeavol")
    ]
    values = [
        f"f.{name}::float8 as {name}" if name in cols else f"null::float8 as {name}"
        for name in numeric
    ]
    dates = [
        "f.gvkey::text as gvkey",
        "f.datadate",
        "f.rdq as rdq" if "rdq" in cols else "null::date as rdq",
    ]
    fields = {"gvkey": pa.string(), "datadate": pa.date32(), "rdq": pa.date32()}
    if not quarterly:
        fiscal = _column(cols, "fyear")
        sic = _column(cols, "sich")
        naics = _column(cols, "naicsh")
        for name, col in (("fyear", fiscal), ("sic", sic), ("naics", naics)):
            dates.append(f"f.{col}::text as {name}" if col else f"null::text as {name}")
            fields[name] = pa.string()
    sql = f"""
        select {", ".join([*dates, *values])}
        from {table} f
        where f.datadate >= %s and f.datadate < %s
            and f.indfmt = 'INDL' and f.datafmt = 'STD'
            and f.popsrc = 'D' and f.consol = 'C' and f.{currency} = 'USD'
        """
    missing = sorted(set(numeric) - cols)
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


def _write_pull(connection, path, pull, start, stop):
    """Stream rows into dated row groups with one read-only server cursor."""
    schema = pa.schema(pull.fields)
    rows_total = 0
    first_day = last_day = None
    date_column = next(
        (i for i, name in enumerate(pull.fields) if name in ("date", "datadate")), None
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
    if not rows_total:
        raise RuntimeError(f"No WRDS rows returned for {path.stem}")
    return {
        "rows": rows_total,
        "first_day": first_day,
        "last_day": last_day,
        "sql": pull.sql.strip(),
    }


def export_snapshot(connection, destination, first_return, last_return, *, after=None):
    """Write the six inputs as one snapshot and record observed source coverage."""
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
    annual, missing_annual = _fundamentals(catalog, False)
    quarterly, missing_quarterly = _fundamentals(catalog, True)
    links, market = _other_queries(catalog)
    pulls = {
        "stocks": _security_query(catalog, "monthly"),
        "annual": annual,
        "quarterly": quarterly,
        "links": links,
        "daily": _security_query(catalog, "daily"),
        "market": market,
    }
    market_start = date(first.year - 4, 1, 1)
    stops = (last + 1).start_time.date()
    with TemporaryDirectory(prefix=".gkx-export-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "snapshot"
        staging.mkdir(mode=0o700)
        results = {}
        for key, pull in pulls.items():
            print(f"Exporting {key}", flush=True)
            start = date(1900, 1, 1) if key in {"annual", "quarterly"} else market_start
            if previous_cutoff is not None and key != "links":
                start = (previous_cutoff + 1).start_time.date()
            results[key] = _write_pull(
                connection, staging / f"{key}.parquet", pull, start, stops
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
        staging.rename(destination)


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
            if key == "links":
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
    username = config("WRDS_USERNAME")
    if not username or username.lower() == "your_wrds_username":
        parser.error("configure your WRDS username")
    first = config("START_DATE")
    last = pd.Period(args.through or config("END_DATE"), freq="M")
    if last < pd.Period(first, freq="M"):
        parser.error("the snapshot cutoff precedes the first return month")
    if args.after and not pd.Period(first, "M") <= pd.Period(args.after, "M") < last:
        parser.error("--after must fall within the study period and before --through")
    print("Connecting to WRDS (30-second timeout)", flush=True)
    with closing(
        psycopg2.connect(
            host=WRDS_HOST,
            port=WRDS_PORT,
            dbname="wrds",
            user=username,
            sslmode="require",
            connect_timeout=30,
            application_name="FINM 32800 GKX replication",
        )
    ) as connection:
        connection.set_session(readonly=True, isolation_level="REPEATABLE READ")
        export_snapshot(connection, destination, first, last, after=args.after)
    print(f"WRDS snapshot written to {destination}")


if __name__ == "__main__":
    main()
