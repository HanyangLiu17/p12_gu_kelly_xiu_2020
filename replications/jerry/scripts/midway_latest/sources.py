"""Freeze the current public release and WRDS COPY receipts, determine dated coverage."""

import datetime as dt
import getpass
import hashlib
import os
import re
import shutil
import time
import urllib.request
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit
from pathlib import Path

from common import RUN, config, digest, events, read, save, set_clock
from wrds_format import catalog, check_public, convert, staged

AUTHOR = "https://sites.google.com/view/agoyal145/"
INPUT = RUN / "_data/inputs"
RAW = RUN / "_data/transfers"
REPORT_COLS = ["mktrf", "smb", "hml", "rmw", "cma", "mom", "sp500_return", "recession"]


def request(url):
    return urllib.request.urlopen(
        urllib.request.Request(
            url, headers={"User-Agent": "FINM32800 academic research / GKX replication"}
        ),
        timeout=120,
    )


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.href = None
        self.parts = []
        self.anchors = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href = dict(attrs).get("href")
            self.parts = []

    def handle_data(self, data):
        if self.href:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            self.anchors.append((" ".join("".join(self.parts).split()), self.href))
            self.href = None


def goyal_url():
    override = config()["goyal_url"]
    if override:
        return override
    with request(AUTHOR) as r:
        page = r.read().decode()
    parser = Links()
    parser.feed(page)
    matches = set()
    for text, href in parser.anchors:
        if text.casefold() != "updated data":
            continue
        if urlsplit(href).path == "/url":
            href = parse_qs(urlsplit(href).query).get("q", [href])[0]
        m = re.match(r"https://docs\.google\.com/spreadsheets/d/([A-Za-z0-9_-]+)", href)
        if m:
            matches.add(
                f"https://docs.google.com/spreadsheets/d/{m[1]}/export?format=xlsx"
            )
    if len(matches) != 1:
        raise ValueError(
            "Cannot identify the unique Goyal & Welch workbook. Set GKX_GOYAL_URL to the verified author export in a new run."
        )
    return matches.pop()


def public(asof):
    from gkx.data import FRENCH, FRENCH_BASE, FRED

    manifest = RAW / "public.json"
    if manifest.is_file():
        for name, info in read(manifest).items():
            if digest(INPUT / name) != info["sha256"]:
                raise ValueError(f"Changed public input {name}")
        return
    urls = {k + ".zip": FRENCH_BASE + v for k, v in FRENCH.items()}
    urls.update(
        {
            "goyal.xlsx": goyal_url(),
            "cpi.csv": FRED + f"CPIAUCNS&cosd=1913-01-01&coed={asof}",
            "usrec.csv": FRED + f"USREC&cosd=1854-12-01&coed={asof}",
        }
    )
    files = {}
    for name, url in urls.items():
        target = INPUT / name
        for attempt in range(3):
            try:
                with staged(target) as tmp:
                    with request(url) as resp, tmp.open("wb") as out:
                        shutil.copyfileobj(resp, out, 1024 * 1024)
                    check_public(tmp, name)
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
        files[name] = {
            "url": url,
            "sha256": digest(target),
            "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
    save(manifest, files)


def export(cur, q, fields, asof, year=None):
    lo = dt.date(year or q.first, 1, 1)
    hi = min(dt.date((year or q.last) + 1, 1, 1), asof + dt.timedelta(days=1))
    stem = f"{q.prefix}_{year if year is not None else 'index'}"
    target = RAW / (stem + ".csv")
    receipt = RAW / (stem + ".json")
    if target.is_file() and receipt.is_file():
        prev = read(receipt)
        if (
            prev["query"] == q.sql
            and prev["lo"] == str(lo)
            and prev["hi"] == str(hi)
            and target.stat().st_size == prev["bytes"]
        ):
            return stem
    events(f"WRDS {stem} [{lo}, {hi})")
    stmt = f"COPY ({q.sql}) TO STDOUT WITH (FORMAT CSV, HEADER TRUE, NULL '#GKX_NULL#')"
    h = hashlib.sha256()
    with staged(target) as tmp:
        with cur.copy(stmt, {"lo": lo, "hi": hi}) as stream, tmp.open("wb") as out:
            for block in stream:
                out.write(block)
                h.update(block)
        rows = cur.rowcount
    save(
        receipt,
        {
            "fields": fields,
            "query": q.sql,
            "lo": str(lo),
            "hi": str(hi),
            "rows": int(rows) if rows is not None else -1,
            "bytes": target.stat().st_size,
            "sha256": h.hexdigest(),
            "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
    )
    return stem


def download():
    import psycopg

    asof = dt.date.fromisoformat(config()["asof"])
    set_clock(asof)
    INPUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    public(asof)
    if (RAW / "inventory.json").is_file():
        return
    queries, indexes = catalog()
    kwargs = {
        "host": "wrds-pgdata.wharton.upenn.edu",
        "port": 9737,
        "dbname": "wrds",
        "user": config()["wrds_user"],
        "sslmode": "require",
        "connect_timeout": 120,
        "autocommit": True,
        "application_name": "finm32800_gkx_refresh",
    }
    if not os.environ.get("PGPASSFILE") and not os.environ.get("PGPASSWORD"):
        kwargs["password"] = getpass.getpass(
            f"WRDS password for {kwargs['user']} (then approve WRDS Duo): "
        )
    inventory = {"asof": str(asof), "annual": {}, "index": {}}
    with psycopg.connect(**kwargs) as db, db.cursor() as cur:
        for q in [*indexes, *queries]:
            try:
                cur.execute(f"select * from ({q.sql}) as s limit 0", q.dates())
            except psycopg.Error as e:
                if q in indexes and e.sqlstate in {"42501", "42P01", "42703", "3F000"}:
                    events(f"Optional {q.name} unavailable ({e.sqlstate})")
                    continue
                raise
            cols = [(f.name, f.type_code) for f in cur.description]
            if q in indexes:
                inventory["index"][q.name] = export(cur, q, cols, asof)
            else:
                if not inventory["index"]:
                    raise ValueError(
                        "The account cannot read either supported CRSP EW index."
                    )
                inventory["annual"][q.name] = [
                    export(cur, q, cols, asof, y) for y in q.years()
                ]
    save(RAW / "inventory.json", inventory)


def end_months(monthly, first, closed, stock, formation, account):
    """Require consecutive observed data and expose a later restart as an interior gap."""
    import numpy as np
    import pandas as pd
    from gkx.features import MACROS

    data = (
        monthly.copy()
        .set_index("date", verify_integrity=True)
        .replace([np.inf, -np.inf], np.nan)
    )
    data.index = pd.DatetimeIndex(data.index).to_period("M")
    targets = pd.period_range(first, closed, freq="M")

    def observed(m, cols):
        return [c for c in cols if m not in data.index or pd.isna(data.at[m, c])]

    flags = []
    train = []
    report = []
    for t in targets:
        issues = observed(t - 1, MACROS) + observed(t, ["rf"])
        if t not in stock:
            issues.append("CRSP monthly return")
        if t - 1 not in formation:
            issues.append("CRSP formation/daily/EW calendar")
        if t.year >= 2017 and t - 1 not in account:
            issues.append("effective CCM/Compustat/CPI coverage")
        report_issues = observed(t, REPORT_COLS) if t.year >= 1987 else []
        if t in data.index and t.year >= 1987 and data.at[t, "recession"] not in (0, 1):
            if "recession" not in report_issues:
                report_issues.append("recession")
        flags.append(
            {
                "target": str(t),
                "formation": str(t - 1),
                "training_missing": ", ".join(issues),
                "additional_report_missing": ", ".join(report_issues),
            }
        )
        train.append(not issues)
        report.append(not issues and not report_issues)

    def through(valid, what):
        stop = next((i for i, x in enumerate(valid) if not x), len(valid))
        if stop == 0 or any(valid[stop:]):
            raise ValueError(
                f"{what} coverage has an interior or initial gap at {targets[min(stop, len(targets) - 1)]}. Inspect coverage-months.csv."
            )
        return str(targets[stop - 1])

    pd.DataFrame(flags).to_csv(RUN / "coverage-months.csv", index=False)
    return through(train, "training"), through(report, "report")


def pack():
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from gkx.data import _public_series, _cpi
    from gkx.features import MACROS
    from settings import START_DATE

    asof = pd.Timestamp(config()["asof"])
    set_clock(asof)
    inv = read(RAW / "inventory.json")
    cache = INPUT / "wrds"
    cache.mkdir(exist_ok=True)
    if (INPUT / "monthly.parquet").exists():
        raise ValueError("Unexpected combined monthly input in this fresh-source run.")
    queries, indices = catalog()
    mapping = {q.name: q for q in queries + indices}
    if inv["asof"] != str(asof.date()):
        raise ValueError("WRDS inventory date differs from the run")
    for q in queries:
        expected = [f"{q.prefix}_{y}" for y in q.years()]
        if inv["annual"].get(q.name) != expected:
            raise ValueError(f"Incomplete WRDS inventory: {q.name}")
    for name, items in list(inv["annual"].items()) + [
        (n, [stem]) for n, stem in inv["index"].items()
    ]:
        q = mapping[name]
        for stem in items:
            info = read(RAW / (stem + ".json"))
            dated = name in inv["annual"]
            year = int(stem[-4:]) if dated else q.first
            hi = min(
                dt.date((year if dated else q.last) + 1, 1, 1),
                asof.date() + dt.timedelta(days=1),
            )
            if (
                info["query"] != q.sql
                or info["lo"] != f"{year}-01-01"
                or info["hi"] != str(hi)
            ):
                raise ValueError(f"Source window or SQL changed: {stem}")
    for name, info in read(RAW / "public.json").items():
        if digest(INPUT / name) != info["sha256"]:
            raise ValueError(f"Public input changed: {name}")
    month_dates = {}
    daily_days = set()
    index_days = {}
    last = {}
    avail = {}
    ccm = set()
    fiscal = set()
    closed = asof.to_period("M") - 1
    recent = pd.period_range("2016-01", closed, freq="M")
    cpi = _cpi(INPUT)
    cpi_months = set(cpi.loc[cpi.cpi.gt(0), "date"].dt.to_period("M"))
    last["CPIAUCNS"] = str(max(cpi_months))
    for name, stems in inv["annual"].items():
        events(f"Validating and converting {name} ({len(stems)} partitions)")
        for stem in stems:
            dst = cache / (stem + ".parquet")
            convert(RAW / (stem + ".csv"), dst, read(RAW / (stem + ".json")))
            if name == "daily":
                # Read only dates and listing flags, with bounded RSS.
                for batch in pq.ParquetFile(dst).iter_batches(
                    columns=["date", "listed"], batch_size=262144
                ):
                    import pyarrow.compute as pc

                    daily_days.update(
                        x
                        for x in pc.unique(
                            pc.filter(batch.column(0), batch.column(1))
                        ).to_pylist()
                        if x
                    )
            elif name == "monthly":
                m = pd.read_parquet(dst, columns=["date", "ret", "exchcd"])
                dates = pd.to_datetime(
                    m.loc[m.exchcd.isin([1, 2, 3]) & np.isfinite(m.ret), "date"]
                )
                month_dates.update(
                    dates.groupby(dates.dt.to_period("M")).max().to_dict()
                )
            elif name in ("funda", "fundq"):
                cols = ["datadate"] + (["rdq"] if name == "fundq" else [])
                f = pd.read_parquet(dst, columns=cols)
                dates = pd.to_datetime(f.datadate)
                if dates.notna().any():
                    last[name] = max(last.get(name, ""), str(dates.max().date()))
                if int(stem[-4:]) >= 2014:
                    d = dates.dt.to_period("M")
                    lag, expiry = (6, 18) if name == "funda" else (4, 10)
                    bounds = pd.DataFrame({"first": d + lag, "end": d + expiry})
                    if name == "fundq":
                        pub = pd.to_datetime(f.rdq).dt.to_period("M")
                        bounds.loc[pub.gt(bounds["first"]), "first"] = pub
                    else:
                        # Require at least one eligible annual statement with fiscal-period CPI.
                        bounds = bounds.loc[d.isin(cpi_months)]
                        fiscal.update(d.dropna().unique())
                    flags = avail.setdefault(name, set())
                    for a, b in (
                        bounds.dropna()
                        .drop_duplicates()
                        .itertuples(index=False, name=None)
                    ):
                        if a <= b:
                            flags.update(pd.period_range(a, b, freq="M"))
            elif name == "ccm" and int(stem[-4:]) >= 2016:
                f = pd.read_parquet(dst, columns=["linkdt", "linkenddt"])
                lo = pd.to_datetime(f.linkdt).fillna(pd.Timestamp("1900-01-01"))
                hi = pd.to_datetime(f.linkenddt).fillna(pd.Timestamp("2200-01-01"))
                for m in recent[recent.year == int(stem[-4:])]:
                    if (
                        (lo <= m.to_timestamp("M")) & (hi >= m.to_timestamp("M"))
                    ).any():
                        ccm.add(m)
    daily = pd.DatetimeIndex(sorted(daily_days))
    daily_by = {
        m: set(g)
        for m, g in pd.Series(daily, index=daily.to_period("M")).groupby(level=0)
    }
    for name, stem in inv["index"].items():
        dst = RAW / (stem + ".parquet")
        convert(RAW / (stem + ".csv"), dst, read(RAW / (stem + ".json")))
        f = pd.read_parquet(dst)
        dates = pd.to_datetime(f.date)
        if dates.duplicated().any():
            raise ValueError(f"Duplicate index dates: {name}")
        valid = dates.loc[np.isfinite(f.mkt_ret)]
        if len(valid):
            index_days[name] = (dst, set(valid))
            last[name] = str(valid.max().date())
    if not index_days or not len(daily) or not month_dates:
        raise ValueError("Empty CRSP input")
    # Independent month-end check detects partial deliveries even if both WRDS feeds stop early.
    schedule = pd.read_csv(
        Path(__file__).with_name("nyse_month_ends.csv"), parse_dates=["session"]
    )
    trading = dict(zip(pd.PeriodIndex(schedule.month, freq="M"), schedule.session))
    if closed > max(trading):
        import pandas_market_calendars as calendars

        nyse = (
            calendars.get_calendar("NYSE")
            .valid_days((max(trading) + 1).start_time, closed.end_time)
            .tz_localize(None)
        )
        trading.update(nyse.to_series().groupby(nyse.to_period("M")).max().to_dict())
    stock = {m for m, v in month_dates.items() if m not in trading or v >= trading[m]}
    first = pd.Period(START_DATE, freq="M")
    required_months = pd.period_range("1953-01", closed, freq="M")
    choices = []
    for name, (path, idx) in index_days.items():
        good = set()
        sessions = pd.DatetimeIndex(sorted(idx))
        by_month = {
            m: set(g)
            for m, g in pd.Series(sessions, index=sessions.to_period("M")).groupby(
                level=0
            )
        }
        for m in required_months:
            days = daily_by.get(m, set())
            if (
                not days
                or not days.issubset(idx)
                or m in trading
                and (max(days) < trading[m] or days != by_month.get(m, set()))
            ):
                break
            good.add(m)
        choices.append((len(good), name, path, good))
    _, name, path, good = max(choices, key=lambda x: x[0])
    frame = pd.read_parquet(path)
    frame["date"] = pd.to_datetime(frame.date)
    with staged(INPUT / "market_daily.parquet") as tmp:
        frame.to_parquet(tmp, index=False)
    monthly = _public_series(INPUT)
    for k in [*MACROS, "rf", *REPORT_COLS]:
        s = monthly.loc[np.isfinite(monthly[k]), "date"]
        last[k] = str(s.max().to_period("M")) if len(s) else None
    account = ccm & avail.get("funda", set()) & avail.get("fundq", set())
    train, report = end_months(monthly, first, closed, stock, good, account)
    if train < "2016-12" or report < "2016-12":
        raise ValueError(
            f"Sources no longer cover the original sample; inspect coverage-months.csv: {train}, {report}"
        )
    last.update(
        {
            "monthly": str(max(month_dates.values()).date()),
            "daily_listed": str(daily.max().date()),
            "CCM_effective_through": str(max(ccm)) if ccm else None,
        }
    )
    info = {
        "asof": str(asof.date()),
        "closed_calendar_month": str(closed),
        "train_end": train,
        "report_end": report,
        "index": name,
        "last_observed": last,
        "recent_fiscal_months_without_CPI": sorted(str(x) for x in fiscal - cpi_months),
        "public_sha256": {n: i["sha256"] for n, i in read(RAW / "public.json").items()},
    }
    save(RUN / "coverage.json", info)
    events(
        f"Target month through {train}; complete exhibits through {report}; selected index {name}"
    )
    return info
