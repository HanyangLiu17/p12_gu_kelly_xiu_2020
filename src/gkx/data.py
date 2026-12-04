"""Create a local GKX data snapshot. Synthetic mode has no network or credential dependencies."""

import hashlib
import io
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .features import CHARS, FREQUENCIES, MACROS, align_accounts, month_end, rank_and_count


MONTHLY_SQL = """
 select s.permno, s.mthcaldt as date, s.mthret as ret, abs(s.mthprc) as price,
        s.mthvol as volume, s.shrout as shares, abs(s.mthprc)*s.shrout/1000.0 as market_cap,
        floor(s.siccd::numeric/100)::smallint as sic2, s.mthdelflg as delisting,
        case s.primaryexch when 'N' then 1 when 'A' then 2 when 'Q' then 3 else 0 end as exchcd,
        exists (select 1 from crsp_a_indexes.dsp500list_v2 i where i.permno=s.permno
           and i.mbrstartdt <= s.mthcaldt and (i.mbrenddt >= s.mthcaldt or i.mbrenddt is null)) as sp500
 from crsp.msf_v2 s where s.mthcaldt >= %(lo)s and s.mthcaldt < %(hi)s
"""
DAILY_SQL = """
 select permno, dlycaldt as date, dlyret as ret, abs(dlyprc) as price, dlyvol as volume,
        coalesce(dlylow,dlybid) as bid, coalesce(dlyhigh,dlyask) as ask, shrout as shares,
        case when primaryexch in ('N','A','Q') then true else false end as listed
 from crsp.dsf_v2 where dlycaldt >= %(lo)s and dlycaldt < %(hi)s
"""
LINK_SQL = """
 select distinct lpermno as permno, gvkey, linkprim, linkdt, linkenddt
 from crsp.ccmxpf_lnkhist where lpermno is not null and linktype in ('LU','LC')
   and linkprim in ('P','C') and coalesce(linkdt, date '1900-01-01') < %(hi)s
   and coalesce(linkenddt, date '2999-12-31') >= %(lo)s
"""
FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH = {
    "ff3": "F-F_Research_Data_Factors_CSV.zip",
    "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom": "F-F_Momentum_Factor_CSV.zip",
}
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
GOYAL_2025 = (
    "https://docs.google.com/spreadsheets/d/" "1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ/export?format=xlsx"
)


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url, path):
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as dest:
            tmp = Path(dest.name)
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "FINM32800 GKX academic replication"}
                )
                with urllib.request.urlopen(req, timeout=180) as src:
                    for block in iter(lambda: src.read(2**20), b""):
                        dest.write(block)
            except BaseException:
                dest.close()
                tmp.unlink(missing_ok=True)
                raise
        tmp.replace(path)
    return path


def _fixture(seed):
    """Generate latent formation signals first; next-month returns then depend on those signals."""
    rng = np.random.default_rng(seed)
    periods = pd.period_range("1999-12", "2003-12", freq="M")
    dates = periods.to_timestamp("M")
    n = 48
    m = len(dates)
    monthly = pd.DataFrame({"date": dates, "rf": rng.uniform(0.001, 0.004, m)})
    for k in ("mktrf", "smb", "hml", "rmw", "cma", "mom"):
        monthly[k] = rng.normal(0.003, 0.025, m)
    monthly["sp500_return"] = monthly.mktrf + monthly.rf + rng.normal(0, 0.003, m)
    monthly["recession"] = (
        (periods >= pd.Period("2001-04")) & (periods <= pd.Period("2001-11"))
    ).astype(int)
    for name in MACROS:
        monthly[name] = rng.normal(size=m)
    index = np.arange(n)
    initial_size = rng.normal(5, 1.4, n)
    ids = 10000 + index
    state = rng.normal(size=(n, len(CHARS)))
    records = []
    for t, date in enumerate(dates[:-1]):
        state = 0.72 * state + rng.normal(0, 0.7, state.shape)
        cap = np.exp(initial_size + 0.2 * state[:, CHARS.index("mvel1")])
        raw = pd.DataFrame(state.copy(), columns=CHARS)
        raw["mvel1"] = cap
        raw["bm"] = np.exp(0.5 * raw.bm)
        raw["retvol"] = np.exp(0.3 * raw.retvol - 4)
        ret = (
            0.004 * raw.mom12m
            - 0.004 * raw.mom1m
            + 0.002 * raw.bm * monthly.loc[t, "macro_dp"]
            + monthly.loc[t + 1, "mktrf"]
            + rng.normal(0, 0.048, n)
        )
        base = pd.DataFrame(
            {
                "permno": ids,
                "date": date,
                "target_date": dates[t + 1],
                "sic2": (index % 12 + 10).astype(int),
                "market_cap": cap,
                "exchcd": np.where(index % 4 == 0, 3, 1),
                "sp500": cap >= np.quantile(cap, 0.70),
                "excess_return": ret,
                "ret": ret + monthly.rf.iloc[t + 1],
                "sort_bm": raw.bm,
                "sort_op": raw.operprof,
                "sort_inv": raw.agr,
                "sort_mom": raw.mom12m,
            }
        )
        for macro in MACROS:
            base[macro] = monthly[macro].iloc[t]
        unavailable = rng.random(raw.shape) < 0.06
        records.append(pd.concat([base, raw.mask(unavailable)], axis=1))
    raw = pd.concat(records, ignore_index=True)
    return raw, monthly


def _french(path, names):
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        table = archive.read(member).decode("latin1").splitlines()
    # Read only the YYYYMM section. Later sections contain annual observations.
    monthly = [
        line
        for line in table
        if len(line.split(",")[0].strip()) == 6 and line.split(",")[0].strip().isdigit()
    ]
    frame = pd.read_csv(io.StringIO("\n".join(monthly)), header=None, names=["date", *names])
    frame["date"] = month_end(frame.date)
    frame[names] = frame[names].replace([-99.99, -999], np.nan).div(100)
    return frame


def _public_series(inputs):
    """Cache downloaded public files; also accept an audited decimal monthly.parquet snapshot."""
    external = inputs / "monthly.parquet"
    if external.is_file():
        monthly = pd.read_parquet(external)
        monthly["date"] = month_end(monthly.date)
        return monthly
    goyal = inputs / "goyal.xlsx"
    if not goyal.exists():
        _download(os.environ.get("GKX_GOYAL_URL", GOYAL_2025), goyal)
    g = pd.read_excel(goyal, sheet_name="Monthly", na_values=["c", "d", "NA"])
    g.columns = [str(x).strip().lower() for x in g.columns]
    g = g.loc[pd.to_numeric(g.yyyymm, errors="coerce").between(180001, 299912)].copy()
    numeric = g.drop(columns="yyyymm").apply(pd.to_numeric, errors="coerce")
    g = pd.concat([g[["yyyymm"]], numeric], axis=1)
    out = pd.DataFrame(
        {
            "date": month_end(g.yyyymm),
            "macro_dp": np.log(g.d12 / g["index"]),
            "macro_ep": np.log(g.e12 / g["index"]),
            "macro_tbl": g.tbl,
            "macro_bm": g["b/m"],
            "macro_svar": g.svar,
            "macro_ntis": g.ntis,
            "macro_tms": g.lty - g.tbl,
            "macro_dfy": g.baa - g.aaa,
            "sp500_return": g["crsp_spvw"],
        }
    )
    ff3 = _french(
        _download(FRENCH_BASE + FRENCH["ff3"], inputs / "ff3.zip"), ["mktrf3", "smb3", "hml3", "rf"]
    )
    ff5 = _french(
        _download(FRENCH_BASE + FRENCH["ff5"], inputs / "ff5.zip"),
        ["mktrf", "smb", "hml", "rmw", "cma", "rf5"],
    )
    mom = _french(_download(FRENCH_BASE + FRENCH["mom"], inputs / "mom.zip"), ["mom"])
    rec = pd.read_csv(_download(FRED + "USREC", inputs / "usrec.csv"), na_values=".")
    rec.columns = ["date", "recession"]
    rec.date = month_end(rec.date)
    for frame in (ff3[["date", "rf"]], ff5.drop(columns="rf5"), mom, rec):
        out = out.merge(frame, on="date", how="outer", validate="1:1")
    return out.sort_values("date").reset_index(drop=True)


def _cpi(inputs):
    rows = pd.read_csv(_download(FRED + "CPIAUCNS", inputs / "cpi.csv"), na_values=".")
    rows.columns = ["date", "cpi"]
    rows["date"] = month_end(rows.date)
    return rows


class _RawCache:
    """One query per source/calendar year. Safe to resume after a failed download."""

    def __init__(self, directory, username):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.username = username
        self.db = None
        self.files = {}

    def read(self, name, sql, start, end):
        # Keying snapshots by the SQL digest prevents an edited query from reusing old partitions.
        query_id = hashlib.sha256(sql.encode()).hexdigest()[:12]
        parts = []
        for year in range(start, end + 1):
            path = self.directory / f"{name}_{query_id}_{year}.parquet"
            if not path.exists():
                if self.db is None:
                    import wrds

                    self.db = wrds.Connection(wrds_username=self.username)
                df = self.db.raw_sql(sql, params={"lo": f"{year}-01-01", "hi": f"{year+1}-01-01"})
                with tempfile.NamedTemporaryFile(
                    dir=self.directory, delete=False, suffix=".parquet"
                ) as temp:
                    tmp = Path(temp.name)
                try:
                    df.to_parquet(tmp, index=False, compression="zstd")
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
            if path not in self.files:
                self.files[path] = {"sha256": _digest(path), "query": name, "year": year}
            parts.append(pd.read_parquet(path))
        return pd.concat(parts, ignore_index=True)


def _earnings_events(quarter, links, daily, calendar):
    """GHZ announcement return and abnormal volume; use the exchange calendar, not row offsets."""
    events = quarter[["gvkey", "datadate", "rdq"]].dropna().merge(links, on="gvkey")
    events = events.loc[
        (events.linkdt <= events.rdq) & (events.linkenddt.isna() | (events.rdq <= events.linkenddt))
    ]
    events = events[["permno", "gvkey", "datadate", "rdq"]].drop_duplicates()
    days = pd.DatetimeIndex(calendar).sort_values().unique()
    daily_groups = daily.groupby("permno", sort=False)
    rows = []
    for permno, reports in events.groupby("permno", sort=False):
        if permno not in daily_groups.groups:
            continue
        prices = daily_groups.get_group(permno).set_index("date").sort_index()
        for report in reports.itertuples(index=False):
            day = days.searchsorted(report.rdq)
            if day < 30 or day + 1 >= len(days):
                continue
            event = prices.reindex(days[day - 1 : day + 2])
            ordinary = prices.volume.reindex(days[day - 30 : day - 9])
            baseline = ordinary.mean()
            relative_volume = (
                event.volume.mean() / baseline - 1
                if baseline > 0 and event.volume.count() == 3
                else np.nan
            )
            rows.append(
                (
                    permno,
                    report.gvkey,
                    report.datadate,
                    days[day + 1],
                    event.ret.sum(min_count=3),
                    relative_volume,
                )
            )
    return pd.DataFrame(rows, columns=["permno", "gvkey", "q_end", "event_known", "ear", "aeavol"])


def _accounts(cache, inputs, first, last, *, audit_path=None):
    from .accounting import ANNUAL_FIELDS, QUARTERLY_FIELDS, annual_features, quarterly_features

    def get_records(table, fields, begin):
        currency = "curcd" if table == "funda" else "curcdq"
        sql = f"""select {', '.join(fields)} from comp.{table}
                  where datadate >= %(lo)s and datadate < %(hi)s and indfmt='INDL'
                    and datafmt='STD' and popsrc='D' and consol='C' and {currency}='USD'"""
        x = cache.read(table, sql, begin, last.year)
        x["datadate"] = pd.to_datetime(x.datadate)
        x["gvkey"] = x.gvkey.astype(str)
        return x

    annual = get_records("funda", ANNUAL_FIELDS, min(1950, first.year - 8))
    quarter = get_records("fundq", QUARTERLY_FIELDS, first.year - 6)
    quarter.rdq = pd.to_datetime(quarter.rdq)
    a = annual_features(annual, _cpi(inputs))
    q = quarterly_features(quarter, annual, audit_path=audit_path)
    a["a_end"] = a.datadate
    a["account_gvkey"] = a.gvkey
    q["q_end"] = q.datadate
    q["q_gvkey"] = q.gvkey
    return a, q


def _index_history(cache, start, end, trading_days):
    """Prefer WRDS's current CIZ daily index view. Never combine unreported index vintages."""
    candidates = (
        (
            "ewindex_ciz",
            "select dlycaldt as date, ewretd as mkt_ret from crsp.wrds_dailyindexret_query "
            "where dlycaldt >= %(lo)s and dlycaldt < %(hi)s",
        ),
        (
            "ewindex",
            "select date, ewretd as mkt_ret from crsp.dsi " "where date >= %(lo)s and date < %(hi)s",
        ),
    )
    for name, query in candidates:
        try:
            market = cache.read(name, query, start, end)
        except Exception as error:
            original = getattr(error, "orig", error)
            sqlstate = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
            if sqlstate not in {"42501", "42P01", "42703"}:
                raise
            connection = getattr(cache.db, "connection", None)
            if connection is not None and hasattr(connection, "rollback"):
                connection.rollback()
            continue  # Unsubscribed view or a different WRDS column release.
        market["date"] = pd.to_datetime(market.date)
        observed = pd.DatetimeIndex(market.loc[market.mkt_ret.notna(), "date"])
        if trading_days.difference(observed).empty:
            return market
    raise ValueError(
        "Neither the current CIZ nor the legacy WRDS equal-weighted index covers the "
        "needed trading days. Supply inputs/market_daily.parquet (date,mkt_ret), "
        "using the CRSP EW market return including distributions."
    )


def _real_batches(cache, inputs, first, last, monthly, *, audit_path=None):
    from .accounting import finish_peer_features
    from .market_features import market_features

    formation = pd.period_range(first - 1, last - 1, freq="M").to_timestamp("M")
    targets = pd.period_range(first, last, freq="M").to_timestamp("M")
    series = monthly.set_index("date", verify_integrity=True).replace([np.inf, -np.inf], np.nan)
    for dates, columns in ((formation, list(MACROS)), (targets, ["rf"])):
        missing = series.reindex(dates)[columns].isna()
        if missing.to_numpy().any():
            errors = missing.stack()
            raise ValueError(
                f"Missing public inputs at {errors[errors].index[0]}; choose a covered end date "
                "or supply the audited extended monthly.parquet."
            )
    annual, quarterly = _accounts(cache, inputs, first, last, audit_path=audit_path)
    market_path = inputs / "market_daily.parquet"
    supplied_market = pd.read_parquet(market_path) if market_path.is_file() else None
    if supplied_market is not None:
        supplied_market["date"] = pd.to_datetime(supplied_market.date)
    for year in range(first.year, last.year + 1):
        start = max(first, pd.Period(f"{year}-01", "M"))
        stop = min(last, pd.Period(f"{year}-12", "M"))
        raw_start = year - 4
        stocks = cache.read("monthly", MONTHLY_SQL, raw_start, year)
        daily = cache.read("daily", DAILY_SQL, raw_start, year)
        daily.date = pd.to_datetime(daily.date)
        daily = daily.loc[daily.listed].copy()
        stocks.date = month_end(stocks.date)
        stocks["sic2"] = pd.to_numeric(stocks.sic2, errors="coerce").where(lambda s: s.between(1, 99))
        latest_needed = (stop - 1).to_timestamp("M")
        trade_days = pd.DatetimeIndex(daily.loc[daily.date.le(latest_needed), "date"].unique())
        if trade_days.empty or trade_days.max().to_period("M") != latest_needed.to_period("M"):
            raise ValueError(
                f"CRSP daily stock data do not reach the last formation month {latest_needed:%Y-%m}"
            )
        if supplied_market is None:
            market = _index_history(cache, raw_start, year, trade_days)
        else:
            market = supplied_market.loc[supplied_market.date.dt.year.between(raw_start, year)]
            if not trade_days.difference(market.loc[market.mkt_ret.notna(), "date"]).empty:
                raise ValueError(
                    "market_daily.parquet has missing equal-weighted market returns on stock trading days"
                )
        links = cache.read("ccm", LINK_SQL, raw_start, year).drop_duplicates()
        links["gvkey"] = links.gvkey.astype(str)
        links["linkdt"] = pd.to_datetime(links.linkdt).fillna(pd.Timestamp("1900-01-01"))
        links["linkenddt"] = pd.to_datetime(links.linkenddt)
        listed = stocks.loc[stocks.exchcd.isin([1, 2, 3])]
        raw = listed.loc[
            (listed.market_cap > 0)
            & listed.delisting.fillna("N").eq("N")
            & listed.date.between((start - 1).to_timestamp("M"), latest_needed),
            ["permno", "date", "sic2", "sp500", "market_cap", "exchcd"],
        ].reset_index(drop=True)
        if raw.empty:
            raise ValueError(f"CRSP has no eligible formation stocks for {start} through {stop}")
        signals = market_features(listed, daily, market)
        raw = raw.merge(signals, on=["permno", "date"], how="left", validate="1:1")
        raw = raw.merge(series[list(MACROS)], on="date", how="left", validate="m:1")
        raw["target_date"] = raw.date + pd.offsets.MonthEnd(1)
        realised = stocks[["permno", "date", "ret"]].rename(columns={"date": "target_date"})
        raw = raw.merge(realised, on=["permno", "target_date"], how="left", validate="1:1")
        raw["excess_return"] = raw.ret - raw.target_date.map(series.rf)
        begin = (start - 24).to_timestamp("M")
        available_q = quarterly.loc[quarterly.datadate.between(begin, latest_needed)]
        available_a = annual.loc[annual.datadate.between(begin, latest_needed)]
        for records, lag in ((available_a, 6), (available_q, 4)):
            cols = [c for c in records if c not in ("datadate", "gvkey", "rdq")]
            raw = pd.concat([raw, align_accounts(raw, records, links, cols, lag)], axis=1)
        raw["gvkey"] = raw.account_gvkey.fillna(raw.q_gvkey)
        events = _earnings_events(available_q, links, daily, market.date)
        if events.empty:
            raw[["ear", "aeavol"]] = np.nan
        else:
            events = events.rename(columns={"gvkey": "q_gvkey"})
            raw = raw.merge(events, on=["permno", "q_gvkey", "q_end"], how="left", validate="m:1")
            raw.loc[raw.event_known.gt(raw.date), ["ear", "aeavol"]] = np.nan
        # For the stock characteristic, replace fiscal cap with fiscal-year December cap
        # only once that December is observed. Use fiscal cap for earlier formations.
        dec_history = stocks.loc[stocks.date.dt.month.eq(12), ["permno", "date", "market_cap"]].copy()
        dec_history["fiscal_year"] = dec_history.date.dt.year
        dec_history = dec_history.rename(columns={"date": "bm_dec_date", "market_cap": "bm_dec_cap"})
        raw["fiscal_year"] = pd.to_datetime(raw.a_end).dt.year
        raw = raw.merge(dec_history, on=["permno", "fiscal_year"], how="left", validate="m:1")
        usable_dec = raw.bm_dec_date.le(raw.date) & raw.bm_dec_cap.gt(0)
        raw["bm"] = raw.bm.mask(usable_dec, raw.be / raw.bm_dec_cap.where(usable_dec))
        raw["bm_ia"] = raw.bm
        raw = finish_peer_features(raw)
        # June sorts use the report from the preceding calendar year and last December's raw equity.
        dec = stocks.loc[stocks.date.dt.month.eq(12), ["permno", "date", "market_cap"]].copy()
        dec["sort_year"] = dec.date.dt.year
        dec.rename(columns={"market_cap": "dec_cap"}, inplace=True)
        raw["sort_year"] = raw.date.dt.year - 1
        raw = raw.merge(
            dec[["permno", "sort_year", "dec_cap"]],
            on=["permno", "sort_year"],
            how="left",
            validate="m:1",
        )
        prior_year = pd.to_datetime(raw.a_end).dt.year.eq(raw.sort_year)
        raw["sort_bm"] = (raw.be / raw.dec_cap.where(raw.dec_cap.gt(0))).where(prior_year)
        raw["sort_inv"], raw["sort_op"] = raw.inv.where(prior_year), raw.op.where(prior_year)
        raw["sort_mom"] = raw.mom12m
        keys = [
            "permno",
            "date",
            "target_date",
            "sic2",
            "market_cap",
            "exchcd",
            "sp500",
            "excess_return",
            "ret",
            "sort_bm",
            "sort_op",
            "sort_inv",
            "sort_mom",
        ]
        yield raw[[*keys, *MACROS, *CHARS]]


def snapshot_config(debug, seed, inputs):
    """Scientific clock and lineage of this immutable panel."""
    from settings import END_DATE, START_DATE

    return {
        "debug": bool(debug), "seed": int(seed) if debug else None,
        "start": "2000-01" if debug else START_DATE.strftime("%Y-%m"),
        "end": "2003-12" if debug else END_DATE.strftime("%Y-%m"),
        "inputs": None if debug else str(Path(inputs).resolve()), "schema": 2,
        "construction_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_text(encoding="utf-8").encode()).hexdigest()
            for name in ("data.py", "features.py", "accounting.py", "market_features.py")
        },
    }


def snapshot_path(data_dir, debug=True, seed=32800):
    """Changing sample dates, fixture seed or feature code produces a new snapshot."""
    cfg = snapshot_config(debug, seed, data_dir / "inputs")
    key = {k: v for k, v in cfg.items() if k != "inputs"}
    signature = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    return data_dir / ("debug" if debug else "real") / f"{cfg['start']}_{cfg['end']}_{signature}"


def prepare_data(data_dir, debug=True, username="jiaruifeng", seed=32800, *, inputs=None):
    """Publish tidy data; only explicit real mode opens authenticated data sources."""
    data_dir = Path(data_dir)
    directory = snapshot_path(data_dir, debug, seed)
    directory.parent.mkdir(parents=True, exist_ok=True)
    explicit_inputs = inputs is not None
    inputs = Path(inputs) if explicit_inputs else data_dir / "inputs"
    config = snapshot_config(debug, seed, inputs)
    first, last = pd.Period(config["start"], "M"), pd.Period(config["end"], "M")
    if last < first:
        raise ValueError("END_DATE precedes START_DATE in settings.py")
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous = dict(prior.get("config", {}))
        current = dict(config)
        # A completed snapshot can move to a shared filesystem. An explicitly
        # requested replacement input location still selects a different vintage.
        if not explicit_inputs:
            previous.pop("inputs", None)
            current.pop("inputs", None)
        required = ["panel.parquet", "monthly.parquet", "coverage.parquet"]
        if not debug:
            required.append("fundq_calendar_audit.csv")
        complete = all((directory / name).is_file() for name in required)
        if previous == current and complete:
            return directory
        raise FileExistsError(
            f"An existing snapshot in {directory} uses another configuration. "
            "Choose a different work directory to preserve that vintage."
        )
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Incomplete output directory: {directory}. Choose a new work directory.")
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw_cache = None
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".prepare-") as staging:
        stage = Path(staging) / "snapshot"
        stage.mkdir()
        if debug:
            raw, monthly = _fixture(seed)
            batches = (raw,)
        else:
            inputs.mkdir(parents=True, exist_ok=True)
            monthly = _public_series(inputs)
            raw_cache = _RawCache(inputs / "wrds", username)
            batches = _real_batches(
                raw_cache, inputs, first, last, monthly,
                audit_path=stage / "fundq_calendar_audit.csv",
            )
        covs, unique_by_decade = [], {}
        writer = None
        count = 0
        try:
            for raw in batches:
                if raw.empty:
                    continue
                for decade, subset in raw.groupby(raw.date.dt.year // 10 * 10):
                    unique_by_decade.setdefault(decade, set()).update(subset.permno)
                compact, cov = rank_and_count(raw)
                for col in ("sic2", "exchcd"):
                    compact[col] = compact[col].astype("Int16")
                table = pa.Table.from_pandas(compact, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(stage / "panel.parquet", table.schema, compression="zstd")
                    schema = table.schema
                writer.write_table(table.cast(schema))
                count += len(compact)
                covs.append(cov)
        finally:
            if raw_cache is not None and raw_cache.db is not None:
                raw_cache.db.close()
            if writer is not None:
                writer.close()
        if not count or not sum(c.n_labels.sum() for c in covs):
            raise ValueError("No labelled stock-months in the requested sample")
        coverage = pd.concat(covs, ignore_index=True)
        requested = pd.period_range(config["start"], config["end"], freq="M")
        labelled = pd.PeriodIndex(coverage.loc[coverage.n_labels.gt(0), "date"], freq="M") + 1
        missing_months = requested.difference(labelled)
        if len(missing_months):
            raise ValueError(
                f"No labelled stock-months in requested months: {list(map(str, missing_months))}"
            )
        coverage["n_securities_decade"] = (coverage.date.dt.year // 10 * 10).map(
            {d: len(names) for d, names in unique_by_decade.items()}
        )
        coverage.to_parquet(stage / "coverage.parquet", index=False)
        monthly.to_parquet(stage / "monthly.parquet", index=False)
        sources = {} if debug else {p.name: _digest(p) for p in inputs.iterdir() if p.is_file()}
        meta = {
            "config": config,
            **({} if debug else {"created_utc": datetime.now(timezone.utc).isoformat()}),
            "stock_months": count,
            "forming_stocks_per_month": [int(coverage.stocks.min()), int(coverage.stocks.max())],
            "n_characteristics": len(CHARS),
            "source": (
                "seeded synthetic stock-months"
                if debug
                else "WRDS CIZ/Compustat/CCM, Goyal, French, FRED"
            ),
            "last_nonmissing_public_month": {
                k: (
                    str(monthly.loc[monthly[k].notna(), "date"].max().to_period("M"))
                    if monthly[k].notna().any()
                    else None
                )
                for k in [
                    *MACROS,
                    "rf",
                    "mktrf",
                    "smb",
                    "hml",
                    "rmw",
                    "cma",
                    "mom",
                    "sp500_return",
                    "recession",
                ]
            },
            "source_files_sha256": sources,
            "WRDS_partitions": {} if debug else {p.name: sig for p, sig in raw_cache.files.items()},
            "sha256": {
                p.name: _digest(p) for p in sorted(stage.iterdir())
                if p.suffix == ".parquet" or p.name == "fundq_calendar_audit.csv"
            },
        }
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if directory.exists() and not any(directory.iterdir()):
            directory.rmdir()
        try:
            stage.rename(directory)
        except OSError as error:
            if manifest_path.is_file() and json.loads(manifest_path.read_text())["config"] == config:
                return directory  # An identical concurrent prepare already completed.
            if getattr(error, "winerror", None) != 650:
                raise
            # Windows virtualised temp volumes sometimes reject all renames. Publish the
            # completion manifest last so consumers cannot read a partially copied panel.
            directory.mkdir()
            for name in meta["sha256"]:
                shutil.copyfile(stage / name, directory / name)
            shutil.copyfile(stage / "manifest.json", manifest_path)
    return directory
