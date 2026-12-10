"""Build and validate the Gu–Kelly–Xiu monthly point-in-time panel."""

import numpy as np
import pandas as pd

from gkx_accounting_features import (
    annual_features,
    attach_accounts,
    finish_peer_features,
    quarterly_features,
)
from gkx_market_features import (
    market_features,
    read_daily_window,
    terminal_month_returns,
)

# Table A.6, https://dachxiu.chicagobooth.edu/download/ML_supp.pdf
CHARACTERISTICS = tuple(
    """
    absacc acc aeavol age agr baspread beta betasq bm bm_ia cash cashdebt cashpr
    cfp cfp_ia chatoia chcsho chempia chinv chmom chpmia chtx cinvest convind
    currat depr divi divo dolvol dy ear egr ep gma grcapx grltnoa herf hire
    idiovol ill indmom invest lev lgr maxret mom12m mom1m mom36m mom6m ms mvel1
    mve_ia nincr operprof orgcap pchcapx_ia pchcurrat pchdepr pchgm_pchsale
    pchquick pchsale_pchinvt pchsale_pchrect pchsale_pchxsga pchsaleinv pctacc
    pricedelay ps quick rd rd_mve rd_sale realestate retvol roaq roavol roeq
    roic rsup salecash saleinv salerec secured securedind sgr sin sp std_dolvol
    std_turn stdacc stdcf tang tb turn zerotrade
""".split()
)
MONTHLY = tuple(
    """
    baspread beta betasq chmom dolvol idiovol ill indmom maxret mom12m mom1m
    mom36m mom6m mvel1 pricedelay retvol std_dolvol std_turn turn zerotrade
""".split()
)
QUARTERLY = tuple(
    """
    aeavol cash chtx cinvest ear ms nincr roaq roavol roeq rsup stdacc stdcf
""".split()
)
MACRO_PREDICTORS = tuple(
    f"macro_{m}" for m in ("dp", "ep", "bm", "ntis", "tbl", "tms", "dfy", "svar")
)
FREQUENCY = {
    name: (
        "monthly" if name in MONTHLY else "quarterly" if name in QUARTERLY else "annual"
    )
    for name in CHARACTERISTICS
}
ANNUAL = tuple(name for name in CHARACTERISTICS if FREQUENCY[name] == "annual")
BINARY_CHARACTERISTICS = frozenset(
    ("convind", "divi", "divo", "rd", "securedind", "sin")
)
ACCOUNT_DATES = (
    "annual_datadate",
    "annual_available_date",
    "quarterly_datadate",
    "quarterly_available_date",
)
STOCK_FIELDS = ("permno", "date", "ret", "market_cap", "exchcd", "sic2", "sp500")


def require_columns(frame, names, source):
    """Reject an input that lacks any required field."""
    missing = sorted(set(names) - set(frame.columns))
    if missing:
        raise ValueError(f"{source} lacks required columns: {', '.join(missing)}")


def check_keys(frame, keys, source):
    """Reject duplicate or null keys before merging data sources."""
    require_columns(frame, keys, source)
    if frame[list(keys)].isna().any().any() or frame.duplicated(list(keys)).any():
        raise ValueError(f"{source} has null or duplicate keys for {', '.join(keys)}")


def month_end(values):
    """Normalize date values to the calendar month-end."""
    return pd.to_datetime(values, errors="raise").dt.to_period("M").dt.to_timestamp("M")


def _clip_period(panel, start, end):
    target = panel.target_date
    return panel.loc[
        target.ge(
            pd.Period(start, "M").to_timestamp("M")
            if start is not None
            else target.min()
        )
        & target.le(
            pd.Period(end, "M").to_timestamp("M") if end is not None else target.max()
        )
    ]


def _daily_events(accounts, daily, market, links):
    """Attach announcement returns and volume using the surrounding exchange days."""
    result = accounts.copy()
    events = result.loc[result.rdq.notna(), ["gvkey", "datadate", "rdq"]].reset_index(
        drop=True
    )
    if daily is None or market is None or events.empty:
        return result

    candidates = events.merge(links, on="gvkey")
    active = candidates.linkdt.le(candidates.rdq) & (
        candidates.linkenddt.isna() | candidates.linkenddt.ge(candidates.rdq)
    )
    candidates = candidates.loc[active].copy()
    if candidates.empty:
        return result
    counts = candidates.groupby(["gvkey", "datadate"]).permno.transform("nunique")
    candidates = candidates.loc[counts.eq(1)].drop_duplicates(["gvkey", "datadate"])
    calendar = pd.DatetimeIndex(pd.to_datetime(market.date)).sort_values().unique()
    center = calendar.searchsorted(candidates.rdq)
    candidates = candidates.loc[(center >= 30) & (center + 1 < len(calendar))].copy()
    if candidates.empty:
        return result
    center = calendar.searchsorted(candidates.rdq)
    candidates["event_end"] = calendar[center + 1]
    event_metrics = [
        _measure_events(entries, calendar, daily)
        for _, entries in candidates.groupby(candidates.rdq.dt.year)
    ]
    metrics = pd.concat(event_metrics, ignore_index=True)
    result = result.merge(
        metrics,
        on=["gvkey", "datadate"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_derived"),
    )
    for name in ("ear", "aeavol"):
        result[name] = result[name].fillna(result.pop(f"{name}_derived"))
    return result


def _measure_events(candidates, calendar, daily):
    """Read one announcement year and measure the surrounding trading sessions."""
    center = calendar.searchsorted(candidates.rdq)
    offsets = (*range(-30, -9), -1, 0, 1)
    windows = pd.concat(
        [
            candidates[["permno", "gvkey", "datadate"]].assign(
                date=calendar[center + offset], offset=offset
            )
            for offset in offsets
        ],
        ignore_index=True,
    )
    history = read_daily_window(
        daily,
        windows.date.min(),
        windows.date.max(),
        ("permno", "date", "ret", "volume"),
    )
    history["date"] = pd.to_datetime(history.date).dt.normalize()
    windows = windows.merge(
        history, on=["permno", "date"], how="left", validate="many_to_one"
    )
    before = (
        windows.loc[windows.offset.le(-10)].groupby(["gvkey", "datadate"]).volume.mean()
    )
    during = windows.loc[windows.offset.ge(-1)].groupby(["gvkey", "datadate"])
    metrics = pd.DataFrame(
        {
            "ear": during.ret.sum(min_count=3),
            "aeavol": during.volume.mean().where(during.volume.count().eq(3))
            / before.where(before.gt(0))
            - 1,
        }
    )
    return metrics.reset_index().merge(
        candidates[["gvkey", "datadate", "event_end"]],
        on=["gvkey", "datadate"],
        validate="one_to_one",
    )


def _benchmark_signals(panel, stocks):
    """Create raw sorts for June accounting portfolios and rolling momentum."""
    panel = panel.copy()
    if "_book_equity" in panel:
        december = stocks.loc[
            stocks.date.dt.month.eq(12), ["permno", "date", "market_cap"]
        ].copy()
        december["year"] = december.date.dt.year
        equity_by_year = december.set_index(["permno", "year"]).market_cap
        prior_year = panel.date.dt.year - 1
        keys = pd.MultiIndex.from_arrays([panel.permno, prior_year])
        prior_cap = pd.Series(
            equity_by_year.reindex(keys).to_numpy(), index=panel.index
        )
        fiscal_matches = panel.annual_datadate.dt.year.eq(prior_year)
        for name, signal in (
            ("sort_bm", panel._book_equity / prior_cap.where(prior_cap.gt(0))),
            ("sort_op", panel.operprof),
            ("sort_inv", -panel.agr),
        ):
            if name not in panel:
                panel[name] = signal.where(fiscal_matches)
    for name, fallback in (
        ("sort_bm", "bm"),
        ("sort_op", "operprof"),
        ("sort_mom", "mom12m"),
    ):
        if name not in panel and fallback in panel:
            panel[name] = panel[fallback]
    if "sort_inv" not in panel and "agr" in panel:
        # Fama–French investment buckets use actual asset growth.
        panel["sort_inv"] = -panel.agr
    return panel


def prepare_panel(
    stocks,
    macros,
    *,
    annual=None,
    quarterly=None,
    links=None,
    daily=None,
    market=None,
    cpi=None,
    delists=None,
    start=None,
    end=None,
    feature_cache=None,
    feature_jobs=1,
):
    """Join formation observations at month t to the observed month t+1 return.

    Stock returns, risk-free returns and macro values use decimal units. Market
    equity and Compustat monetary amounts use millions of USD. The latest
    accounting observation must pass its filing lag and any supplied release
    date before it can enter the feature set.
    """
    require_columns(stocks, STOCK_FIELDS, "stock return history")
    require_columns(macros, ("date", "rf", *MACRO_PREDICTORS), "macro history")
    stocks = stocks.copy()
    stocks["date"] = month_end(stocks.date)
    check_keys(stocks, ("permno", "date"), "stock return history")
    stocks = stocks.sort_values(["permno", "date"]).reset_index(drop=True)
    if "sic2" in stocks:
        stocks["sic2"] = pd.to_numeric(stocks["sic2"], errors="coerce")
        stocks.loc[stocks["sic2"].le(0), "sic2"] = np.nan
    macros = macros.copy()
    macros["date"] = month_end(macros.date)
    check_keys(macros, ("date",), "macro history")
    macros = macros.set_index("date")

    missing = [name for name in MONTHLY if name not in stocks]
    if missing:
        first = None if start is None else (pd.Period(start, "M") - 1).to_timestamp("M")
        last_return = (
            stocks.date.max() if end is None else pd.Period(end, "M").to_timestamp("M")
        )
        last = last_return - pd.offsets.MonthEnd(1)
        calculated = market_features(
            stocks,
            daily=daily,
            market=market,
            first=first,
            last=last,
            cache=feature_cache,
            jobs=feature_jobs,
        )
        stocks[missing] = calculated[missing]

    returns = stocks[["permno", "date", "ret"]].rename(columns={"date": "target_date"})
    eligible = stocks.exchcd.isin((1, 2, 3)) & stocks.market_cap.gt(0)
    if "is_active" in stocks:
        eligible &= stocks.is_active.eq(True)
    if "securitytype" in stocks:
        eligible &= stocks.securitytype.eq("EQTY")
    panel = (
        stocks.loc[eligible]
        .drop(columns="ret")
        .assign(target_date=lambda frame: frame.date + pd.offsets.MonthEnd(1))
    )
    panel = _clip_period(panel, start, end if end is not None else stocks.date.max())
    panel = panel.reset_index(drop=True)
    if panel.empty:
        raise ValueError("No eligible stocks in the requested return period")
    panel = panel.merge(
        returns, on=["permno", "target_date"], how="left", validate="one_to_one"
    )
    if delists is not None and not delists.empty and panel.ret.isna().any():
        dl = delists.copy()
        dl["target_date"] = month_end(dl["delistingdt"])
        dl["delret"] = pd.to_numeric(dl["delret"], errors="coerce")
        dl = (
            dl.loc[np.isfinite(dl["delret"]) & dl["delret"].ge(-1.0)]
            .sort_values(["permno", "delistingdt"])
            .drop_duplicates(["permno", "target_date"], keep="last")
        )
        if not dl.empty:
            panel = panel.merge(
                dl[["permno", "target_date", "delret"]],
                on=["permno", "target_date"],
                how="left",
                validate="one_to_one",
            )
            panel["ret"] = panel["ret"].fillna(panel.pop("delret"))
    if daily is not None and market is not None and panel.ret.isna().any():
        last_stock_date = stocks.groupby("permno")["date"].max()
        terminal_missing = panel.loc[panel.ret.isna(), ["permno", "target_date"]]
        terminal_missing = terminal_missing.loc[
            terminal_missing["permno"].map(last_stock_date).le(
                terminal_missing["target_date"]
            )
        ]
        if not terminal_missing.empty:
            recovered = terminal_month_returns(terminal_missing, daily, market)
            if not recovered.empty:
                panel = panel.merge(
                    recovered, on=["permno", "target_date"], how="left", validate="1:1"
                )
                panel["ret"] = panel.ret.fillna(panel.pop("daily_terminal_return"))
    panel["rf"] = panel.target_date.map(macros.rf)
    panel["excess_return"] = panel.ret - panel.rf
    panel[list(MACRO_PREDICTORS)] = macros.reindex(panel.date)[
        list(MACRO_PREDICTORS)
    ].to_numpy()
    if annual is not None or quarterly is not None:
        if links is None:
            raise ValueError("Compustat observations require CRSP–Compustat links")
        links = links.copy()
        require_columns(links, ("permno", "gvkey", "linkdt", "linkenddt"), "CCM")
        links["gvkey"] = links.gvkey.astype("string")
        links["linkdt"] = pd.to_datetime(links.linkdt).fillna(
            pd.Timestamp("1900-01-01")
        )
        links["linkenddt"] = pd.to_datetime(links.linkenddt)
        if "linktype" in links:
            links = links.loc[links.linktype.isin(["LC", "LU"])]
        if "linkprim" in links:
            links = links.loc[links.linkprim.isin(["P", "C"])]
        panel = attach_accounts(
            panel,
            links,
            "annual",
            annual_features(annual, cpi=cpi) if annual is not None else None,
        )
        if quarterly is not None:
            quarterly = _daily_events(
                quarterly_features(quarterly), daily, market, links
            )
            panel = attach_accounts(panel, links, "quarterly", quarterly)
    panel = finish_peer_features(panel)
    panel = _benchmark_signals(panel, stocks)
    panel = panel.drop(columns=[name for name in panel if name.startswith("_")])
    empty_dates = {name: pd.NaT for name in ACCOUNT_DATES if name not in panel}
    empty_numeric = {
        name: np.nan
        for name in (*CHARACTERISTICS, "sort_bm", "sort_op", "sort_inv", "sort_mom")
        if name not in panel
    }
    return (
        panel.assign(**empty_dates, **empty_numeric)
        .sort_values(["date", "permno"])
        .reset_index(drop=True)
    )


def panel_features(panel, characteristics=CHARACTERISTICS, *, binary_mode="zero_one"):
    """Rank continuous characteristics on [-1, 1] and preserve {0, 1} binary indicators.

    Under `binary_mode='zero_one'` (default), continuous characteristics follow GKX
    Appendix equation (A.1) on [-1, 1] with missing ranks imputed to 0.0, while the six
    sparse binary indicators stay in {0, 1} so majority-zero indicators do not take a
    constant nonzero rank that trees hijack as a pure macro-time-series proxy. Pass
    `binary_mode='rank_zero'` to rank all 94 features including binaries.
    """
    if binary_mode not in {"rank_zero", "zero_one"}:
        raise ValueError("binary_mode must be 'rank_zero' or 'zero_one'")
    names = list(characteristics)
    require_columns(panel, ("date", *names), "formation panel")
    values = panel[names].replace([np.inf, -np.inf], np.nan).astype(float)
    if binary_mode == "zero_one":
        binary = [name for name in names if name in BINARY_CHARACTERISTICS]
        ranked_names = [name for name in names if name not in BINARY_CHARACTERISTICS]
    else:
        binary = []
        ranked_names = names
    parts = []
    if ranked_names:
        by_month = values[ranked_names].groupby(panel.date, sort=False)
        count = by_month.transform("count")
        ranks = by_month.rank(method="average")
        # Appendix equation (A.1) matches the empirical normalization; missing -> 0.0.
        scaled = (2 * ranks / (count + 1) - 1).fillna(0.0)
        parts.append(scaled)
    if binary:
        parts.append(values[binary].fillna(0.0).clip(0.0, 1.0))
    transformed = pd.concat(parts, axis=1)[names].astype("float32")
    return panel.drop(columns=names).join(transformed)


def coverage_by_year(panel, characteristics=CHARACTERISTICS):
    """Report each feature's finite pre-imputation count by formation year."""
    names = list(characteristics)
    require_columns(panel, ("date", *names), "formation panel")
    year = pd.to_datetime(panel.date).dt.year.rename("year")
    observations = panel[names].replace([np.inf, -np.inf], np.nan).notna()
    yearly = observations.groupby(year).sum()
    output = (
        yearly.rename_axis(columns="characteristic")
        .stack()
        .rename("observed")
        .reset_index()
    )
    output["frequency"] = output.characteristic.map(FREQUENCY)
    output["stock_months"] = output.year.map(observations.groupby(year).size())
    output["coverage"] = output.observed / output.stock_months
    return output[
        ["year", "frequency", "characteristic", "observed", "stock_months", "coverage"]
    ]
