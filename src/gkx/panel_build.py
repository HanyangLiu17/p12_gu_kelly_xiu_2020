"""Integrate dated components into one common A panel for all 13 models.

Currency treatment is a required explicit argument. This module implements an
USD-statements option for review; it must not be selected silently for a run.
No author-provided panel, simulated input or model prediction enters this build.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .accounting_features import annual_features, divide, quarterly_features
from .availability import attach_statements, effective_links, industry_adjustments
from .characteristic_schema import ANNUAL, CHARACTERISTICS, MACROS, QUARTERLY
from .panel_primitives import assert_unique, rank_characteristics
from .splits import validate_information_timing


INDUSTRY_ANNUAL = frozenset("bm_ia cfp_ia chatoia chempia chpmia herf mve_ia pchcapx_ia tb".split())
ANNUAL_HELPERS = ("sale", "curcd", "_book_equity", "_operating_profit", "_market_equity_fiscal",
                  "_chato", "_chpm", "_pchcapx", "_tb", "_ms_roa", "_ms_cfroa", "_ms_cfo_exceeds_ni",
                  "_ms_xrd", "_ms_capx", "_ms_xad")
QUARTERLY_HELPERS = ("curcdq", "_ms_sgrvol")


def financial_features(normalized, frequency, *, currency_policy, fiscal_cpi=None):
    """Build own-firm formulas; retain masked/foreign filings as dated blockers.

    Compute histories in their original reporting currencies before applying
    the explicit policy. A currency change is never silently bridged by dropping
    foreign reports from the history. Announcement returns/volume are separately
    computed from CRSP and do not depend on accounting currency.
    """
    if currency_policy != "usd_statements_only":
        raise ValueError("Choose and record a supported accounting currency policy before building the panel.")
    good = normalized.loc[normalized._statement_usable].copy()
    if frequency == "annual":
        computed = annual_features(good, fiscal_cpi)
        signals = sorted(ANNUAL.difference(INDUSTRY_ANNUAL))
        helpers, currency = list(ANNUAL_HELPERS), "curcd"
    elif frequency == "quarterly":
        computed = quarterly_features(good)
        signals = sorted(QUARTERLY.difference(["aeavol", "ear", "ms"]))
        helpers, currency = list(QUARTERLY_HELPERS), "curcdq"
    else:
        raise ValueError("frequency must be annual or quarterly.")
    keys = ["gvkey", "datadate"]
    numeric = [name for name in [*signals, *helpers] if name != currency]
    base = normalized[[*keys, "available_month", "_statement_usable", currency]].copy()
    base = base.merge(computed[[*keys, *numeric]], on=keys, how="left", validate="one_to_one")
    accepted = base._statement_usable & base[currency].eq("USD")
    base.loc[~accepted, numeric] = np.nan
    base["_accounting_accepted"] = accepted
    assert_unique(base, keys, f"{frequency} formula output")
    return base


def realized_monthly_returns(monthly, delist):
    """Actual SIZ labels, including delisting-only months, without future filters.

    Formation eligibility is decided elsewhere. A subsequent exchange change,
    missing price or missing next-month characteristic cannot remove a known
    holding's return. Observed delisting returns enter once, never a haircut.
    """
    stock = monthly[["permno", "date", "ret"]].copy()
    stock_months = pd.PeriodIndex(pd.to_datetime(stock.date), freq="M")
    if stock_months.hasnans:
        raise ValueError("Missing raw monthly outcome date.")
    stock["target_month"] = stock_months.astype(str)
    events = delist[["permno", "dlstdt", "dlret"]].copy()
    event_months = pd.PeriodIndex(pd.to_datetime(events.dlstdt), freq="M")
    if event_months.hasnans:
        raise ValueError("Missing delisting outcome date.")
    events["target_month"] = event_months.astype(str)
    keys = ["permno", "target_month"]
    assert_unique(stock, keys, "raw monthly outcome")
    assert_unique(events, keys, "delisting outcome")
    result = stock[keys+["ret"]].merge(events[keys+["dlret"]], on=keys, how="outer", validate="one_to_one")
    if (result[["ret", "dlret"]] < -1).any().any() or np.isinf(result[["ret", "dlret"]]).any().any():
        raise ValueError("Invalid raw simple return in the outcome source.")
    both = result.ret.notna() & result.dlret.notna()
    result["realized_return"] = result.ret.combine_first(result.dlret)
    result.loc[both, "realized_return"] = (1+result.loc[both, "ret"])*(1+result.loc[both, "dlret"])-1
    return result[[*keys, "realized_return"]]


def index_membership(stock_months, index_history):
    """Membership at formation month end; multiple overlapping episodes mean in."""
    base = stock_months[["permno", "asof_month"]].copy().reset_index(drop=True)
    base["asof_month"] = pd.PeriodIndex(base.asof_month, freq="M").astype(str)
    assert_unique(base, ["permno", "asof_month"], "index membership request")
    records = index_history[["permno", "start", "ending"]].copy()
    records["start"] = pd.to_datetime(records.start)
    records["ending"] = pd.to_datetime(records.ending).fillna(pd.Timestamp("2262-04-11"))
    history = base.merge(records, on="permno", how="left")
    end = pd.PeriodIndex(history.asof_month, freq="M").to_timestamp("M")
    history["sp500"] = history.start.le(end) & history.ending.ge(end)
    result = history.groupby(["permno", "asof_month"], observed=True).sp500.any().reset_index()
    return base.merge(result, on=["permno", "asof_month"], how="left", validate="one_to_one").sp500


def assemble_year(market, annual, quarterly, links, macro, index_history,
                  outcomes, december_equity, events, *, target_start="1957-03", target_end="2024-12"):
    """One year's formation observations; rank before checking next-month labels."""
    f = market.copy().reset_index(drop=True)
    f["asof_month"] = pd.PeriodIndex(f.asof_month, freq="M").astype(str)
    f["target_month"] = (pd.PeriodIndex(f.asof_month, freq="M")+1).astype(str)
    f = f.loc[f.target_month.between(target_start, target_end)].reset_index(drop=True)
    assert_unique(f, ["permno", "asof_month"], "formation panel")
    validate_information_timing(f)
    mapped = effective_links(f, links)
    f["gvkey"] = mapped.gvkey
    annual_columns = sorted(ANNUAL.difference(INDUSTRY_ANNUAL)) + list(ANNUAL_HELPERS)
    quarterly_columns = sorted(QUARTERLY.difference(["aeavol", "ear", "ms"])) + list(QUARTERLY_HELPERS)
    annual_attached = attach_statements(f, mapped, annual, annual_columns, "a", 18)
    quarterly_attached = attach_statements(f, mapped, quarterly, quarterly_columns, "q", 10)
    f = pd.concat([f, annual_attached, quarterly_attached], axis=1)
    f = industry_adjustments(f)
    # Events belong to the actual attached fiscal quarter and effective company,
    # not whichever earnings date happens to be nearest in calendar time.
    for date in ["a_datadate", "a_available", "q_datadate", "q_available"]:
        f[date] = pd.to_datetime(f[date])
    ev = events.rename(columns={"datadate": "q_datadate"}).copy()
    ev["q_datadate"] = pd.to_datetime(ev.q_datadate)
    assert_unique(ev, ["permno", "gvkey", "q_datadate"], "earnings event output")
    f = f.merge(ev, on=["permno", "gvkey", "q_datadate"], how="left", validate="many_to_one")
    known = pd.to_datetime(f.event_known).le(pd.PeriodIndex(f.asof_month, freq="M").to_timestamp("M"))
    quarter_month = pd.PeriodIndex(f.q_datadate, freq="M")
    age = pd.PeriodIndex(f.asof_month, freq="M").asi8-quarter_month.asi8
    f.loc[~known | quarter_month.isna() | (age > 10), ["ear", "aeavol"]] = np.nan
    f["sp500"] = index_membership(f, index_history).to_numpy()
    missing = set(CHARACTERISTICS).difference(f.columns)
    if missing:
        raise ValueError(f"Unimplemented characteristics: {sorted(missing)}")
    # Unranked portfolio characteristics use only preceding-calendar-year filings
    # and preceding December CRSP dollars; Compustat money is USD millions.
    f = f.merge(december_equity, on="permno", how="left", validate="many_to_one")
    year = pd.PeriodIndex(f.asof_month, freq="M").year
    prior_year = pd.to_datetime(f.a_datadate).dt.year.eq(year-1)
    positive_book = f._book_equity.gt(0)
    f["sort_bm"] = (f._book_equity*1e6 / f.december_market_equity.where(f.december_market_equity > 0)).where(prior_year & positive_book)
    f["sort_inv"] = f.agr.where(prior_year)
    f["sort_op"] = divide(f._operating_profit, f._book_equity).where(prior_year & positive_book)
    f["sort_mom"] = f.mom12m
    f["portfolio_eligible"] = f.shrcd.isin([10, 11]) & f.market_equity.gt(0)
    f["market_equity_lag"] = f.market_equity
    predictors = macro[["month", *[f"macro_{name}" for name in MACROS]]].rename(columns={"month": "asof_month"})
    f = f.merge(predictors, on="asof_month", how="left", validate="many_to_one")
    f = f.merge(outcomes, on=["permno", "target_month"], how="left", validate="one_to_one")
    risk_free = macro[["month", "risk_free"]].rename(columns={"month": "target_month", "risk_free": "realized_risk_free"})
    f = f.merge(risk_free, on="target_month", how="left", validate="many_to_one")
    if f.realized_risk_free.isna().any():
        raise ValueError("Missing realized monthly risk-free return.")
    f["y_true"] = f.realized_return-f.realized_risk_free
    if not np.isfinite(f[[f"macro_{name}" for name in MACROS]].to_numpy(dtype=float)).all():
        raise ValueError("Missing/invalid formation-month macro predictor.")
    unranked = f[["permno", "asof_month", "target_month", *CHARACTERISTICS]].copy()
    if np.isinf(unranked[list(CHARACTERISTICS)].to_numpy(dtype=float)).any():
        raise ValueError("Infinite unranked characteristic requires formula review.")
    coverage = unranked.groupby("asof_month")[list(CHARACTERISTICS)].count()
    coverage.insert(0, "stocks", f.groupby("asof_month").size())
    coverage.insert(1, "labels", f.y_true.notna().groupby(f.asof_month).sum())
    ranked = rank_characteristics(f, list(CHARACTERISTICS))
    metadata = ["permno", "permco", "asof_month", "target_month", "sic2", "exchcd", "shrcd", "gvkey",
                "a_datadate", "a_available", "q_datadate", "q_available", "curcd", "curcdq",
                "market_equity_lag", "sp500", "sort_bm", "sort_inv", "sort_op", "sort_mom", "portfolio_eligible",
                "realized_return", "realized_risk_free", "y_true"]
    metadata = [name for name in metadata if name in ranked]
    columns = [*metadata, *CHARACTERISTICS, *[f"macro_{name}" for name in MACROS]]
    ranked = ranked[columns].copy()
    ranked[list(CHARACTERISTICS)] = ranked[list(CHARACTERISTICS)].astype("float32")
    if not np.isfinite(ranked[list(CHARACTERISTICS)].to_numpy()).all():
        raise ValueError("Incomplete post-imputation characteristics.")
    return ranked, unranked, coverage.reset_index()
