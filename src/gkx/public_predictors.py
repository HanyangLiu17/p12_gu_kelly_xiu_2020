"""Welch-Goyal predictors/risk-free returns and a fiscal-period CPI deflator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .characteristic_schema import MACROS


def prepare_macro(monthly):
    """Predictors dated t; realized monthly Rfree is separately dated by return month.

    Goyal's Rfree is already a monthly simple return in decimal units. The tbl
    predictor is an annualized yield, and must not be substituted for Rfree.
    """
    raw = monthly.copy()
    raw.columns = raw.columns.astype(str).str.strip().str.lower()
    period = raw["yyyymm"].astype("Int64").astype(str)
    dates = pd.to_datetime(period, format="%Y%m", errors="raise").dt.to_period("M")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Missing/duplicate Goyal month.")
    price = raw["price"] if "price" in raw else raw["index"]
    dividend, earnings = raw["d12"], raw["e12"]
    if (price.dropna() <= 0).any() or (dividend.dropna() <= 0).any() or (earnings.dropna() <= 0).any():
        raise ValueError("Nonpositive index/dividend/earnings cannot enter log ratios.")
    output = pd.DataFrame({"month": dates.astype(str),
                           "macro_dp": np.log(dividend)-np.log(price),
                           "macro_ep": np.log(earnings)-np.log(price),
                           "macro_bm": raw["b/m"] if "b/m" in raw else raw["bm"],
                           "macro_ntis": raw["ntis"], "macro_tbl": raw["tbl"],
                           "macro_tms": raw["lty"]-raw["tbl"],
                           "macro_dfy": raw["baa"]-raw["aaa"], "macro_svar": raw["svar"],
                           "risk_free": raw["rfree"]})
    return output.sort_values("month").reset_index(drop=True)


def macro_sample(macro, start_month, end_month):
    dates = pd.PeriodIndex(macro.month, freq="M")
    selected = macro.loc[(dates >= start_month) & (dates <= end_month)].copy()
    required = pd.period_range(start_month, end_month, freq="M")
    if not pd.PeriodIndex(selected.month, freq="M").equals(required):
        raise ValueError("The required macro sample has missing months.")
    columns = [f"macro_{name}" for name in MACROS] + ["risk_free"]
    if not np.isfinite(selected[columns].to_numpy(dtype=float)).all():
        raise ValueError("Required macro/risk-free observations are unavailable.")
    return selected


def fiscal_cpi(monthly_cpi):
    """Average the preceding 12 monthly CPI values ending in each fiscal month.

    This avoids using a full calendar year's CPI for a firm whose fiscal year
    ended earlier. The deflator is known by the annual six-month availability
    date. It remains a current-vintage, unrevised-index approximation.
    """
    frame = monthly_cpi.rename(columns={"observation_date": "date"}).copy()
    dates = pd.PeriodIndex(pd.to_datetime(frame["date"]), freq="M")
    if dates.hasnans or dates.has_duplicates:
        raise ValueError("Missing/duplicate CPI month.")
    series = pd.Series(pd.to_numeric(frame["CPIAUCNS"], errors="coerce").to_numpy(), index=dates).sort_index()
    series = series.reindex(pd.period_range(series.index.min(), series.index.max(), freq="M"))
    if (series.dropna() <= 0).any():
        raise ValueError("Nonpositive CPI.")
    return series.rolling(12, min_periods=12).mean().rename("fiscal_cpi")
