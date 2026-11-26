"""Predeclared checks. Retain estimates and failures so a reviewer can diagnose discrepancies."""

from pathlib import Path

import numpy as np
import pandas as pd

from .features import CHARS


def write_validation(folder, panel, coverage, market, *, months, debug):
    folder = Path(folder)
    dates = pd.DatetimeIndex(months).to_period("M").unique().sort_values()
    original = dates.equals(pd.period_range("1987-01", "2016-12", freq="M"))
    rows = []

    def record(name, value, target, tolerance, unit, reference, applicable=True):
        status = (
            (
                "outside tolerance"
                if not np.isfinite(value) or abs(value - target) > tolerance
                else "pass"
            )
            if applicable
            else "not applicable"
        )
        rows.append(
            (name, value if applicable else np.nan, target, tolerance, unit, status, reference)
        )

    record(
        "Duplicate formation keys",
        panel.duplicated(["date", "permno"]).sum(),
        0,
        0,
        "rows",
        "One observation per CRSP security and formation month",
    )
    by_month = panel.groupby("date").size()
    recorded = coverage.set_index("date").stocks.reindex(by_month.index)
    difference = (by_month - recorded).abs().max() if recorded.notna().all() else np.nan
    record(
        "Coverage totals agree with the cleaned panel",
        difference,
        0,
        0,
        "stocks",
        "Number eligible at formation, independently counted before model fitting",
    )
    counts = coverage.loc[:, list(CHARS)]
    invalid = counts.isna() | counts.lt(0) | counts.gt(coverage.stocks, axis=0)
    record(
        "Invalid pre-imputation characteristic counts",
        invalid.sum().sum(),
        0,
        0,
        "cells",
        "Each of 94 observed counts must lie between zero and the eligible universe",
    )

    fees = pd.read_csv(folder / "cost_monthly.csv")
    zero = fees[fees.cost_bps.eq(0)].dropna(subset=["gross", "net"])
    record(
        "Zero-cost long-short return identity",
        (zero.net - zero.gross).abs().max(),
        0,
        1e-12,
        "decimal",
        "Gross and net portfolio returns at zero bps",
    )

    fixed = pd.read_csv(folder / "fixed_portfolio_monthly.csv", parse_dates=["date"])
    constituents = fixed.loc[
        fixed.portfolio.eq("S&P 500"), ["date", "realized"]
    ].drop_duplicates()
    published = market.set_index("date").eval("sp500_return - rf").rename("external")
    joined = constituents.set_index("date").join(published).dropna()
    # Report missing months explicitly so a good MAE cannot hide incomplete coverage.
    record(
        "Independent S&P portfolio return overlap",
        len(joined) / len(dates),
        1,
        0.05,
        "share of months",
        "Dated CRSP constituents versus Goyal crsp_spvw minus monthly RF",
        applicable=not debug,
    )
    record(
        "Independent S&P excess return mean absolute difference",
        (joined.realized - joined.external).abs().mean(),
        0,
        0.015,
        "decimal per month",
        "Bottom-up cap-weighted return versus Goyal crsp_spvw minus monthly RF",
        applicable=not debug,
    )

    t1 = pd.read_csv(folder / "table_01.csv", index_col=0)
    t5 = pd.read_csv(folder / "table_05.csv", index_col=0)
    t7 = pd.read_csv(folder / "table_07.csv", index_col=[0, 1])
    t8 = pd.read_csv(folder / "table_08.csv", index_col=[0, 1])
    only_original = original and not debug
    for universe, expected in [("All", 0.40), ("Top 1,000", 0.70), ("Bottom 1,000", 0.46)]:
        record(
            f"Table 1 {universe} NN3 predictive R-squared",
            t1.at[universe, "NN3"],
            expected,
            0.20,
            "percentage points",
            "GKX (2020) Table 1",
            only_original,
        )
    record(
        "Table 7 value-weighted NN4 long-short Sharpe",
        t7.at[("NN4", "H-L"), "SR"],
        1.35,
        0.35,
        "annualized Sharpe",
        "GKX (2020) Table 7",
        only_original,
    )
    record(
        "Table 5 S&P 500 NN3 predictive R-squared",
        t5.at["S&P 500", "NN3"],
        1.80,
        0.75,
        "percentage points",
        "GKX (2020) Table 5, Panel A",
        only_original,
    )
    for scheme, model, expected in [
        ("VW", "OLS-3", 58.20),
        ("VW", "NN3", 123.50),
        ("EW", "NN3", 113.76),
    ]:
        record(
            f"Table 8 {scheme} {model} turnover",
            t8.at[(scheme, "Turnover(%)"), model],
            expected,
            15,
            "percentage points",
            "GKX (2020) Table 8, monthly turnover",
            only_original,
        )
    result = pd.DataFrame(
        rows,
        columns=["check", "observed", "target", "tolerance", "unit", "status", "reference"],
    )
    result.to_csv(folder / "validation.csv", index=False)
    return result


def require_passes(path):
    results = pd.read_csv(path)
    failed = results.loc[results.status.eq("outside tolerance"), "check"].tolist()
    if failed:
        raise ValueError(
            f"Validation outside prespecified tolerances: {', '.join(failed)}. See {path}"
        )
