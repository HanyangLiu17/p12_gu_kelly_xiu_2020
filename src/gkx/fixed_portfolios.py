"""Ex ante holdings for Table 5, processed one month at a time.

Adapts the team's reviewed portfolios.py at
e2b1978d48ac1859ccf79903b5a8a407761dc6a6 to the shared original-WRDS panel.
Fama-French-style sorts use common shares; S&P holdings use dated membership.
These self-constructed market-cap weights need not equal published indexes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel_primitives import assert_unique

SORTS = {"bm": ("value", "growth", "neutral"), "inv": ("conservative", "aggressive", "neutral"),
         "op": ("robust", "weak", "neutral"), "mom": ("up", "down", "medium")}
FACTORS = ("S&P 500", "SMB", "HML", "RMW", "CMA", "UMD")
PORTFOLIOS = tuple(FACTORS)+tuple(f"{field}/{size} {label}" for field, labels in SORTS.items()
                                for size in ["Big", "Small"] for label in labels)


def assign_buckets(frame, field):
    signal = frame[f"sort_{field}"]
    eligible = frame.portfolio_eligible.eq(True) & frame.market_equity_lag.gt(0)
    valid = eligible & np.isfinite(signal)
    if field == "bm":
        valid &= signal.gt(0)
    nyse = eligible & frame.exchcd.eq(1)
    labels = pd.Series(None, index=frame.index, dtype=object)
    if not (nyse & valid).any():
        return labels
    lo, hi = signal.loc[nyse & valid].quantile([.3, .7])
    first, second = (0, 1) if field == "inv" else (1, 0)
    category = np.where(signal <= lo, first, np.where(signal > hi, second, 2))
    size = np.where(frame.market_equity_lag <= frame.loc[nyse, "market_equity_lag"].median(), "Small ", "Big ")
    names = np.char.add(size, np.asarray(SORTS[field])[category])
    labels.loc[valid] = names[valid.to_numpy()]
    return labels


class FixedPortfolioWeights:
    def __init__(self, formation_panel):
        assert_unique(formation_panel, ["permno", "asof_month"], "portfolio formation history")
        months = pd.PeriodIndex(formation_panel.asof_month, freq="M")
        june = formation_panel.loc[months.month == 6].copy()
        june["_sort_year"] = pd.PeriodIndex(june.asof_month, freq="M").year
        self.annual = {}
        for year, frame in june.groupby("_sort_year", sort=True):
            frame = frame.set_index("permno")
            self.annual[int(year)] = pd.DataFrame({field: assign_buckets(frame, field) for field in ["bm", "inv", "op"]})

    def month(self, frame):
        if frame.permno.duplicated().any():
            raise ValueError("Duplicate security in one portfolio formation month.")
        periods = pd.PeriodIndex(frame.asof_month, freq="M").unique()
        if len(periods) != 1:
            raise ValueError("Portfolio weights require exactly one formation month.")
        period = periods[0]
        stocks = frame.set_index("permno")
        sort_year = period.year-int(period.month < 6)
        classifications = self.annual.get(sort_year, pd.DataFrame(columns=["bm", "inv", "op"]))
        chosen = classifications.reindex(stocks.index).copy()
        chosen["mom"] = assign_buckets(stocks, "mom")
        cap = stocks.market_equity_lag.to_numpy(dtype=float)
        cap = np.where(np.isfinite(cap) & (cap > 0), cap, 0.)
        weights = {}

        def cap_weights(mask):
            values = np.where(np.asarray(mask, dtype=bool), cap, 0.)
            total = values.sum()
            return values/total if total > 0 else np.full(len(stocks), np.nan)

        weights["S&P 500"] = cap_weights(stocks.sp500.eq(True))
        size_spreads = []
        for field, labels in SORTS.items():
            for size in ["Big", "Small"]:
                for label in labels:
                    weights[f"{field}/{size} {label}"] = cap_weights(chosen[field].eq(f"{size} {label}"))
            positive = np.mean([weights[f"{field}/{size} {labels[0]}"] for size in ["Big", "Small"]], axis=0)
            negative = np.mean([weights[f"{field}/{size} {labels[1]}"] for size in ["Big", "Small"]], axis=0)
            factor = {"bm": "HML", "op": "RMW", "inv": "CMA", "mom": "UMD"}[field]
            weights[factor] = positive-negative
            if field != "mom":
                small = np.mean([weights[f"{field}/Small {label}"] for label in labels], axis=0)
                big = np.mean([weights[f"{field}/Big {label}"] for label in labels], axis=0)
                size_spreads.append(small-big)
        weights["SMB"] = np.mean(size_spreads, axis=0)
        result = pd.DataFrame({name: weights[name] for name in PORTFOLIOS}, index=stocks.index)
        return result.mask(result.abs() < 1e-14, 0.)


def aggregate_month(weights, forecasts, actual, model_names, target_month):
    """Same fixed holdings for all models and outcomes; no future renormalization."""
    prediction = np.asarray(forecasts, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if prediction.shape != (len(weights), len(model_names)) or actual.shape != (len(weights),):
        raise ValueError("Holdings/forecast/outcome dimensions differ.")
    if not np.isfinite(prediction).all():
        raise ValueError("Missing constituent forecasts in a portfolio month.")
    w = weights[list(PORTFOLIOS)].to_numpy().T
    usable = np.isfinite(w).all(axis=1)
    safe = np.where(np.isfinite(w), w, 0.)
    predicted = safe@prediction
    realized = safe@np.where(np.isfinite(actual), actual, 0.)
    missing_held = (safe != 0).astype(float)@(~np.isfinite(actual)).astype(float) > 0
    predicted[~usable], realized[~usable | missing_held] = np.nan, np.nan
    rows = []
    for i, portfolio in enumerate(PORTFOLIOS):
        for j, model in enumerate(model_names):
            rows.append({"portfolio": portfolio, "model": model, "target_month": target_month,
                         "y_true": realized[i], "y_pred": predicted[i, j],
                         "net_exposure": safe[i].sum() if usable[i] else np.nan,
                         "gross_exposure": np.abs(safe[i]).sum() if usable[i] else np.nan,
                         "holdings": int((safe[i] != 0).sum()) if usable[i] else 0})
    return pd.DataFrame(rows)
