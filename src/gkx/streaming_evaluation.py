"""Accumulate Tables 1, 3 and 5 without concatenating all stock-model rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import MODEL_ORDER, table1, table3_from_monthly_losses
from .fixed_portfolios import PORTFOLIOS, aggregate_month
from .panel_primitives import assert_unique


class StreamingEvaluation:
    def __init__(self, portfolio_constructor, models=MODEL_ORDER, size_count=1000):
        self.models, self.portfolios, self.size_count = tuple(models), portfolio_constructor, size_count
        self.stock, self.loss, self.portfolio = [], [], []
        self.months = set()

    def add_month(self, formation, forecasts):
        assert_unique(formation, ["permno", "target_month"], "monthly forecast universe")
        months = formation.target_month.unique()
        if len(months) != 1 or months[0] in self.months:
            raise ValueError("Add one new return month at a time.")
        month = months[0]
        predictions = np.asarray(forecasts, dtype=float)
        y = formation.y_true.to_numpy(dtype=float)
        if predictions.shape != (len(formation), len(self.models)) or not np.isfinite(predictions).all():
            raise ValueError("Incomplete or nonfinite model-month forecasts.")
        valid = np.isfinite(y)
        if not valid.any():
            raise ValueError("Evaluation month has no observed stock outcomes.")
        pieces = []
        for j, model in enumerate(self.models):
            piece = formation.loc[valid, ["permno", "target_month", "y_true"]].copy()
            piece["model"], piece["y_pred"] = model, predictions[valid, j]
            pieces.append(piece)
        evaluated = table1(pd.concat(pieces, ignore_index=True), formation, self.size_count)
        evaluated["target_month"] = month
        self.stock.append(evaluated)
        mse = ((y[valid, None]-predictions[valid])**2).mean(axis=0)
        self.loss.append({"target_month": month, **dict(zip(self.models, mse))})
        weights = self.portfolios.month(formation)
        self.portfolio.append(aggregate_month(weights, predictions, y, self.models, month))
        self.months.add(month)

    def tables(self, first_month, last_month, nw_lags=6):
        required = pd.period_range(first_month, last_month, freq="M").astype(str)
        available = sorted(month for month in self.months if first_month <= month <= last_month)
        if list(required) != available:
            raise ValueError("Required evaluation period is incomplete; no full-period table generated.")
        stock = pd.concat(self.stock, ignore_index=True)
        stock = stock.loc[stock.target_month.between(first_month, last_month)]
        one = stock.groupby(["model", "sample"], observed=True)[["n", "sse", "benchmark_sse"]].sum().reset_index()
        one["r2"] = 1-one.sse/one.benchmark_sse.replace(0, np.nan)
        one["r2_percent"] = one.r2*100
        if one.n.eq(0).any() or not np.isfinite(one.r2).all():
            raise ValueError("Stock-level size sample has no defined full-period evaluation.")
        losses = pd.DataFrame(self.loss).set_index("target_month").sort_index().loc[first_month:last_month, list(self.models)]
        three = table3_from_monthly_losses(losses, nw_lags, list(self.models), bonferroni_comparisons=12)
        portfolios = pd.concat(self.portfolio, ignore_index=True)
        portfolios = portfolios.loc[portfolios.target_month.between(first_month, last_month)]
        rows = []
        for (portfolio, model), frame in portfolios.groupby(["portfolio", "model"], observed=True):
            valid = np.isfinite(frame.y_true) & np.isfinite(frame.y_pred)
            y, prediction = frame.loc[valid, "y_true"].to_numpy(), frame.loc[valid, "y_pred"].to_numpy()
            sse, benchmark = float((y-prediction)@(y-prediction)), float(y@y)
            r2 = 1-sse/benchmark if benchmark > 0 else np.nan
            rows.append({"portfolio": portfolio, "model": model, "n_months": int(valid.sum()),
                         "sse": sse, "benchmark_sse": benchmark, "r2": r2, "r2_percent": r2*100})
        five = pd.DataFrame(rows)
        if len(five) != len(PORTFOLIOS)*len(self.models):
            raise ValueError("Missing portfolio/model rows in Table 5.")
        if five.n_months.eq(0).any() or not np.isfinite(five.r2).all():
            raise ValueError("A Table 5 portfolio has no defined full-period prediction performance.")
        return {"table1": one, "table3": three, "table5": five, "monthly_stock_loss": losses.reset_index(),
                "monthly_portfolio_predictions": portfolios}
