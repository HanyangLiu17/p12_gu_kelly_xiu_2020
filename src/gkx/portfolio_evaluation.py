"""Bottom-up Table 5 forecasts from explicitly dated, externally built portfolio weights."""

import numpy as np
import pandas as pd

from .evaluation import align_predictions, oos_r2


def aggregate_portfolio_predictions(predictions, weights):
    """Aggregate stock forecasts without silently changing missing-stock weights.

    Required weights: portfolio, permno, target_month, weight, weights_asof_month.
    Signed weights support both long-only and long-short portfolios. The caller
    constructs and validates the economic portfolio definitions; this function
    cannot replace missing historical constituents with current constituents.
    """
    p = align_predictions(predictions)
    required = {"portfolio", "permno", "target_month", "weight", "weights_asof_month"}
    if not required.issubset(weights):
        raise ValueError(f"Missing weight columns: {sorted(required.difference(weights.columns))}")
    w = weights.copy()
    if w[list(required)].isna().any().any() or not np.isfinite(w["weight"]).all():
        raise ValueError("Portfolio weights, information dates, and keys must be finite/nonmissing.")
    target = pd.PeriodIndex(w["target_month"], freq="M")
    asof = pd.PeriodIndex(w["weights_asof_month"], freq="M")
    if not np.all(asof < target):
        raise ValueError("Portfolio weights must be known before the target return month.")
    w["target_month"] = target.astype(str)
    keys = ["portfolio", "permno", "target_month"]
    if w.duplicated(keys).any():
        raise ValueError("Duplicate portfolio/stock/month weights.")
    joined = w.merge(p, on=["permno", "target_month"], how="left", indicator=True)
    if joined["_merge"].ne("both").any():
        raise ValueError("Missing stock predictions for portfolio holdings; no automatic renormalization.")
    joined["weighted_actual"] = joined["weight"] * joined["y_true"]
    joined["weighted_prediction"] = joined["weight"] * joined["y_pred"]
    joined["absolute_weight"] = joined["weight"].abs()
    return joined.groupby(["portfolio", "target_month", "model"], as_index=False).agg(
        y_true=("weighted_actual", "sum"),
        y_pred=("weighted_prediction", "sum"),
        net_exposure=("weight", "sum"),
        gross_exposure=("absolute_weight", "sum"),
        n_holdings=("permno", "size"),
    )


def table5(portfolio_predictions):
    """Evaluate dated portfolio forecasts relative to a zero-return benchmark."""
    rows = []
    for (portfolio, model), group in portfolio_predictions.groupby(["portfolio", "model"]):
        if group["target_month"].duplicated().any():
            raise ValueError("Duplicate portfolio/model/month forecasts.")
        rows.append({"portfolio": portfolio, "model": model, "n_months": len(group),
                     "r2": oos_r2(group["y_true"], group["y_pred"])})
    return pd.DataFrame(rows)
