"""Normalize reviewed teammate forecast files and enforce a shared real panel."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel_primitives import assert_unique

C_MODELS = ("RF", "GBRT+H", "NN1", "NN2", "NN3", "NN4", "NN5")


def from_jiarui_predictions(predictions, forecast_universe, manifest, panel_sha256,
                            models=C_MODELS):
    """Adapt v3 date/permno/model/prediction CSVs, where date is the RETURN month.

    The producer must record the same prepared-panel content signature. A
    synthetic result cannot enter the historical report. Missing future labels
    are retained here: they must not change the information-month universe.
    """
    if manifest.get("data_kind") != "wrds_rebuild":
        raise ValueError("Historical evaluation requires WRDS-rebuilt data, not synthetic forecasts.")
    if not panel_sha256 or manifest.get("panel_sha256") != panel_sha256:
        raise ValueError("Prediction panel signature differs from the shared evaluation panel.")
    required = {"permno", "date", "model", "prediction"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"Missing teammate forecast columns: {sorted(required.difference(predictions.columns))}")
    if not set(models).issubset(C_MODELS) or len(models) != len(set(models)):
        raise ValueError("Select unique C model names from the reviewed producer's model set.")
    p = predictions.rename(columns={"date": "target_month", "prediction": "y_pred"}).copy()
    # Reviewed producer models.py uses loss='huber' for the GBRT label.
    p["model"] = p.model.replace({"GBRT": "GBRT+H"})
    p = p.loc[p.model.isin(models), ["permno", "target_month", "model", "y_pred"]]
    p["target_month"] = pd.PeriodIndex(pd.to_datetime(p.target_month), freq="M").astype(str)
    p["y_pred"] = pd.to_numeric(p.y_pred, errors="raise")
    assert_unique(p, ["permno", "target_month", "model"], "teammate prediction")
    if not np.isfinite(p.y_pred).all() or set(p.model) != set(models):
        raise ValueError("Missing requested models or nonfinite teammate forecasts.")
    baseline = forecast_universe.copy()
    baseline["target_month"] = pd.PeriodIndex(baseline.target_month, freq="M").astype(str)
    assert_unique(baseline, ["permno", "target_month"], "shared forecast universe")
    if not {"asof_month", "y_true"}.issubset(baseline.columns):
        raise ValueError("The shared universe must include information dates and realized labels.")
    asof = pd.PeriodIndex(baseline.asof_month, freq="M")
    target = pd.PeriodIndex(baseline.target_month, freq="M")
    if not np.all(asof+1 == target):
        raise ValueError("Shared universe has invalid information/return-month alignment.")
    expected = pd.MultiIndex.from_frame(baseline[["permno", "target_month"]])
    for model, group in p.groupby("model", observed=True):
        observed = pd.MultiIndex.from_frame(group[["permno", "target_month"]])
        if len(observed) != len(expected) or len(expected.difference(observed)) or len(observed.difference(expected)):
            raise ValueError(f"{model} covers a different stock/return-month universe.")
    result = p.merge(baseline, on=["permno", "target_month"], how="left", validate="many_to_one")
    result.attrs["panel_sha256"] = panel_sha256
    result.attrs["producer"] = "jiarui/gkx-replication-v3"
    return result.sort_values(["model", "target_month", "permno"]).reset_index(drop=True)
