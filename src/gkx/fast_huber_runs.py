"""Versioned CPU Huber runner; preserves the original training experiment.

Legacy numerical kernels remain untouched while their neural jobs are alive.
This entry point records its additional code hashes and independently verifies
the original full-row Huber stationarity tolerance for every candidate.
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import sys
import time
import uuid

import numpy as np
from threadpoolctl import threadpool_limits

from .annual_models import ForecastFit, ScaleState
from .artifacts import file_sha256, signature
from .forecast_lineage import FAST_MODELS, FAST_SOLVER, implementation_hashes, verify_forecast
from .huber_cached import HuberMoments, fit_huber_cached
from .industry_design import DesignMatrix
from .model_runs import load_supervised_inputs
from .splits import annual_split, validate_information_timing
from .spline_design import SplineState, WithIntercept
from .training_inputs import PanelSnapshot, date_slice


def fit_huber_candidates(name, xt, yt, xv, yv, protocol, progress=lambda _: None):
    if name not in FAST_MODELS:
        raise ValueError("The cached Huber runner is restricted to the three CPU Huber models.")
    if (not np.allclose(protocol["spline_knots"], [0., 1/3, 2/3])
            or protocol["huber_delta_quantile"] != .999 or protocol["elastic_net_rho"] != .5):
        raise ValueError("Unexpected formal Huber/spline conventions.")
    yt, yv = np.asarray(yt, dtype=float), np.asarray(yv, dtype=float)
    if (yt.shape != (xt.shape[0],) or yv.shape != (xv.shape[0],) or xt.shape[1] != xv.shape[1]
            or len(yt) < 2 or not len(yv) or not np.isfinite(yt).all() or not np.isfinite(yv).all()):
        raise ValueError("Invalid annual train/validation samples.")
    delta = max(float(np.quantile(np.abs(yt), protocol["huber_delta_quantile"])), np.finfo(float).eps)
    scale, spline, groups = None, None, None
    if name == "GLM+H":
        spline = SplineState.fit(xt, knot_count=3)
        matrix = WithIntercept(spline.transform(xt))
        groups = np.r_[0, spline.groups+1]
    else:
        scale = ScaleState.fit(xt, min(846, xt.shape[1]))
        matrix = WithIntercept(scale.transform(xt))
    engine = HuberMoments(matrix, yt, delta, progress=progress)
    penalties = (np.logspace(protocol["penalty_log10_start"], protocol["penalty_log10_end"],
                            protocol["penalty_points"])[::-1] if name != "OLS+H" else [0.])
    scores, best, best_parameters, best_mse, initial = [], None, None, np.inf, None
    for penalty in penalties:
        estimator = fit_huber_cached(engine, lam=float(penalty), rho=protocol["elastic_net_rho"], groups=groups,
            unpenalized=[0], initial=initial, max_iter=protocol["huber_max_iterations"],
            tolerance=protocol["huber_stationarity_tolerance"], progress=progress)
        initial = estimator.coef.copy()
        fitted = ForecastFit(estimator, None, scale, spline, explicit_intercept=True)
        mse = float(np.mean((fitted.predict(xv)-yv)**2))
        parameters = {"lambda": float(penalty), "huber_delta": delta}
        record = {"parameters": parameters, "validation_mse": mse, "stationarity": estimator.stationarity,
                  "iterations": estimator.iterations, "full_row_certificate_verified": True}
        scores.append(record)
        if mse < best_mse:
            best, best_parameters, best_mse = fitted, parameters, mse
        progress({"model": name, **record})
    if best is None:
        raise RuntimeError("No converged Huber candidate.")
    return best, {"model": name, "selected_parameters": best_parameters, "validation_mse": best_mse,
        "candidates": scores, "train_rows": len(yt), "validation_rows": len(yv),
        "test_data_used_for_selection": False, "validation_refitted_into_training": False,
        "solver": FAST_SOLVER, "full_row_certificates_verified": True,
        "full_residual_refreshes": engine.full_refreshes, "evaluated_residual_rows": engine.residual_rows}


def run_huber_annual_fast(panel_report, inputs_report, year, model, protocol_path, output_root,
                          *, threads=1, progress=print):
    if model not in FAST_MODELS:
        raise ValueError("Unknown accelerated Huber model.")
    panel = PanelSnapshot(panel_report)
    if not 1987 <= year <= int(panel.report["last_target_month"][:4]):
        raise ValueError("Requested test year is outside this panel.")
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    if not protocol.get("recorded_before_formal_results"):
        raise ValueError("Require the unchanged preregistered estimation protocol.")
    root = Path(__file__).resolve().parents[2]
    input_metadata = json.loads(Path(inputs_report).read_text(encoding="utf-8"))
    versions = {package: importlib.metadata.version(package) for package in ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow"]}
    identity = {"stage": "formal_annual_prediction", "source_origin": "original_wrds_rebuild", "year": year, "model": model,
        "panel_identity": panel.cache.key, "training_inputs_identity": input_metadata["identity_sha256"],
        "protocol_sha256": file_sha256(protocol_path), "device": "cpu", "versions": versions, "python": sys.version.split()[0],
        "solver": FAST_SOLVER, "code": implementation_hashes(root, FAST_SOLVER)}
    key = signature(identity)
    directory = Path(output_root)/model.replace("+", "p").replace("-", "_")/str(year)/key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    completed = []
    for path in directory.glob("complete_*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("complete") and value.get("identity_sha256") == key:
            verify_forecast(path, value)
            completed.append(path)
    if len(completed) > 1:
        raise ValueError("Multiple identical completed accelerated fits require review.")
    if completed:
        progress(f"Verified completed {year} {model}: {completed[0]}")
        return completed[0]
    _, design, index = load_supervised_inputs(inputs_report, panel)
    split = annual_split(year, end_month=panel.report["last_target_month"])
    train = date_slice(index.target_month, split.train_start, split.train_end)
    validation = date_slice(index.target_month, split.validation_start, split.validation_end)
    if not train.stop or validation.start < train.stop or validation.stop <= validation.start:
        raise ValueError("Invalid annual estimation windows.")
    y = index.y_true.to_numpy(dtype=float)
    start = time.monotonic()
    progress(f"Fitting {year} {model}; train={train.stop-train.start:,}; validation={validation.stop-validation.start:,}; solver={FAST_SOLVER}")
    with threadpool_limits(limits=threads):
        fitted, selection = fit_huber_candidates(model, design[train], y[train], design[validation], y[validation], protocol,
                                                progress=lambda item: progress(json.dumps(item)))
        test = panel.test_frame(year)
        validate_information_timing(test)
        prediction = fitted.predict(DesignMatrix.from_panel(test, panel.codebook))
    output = test[["permno", "asof_month", "target_month", "y_true", "market_equity_lag"]].copy()
    output["model"], output["y_pred"] = model, prediction
    token = uuid.uuid4().hex
    checkpoint, forecast = directory/f"fit_{token}.pkl", directory/f"predictions_{token}.parquet"
    with checkpoint.open("xb") as stream:
        pickle.dump(fitted, stream, protocol=pickle.HIGHEST_PROTOCOL)
    with forecast.open("xb") as stream:
        output.to_parquet(stream, index=False)
    report = {"complete": True, "created_utc": datetime.now(timezone.utc).isoformat(), "identity": identity, "identity_sha256": key,
        "source_origin": "original_wrds_rebuild", "formal_run": True, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"), "split": vars(split), "selection": selection,
        "forecast_rows": len(output), "labeled_test_rows": int(output.y_true.notna().sum()), "seconds": time.monotonic()-start,
        "versions": versions, "python": sys.version.split()[0], "threads": threads,
        "panel_report": str(panel_report), "inputs_report": str(inputs_report), "checkpoint_file": checkpoint.name,
        "forecast_file": forecast.name, "files_sha256": {path.name: file_sha256(path) for path in [checkpoint, forecast]}}
    path = directory/f"complete_{token}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    progress(f"ANNUAL_MODEL_COMPLETED: {path}")
    return path
