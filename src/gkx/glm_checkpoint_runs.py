"""First-year GLM with the frozen statistical experiment and restartable APG."""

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

from .annual_models import ForecastFit
from .artifacts import file_sha256, signature
from .glm_checkpointing import CheckpointStore, fit_huber_resumable, training_moments
from .glm_lineage import SOLVER, implementation_hashes, matching_forecasts, verify_forecast
from .industry_design import DesignMatrix
from .model_runs import load_supervised_inputs
from .splits import annual_split, validate_information_timing
from .spline_design import SplineState, WithIntercept
from .training_inputs import PanelSnapshot, date_slice


def fit_glm_candidates(xt, yt, xv, yv, protocol, store, progress=lambda _: None):
    if (not np.allclose(protocol["spline_knots"], [0., 1/3, 2/3])
            or protocol["huber_delta_quantile"] != .999 or protocol["elastic_net_rho"] != .5):
        raise ValueError("Unexpected formal Huber/spline conventions.")
    yt, yv = np.asarray(yt, dtype=float), np.asarray(yv, dtype=float)
    if (yt.shape != (xt.shape[0],) or yv.shape != (xv.shape[0],) or xt.shape[1] != xv.shape[1]
            or len(yt) < 2 or not len(yv) or not np.isfinite(yt).all() or not np.isfinite(yv).all()):
        raise ValueError("Invalid annual train/validation samples.")
    delta = max(float(np.quantile(np.abs(yt), protocol["huber_delta_quantile"])), np.finfo(float).eps)
    spline = SplineState.fit(xt, knot_count=3)
    matrix = WithIntercept(spline.transform(xt))
    groups = np.r_[0, spline.groups+1]
    engine = training_moments(matrix, yt, delta, store, progress)
    penalties = np.logspace(protocol["penalty_log10_start"], protocol["penalty_log10_end"], protocol["penalty_points"])[::-1]
    scores, best, best_parameters, best_mse, initial = [], None, None, np.inf, None
    for penalty in penalties:
        estimator = fit_huber_resumable(engine, store, lam=float(penalty), rho=protocol["elastic_net_rho"], groups=groups,
            unpenalized=[0], initial=initial, max_iter=protocol["huber_max_iterations"],
            tolerance=protocol["huber_stationarity_tolerance"], progress=progress)
        initial = estimator.coef.copy()
        fitted = ForecastFit(estimator, None, None, spline, explicit_intercept=True)
        mse = float(np.mean((fitted.predict(xv)-yv)**2))
        parameters = {"lambda": float(penalty), "huber_delta": delta}
        record = {"parameters": parameters, "validation_mse": mse, "stationarity": estimator.stationarity,
                  "iterations": estimator.iterations, "full_row_certificate_verified": True}
        scores.append(record)
        if mse < best_mse:
            best, best_parameters, best_mse = fitted, parameters, mse
        progress({"model": "GLM+H", **record})
    if best is None:
        raise RuntimeError("No converged Huber candidate.")
    return best, {"model": "GLM+H", "selected_parameters": best_parameters, "validation_mse": best_mse,
        "candidates": scores, "train_rows": len(yt), "validation_rows": len(yv),
        "test_data_used_for_selection": False, "validation_refitted_into_training": False,
        "solver": SOLVER, "full_row_certificates_verified": True,
        "full_residual_refreshes": engine.full_refreshes, "evaluated_residual_rows": engine.residual_rows}


def run_glm_checkpointed(panel_report, inputs_report, protocol_path, output_root, *, threads=1, progress=print):
    root = Path(__file__).resolve().parents[2]
    panel = PanelSnapshot(panel_report)
    protocol_path = Path(protocol_path)
    if protocol_path.resolve() != (root/"config/estimation_protocol.json").resolve():
        raise ValueError("The GLM retry must use the unchanged original estimation protocol.")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if not protocol.get("recorded_before_formal_results"):
        raise ValueError("Require the original statistical protocol.")
    matches = matching_forecasts(root, panel.cache.key, file_sha256(protocol_path), 1987, "GLM+H")
    if matches:
        verify_forecast(*matches[0])
        return matches[0][0]
    input_metadata = json.loads(Path(inputs_report).read_text(encoding="utf-8"))
    versions = {package: importlib.metadata.version(package) for package in ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow"]}
    identity = {"stage": "formal_annual_prediction", "source_origin": "original_wrds_rebuild", "year": 1987, "model": "GLM+H",
        "panel_identity": panel.cache.key, "training_inputs_identity": input_metadata["identity_sha256"],
        "protocol_sha256": file_sha256(protocol_path), "device": "cpu", "versions": versions, "python": sys.version.split()[0],
        "solver": SOLVER, "code": implementation_hashes(root), "threads": threads}
    key = signature(identity)
    directory = Path(output_root)/"GLMpH/1987"/key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    store = CheckpointStore(root/"_data/glm_checkpoints", identity)
    _, design, index = load_supervised_inputs(inputs_report, panel)
    split = annual_split(1987, end_month=panel.report["last_target_month"])
    train = date_slice(index.target_month, split.train_start, split.train_end)
    validation = date_slice(index.target_month, split.validation_start, split.validation_end)
    if not train.stop or validation.start < train.stop or validation.stop <= validation.start:
        raise ValueError("Invalid annual estimation windows.")
    y = index.y_true.to_numpy(dtype=float)
    start = time.monotonic()
    progress(f"Fitting 1987 GLM+H; train={train.stop-train.start:,}; validation={validation.stop-validation.start:,}; solver={SOLVER}")
    progress(f"GLM_CHECKPOINT_DIRECTORY: {store.directory}")
    with threadpool_limits(limits=threads):
        fitted, selection = fit_glm_candidates(design[train], y[train], design[validation], y[validation], protocol, store,
                                               progress=lambda item: progress(json.dumps(item)))
        test = panel.test_frame(1987)
        validate_information_timing(test)
        prediction = fitted.predict(DesignMatrix.from_panel(test, panel.codebook))
    output = test[["permno", "asof_month", "target_month", "y_true", "market_equity_lag"]].copy()
    output["model"], output["y_pred"] = "GLM+H", prediction
    token = uuid.uuid4().hex
    checkpoint, forecast = directory/f"fit_{token}.pkl", directory/f"predictions_{token}.parquet"
    with checkpoint.open("xb") as stream:
        pickle.dump(fitted, stream, protocol=pickle.HIGHEST_PROTOCOL)
    with forecast.open("xb") as stream:
        output.to_parquet(stream, index=False)
    report = {"complete": True, "created_utc": datetime.now(timezone.utc).isoformat(), "identity": identity, "identity_sha256": key,
        "source_origin": "original_wrds_rebuild", "formal_run": True, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "split": vars(split), "selection": selection, "forecast_rows": len(output),
        "labeled_test_rows": int(output.y_true.notna().sum()), "seconds": time.monotonic()-start,
        "seconds_scope": "this invocation only; earlier interrupted attempts are separate",
        "versions": versions, "python": sys.version.split()[0], "threads": threads,
        "panel_report": str(panel_report), "inputs_report": str(inputs_report),
        "intermediate_checkpoint_directory": str(store.directory), "checkpoint_file": checkpoint.name,
        "forecast_file": forecast.name, "files_sha256": {path.name: file_sha256(path) for path in [checkpoint, forecast]}}
    path = directory/f"complete_{token}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    progress(f"ANNUAL_MODEL_COMPLETED: {path}")
    return path
