"""Numerically versioned annual CPU fits for the unchanged statistical protocol."""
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
from .deadline_boosting import fit_boosting_paths
from .deadline_lineage import SOLVERS, implementation_hashes, matching_forecasts, validate_selection
from .glm_checkpointing import CheckpointStore
from .glm_checkpoint_runs import fit_glm_candidates
from .huber_cached import HuberMoments
from .huber_irls import fit_unpenalized_irls
from .industry_design import DesignMatrix
from .model_runs import load_supervised_inputs
from .nonlinear_models import candidate_grid
from .splits import annual_split, validate_information_timing
from .spline_design import WithIntercept
from .training_inputs import PanelSnapshot, date_slice


def fit_ols_irls(xt, yt, xv, yv, protocol, progress=lambda _: None):
    yt, yv = np.asarray(yt, dtype=float), np.asarray(yv, dtype=float)
    if (yt.shape != (len(xt),) or yv.shape != (len(xv),) or not len(yv)
            or not np.isfinite(yt).all() or not np.isfinite(yv).all()):
        raise ValueError("Invalid OLS training/validation observations.")
    delta = max(float(np.quantile(np.abs(yt), protocol["huber_delta_quantile"])), np.finfo(float).eps)
    scale = ScaleState.fit(xt, min(846, xt.shape[1]))
    engine = HuberMoments(WithIntercept(scale.transform(xt)), yt, delta, progress=progress)
    estimator, history = fit_unpenalized_irls(engine, max_iter=protocol["huber_max_iterations"],
        tolerance=protocol["huber_stationarity_tolerance"], progress=progress)
    fitted = ForecastFit(estimator, scale=scale, explicit_intercept=True)
    mse = float(np.mean((fitted.predict(xv)-yv)**2))
    record = {"parameters": {"lambda": 0., "huber_delta": delta}, "validation_mse": mse,
              "stationarity": estimator.stationarity, "iterations": estimator.iterations,
              "full_row_certificate_verified": True}
    return fitted, {"model": "OLS+H", "selected_parameters": record["parameters"],
        "validation_mse": mse, "candidates": [record], "train_rows": len(yt), "validation_rows": len(yv),
        "test_data_used_for_selection": False, "validation_refitted_into_training": False,
        "full_row_certificates_verified": True, "solver": SOLVERS["OLS+H"], "irls_history": history}


def run_annual_accelerated(panel_report, inputs_report, year, model, protocol_path,
                            output_root, *, threads=8, progress=print):
    root = Path(__file__).resolve().parents[2]
    if model not in SOLVERS:
        raise ValueError("This numerical runner is limited to OLS+H, GLM+H and GBRT+H.")
    panel = PanelSnapshot(panel_report)
    if not 1987 <= year <= int(panel.report["last_target_month"][:4]):
        raise ValueError("Requested year is outside the available panel.")
    protocol_path = Path(protocol_path)
    if protocol_path.resolve() != (root/"config/estimation_protocol.json").resolve():
        raise ValueError("Use the unchanged original estimation protocol.")
    protocol = json.loads(protocol_path.read_text())
    if not protocol.get("recorded_before_formal_results"):
        raise ValueError("The original statistical declaration is required.")
    matches = matching_forecasts(root, panel.cache.key, file_sha256(protocol_path), year, model)
    if matches:
        from .deadline_lineage import verify_forecast
        verify_forecast(*matches[0])
        return matches[0][0]
    metadata = json.loads(Path(inputs_report).read_text())
    versions = {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow"]}
    if model.startswith("NN"):
        versions["torch"] = importlib.metadata.version("torch")
    identity = {"stage": "formal_annual_prediction", "source_origin": "original_wrds_rebuild",
        "year": year, "model": model, "panel_identity": panel.cache.key,
        "training_inputs_identity": metadata["identity_sha256"], "protocol_sha256": file_sha256(protocol_path),
        "device": "cuda" if model.startswith("NN") else "cpu", "versions": versions, "python": sys.version.split()[0],
        "solver": SOLVERS[model], "code": implementation_hashes(root), "threads": threads}
    key = signature(identity)
    directory = Path(output_root)/model.replace("+", "p").replace("-", "_")/str(year)/key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    _, design, index = load_supervised_inputs(inputs_report, panel)
    split = annual_split(year, end_month=panel.report["last_target_month"])
    train = date_slice(index.target_month, split.train_start, split.train_end)
    validation = date_slice(index.target_month, split.validation_start, split.validation_end)
    if train.stop <= train.start or validation.start < train.stop or validation.stop <= validation.start:
        raise ValueError("Invalid annual train/validation windows.")
    y = index.y_true.to_numpy(dtype=float)
    xt, yt, xv, yv = design[train], y[train], design[validation], y[validation]
    start = time.monotonic()
    progress(f"Fitting {year} {model}; train={len(yt):,}; validation={len(yv):,}; solver={SOLVERS[model]}")
    emit = lambda value: progress(json.dumps(value))
    with threadpool_limits(limits=threads):
        if model == "OLS+H":
            fitted, selection = fit_ols_irls(xt, yt, xv, yv, protocol, emit)
        elif model == "GLM+H":
            store = CheckpointStore(root/"_data/history_glm_checkpoints", identity)
            fitted, selection = fit_glm_candidates(xt, yt, xv, yv, protocol, store, emit)
            selection["solver"] = SOLVERS[model]
        elif model == "GBRT+H":
            # The original tree grower uses one CPU per path. Four independent
            # paths share the read-only X array, avoiding four dense copies.
            with threadpool_limits(limits=1):
                estimator, parameters, records = fit_boosting_paths(xt, yt, xv, yv, candidate_grid(model),
                    seed=protocol["seed"]+year, directory=root/"_data/history_boosting_checkpoints"/key[:24],
                    identity=identity, workers=min(4, threads), progress=emit)
            fitted = ForecastFit(estimator)
            selection = {"model": model, "selected_parameters": parameters,
                "validation_mse": min(r["validation_mse"] for r in records), "candidates": records,
                "train_rows": len(yt), "validation_rows": len(yv), "solver": SOLVERS[model],
                "test_data_used_for_selection": False, "validation_refitted_into_training": False}
        else:
            import torch
            from .deadline_neural import fit_cached_neural
            torch.set_num_threads(threads)
            fitted, selection = fit_cached_neural(model, xt, yt, xv, yv, protocol,
                seed=protocol["seed"]+year, device="cuda", directory=root/"_data/history_neural_checkpoints"/key[:24],
                identity=identity, progress=emit)
            selection["solver"] = SOLVERS[model]
        validate_selection(model, selection, protocol)
        # Construct the test frame only after every tuning decision is fixed.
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
    report = {"complete": True, "created_utc": datetime.now(timezone.utc).isoformat(),
        "identity": identity, "identity_sha256": key, "source_origin": "original_wrds_rebuild",
        "formal_run": True, "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "split": vars(split),
        "selection": selection, "forecast_rows": len(output), "labeled_test_rows": int(output.y_true.notna().sum()),
        "seconds": time.monotonic()-start, "seconds_scope": "this invocation; prior attempts retained separately",
        "versions": versions, "python": sys.version.split()[0], "threads": threads,
        "panel_report": str(panel_report), "inputs_report": str(inputs_report),
        "checkpoint_file": checkpoint.name, "forecast_file": forecast.name,
        "files_sha256": {p.name: file_sha256(p) for p in [checkpoint, forecast]}}
    path = directory/f"complete_{token}.json"
    with path.open("x") as stream:
        json.dump(report, stream, indent=2)
    progress(f"ANNUAL_MODEL_COMPLETED: {path}")
    return path
