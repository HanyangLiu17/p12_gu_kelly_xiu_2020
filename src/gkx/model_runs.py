"""Immutable formal annual-run outputs, with exact shared-data identities."""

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
import pandas as pd
from threadpoolctl import threadpool_limits

from .annual_models import fit_annual_model
from .artifacts import file_sha256, signature
from .industry_design import DesignMatrix
from .splits import annual_split, validate_information_timing
from .training_inputs import PanelSnapshot, date_slice


def load_supervised_inputs(path, panel):
    path = Path(path)
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not metadata.get("complete") or metadata["identity"]["panel_identity"] != panel.cache.key:
        raise ValueError("Supervised design does not match this exact panel.")
    if set(metadata["files_sha256"]) != {metadata["matrix_file"], metadata["index_file"]}:
        raise ValueError("Incomplete or inconsistent shared-input file manifest.")
    for name, expected in metadata["files_sha256"].items():
        if Path(name).name != name or file_sha256(path.parent/name) != expected:
            raise ValueError(f"Shared training file changed: {path.parent/name}")
    design = np.load(path.parent/metadata["matrix_file"], mmap_mode="r")
    index = pd.read_parquet(path.parent/metadata["index_file"])
    if (design.shape != (len(index), 920) or design.dtype != np.dtype("float32")
            or len(index) != panel.report["labeled_stock_months"]):
        raise ValueError("Unexpected common training design shape/type/row count.")
    if (index.duplicated(["permno", "target_month"]).any()
            or not np.isfinite(index.y_true.to_numpy(dtype=float)).all()):
        raise ValueError("Duplicate or nonfinite supervised observations.")
    return metadata, design, index


def run_annual(panel_report, inputs_report, year, model, protocol_path, output_root, *, threads=1, device="cpu", progress=print):
    panel = PanelSnapshot(panel_report)
    if not 1987 <= year <= int(panel.report["last_target_month"][:4]):
        raise ValueError("Requested test year is outside this panel's out-of-sample period.")
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    if not protocol.get("recorded_before_formal_results"):
        raise ValueError("Require the declared estimation protocol.")
    input_metadata = json.loads(Path(inputs_report).read_text(encoding="utf-8"))
    versions = {package: importlib.metadata.version(package) for package in ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow"]}
    if model.startswith("NN"):
        versions["torch"] = importlib.metadata.version("torch")
    identity = {"stage": "formal_annual_prediction", "source_origin": "original_wrds_rebuild", "year": year, "model": model,
                "panel_identity": panel.cache.key, "training_inputs_identity": input_metadata["identity_sha256"],
                "protocol_sha256": file_sha256(protocol_path), "device": device,
                "versions": versions, "python": sys.version.split()[0],
                "code": {name: file_sha256(Path(__file__).with_name(name)) for name in
                         ["model_runs.py", "annual_models.py", "nonlinear_models.py", "linear_models.py", "spline_design.py",
                          "industry_design.py", "training_inputs.py", "splits.py"]}}
    key = signature(identity)
    directory = Path(output_root)/model.replace("+", "p").replace("-", "_")/str(year)/key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    completed = []
    for path in directory.glob("complete_*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("complete") and value.get("identity_sha256") == key:
            for filename, sha in value["files_sha256"].items():
                if Path(filename).name != filename or file_sha256(directory/filename) != sha:
                    raise ValueError(f"Completed annual output changed: {directory/filename}")
            completed.append(path)
    if len(completed) > 1:
        raise ValueError("Multiple completed identical annual fits require review.")
    if completed:
        progress(f"Verified completed {year} {model}: {completed[0]}")
        return completed[0]
    metadata, design, index = load_supervised_inputs(inputs_report, panel)
    split = annual_split(year, end_month=panel.report["last_target_month"])
    train = date_slice(index.target_month, split.train_start, split.train_end)
    validation = date_slice(index.target_month, split.validation_start, split.validation_end)
    if not train.stop or validation.start < train.stop or validation.stop <= validation.start:
        raise ValueError("Invalid or empty annual estimation windows.")
    y = index.y_true.to_numpy(dtype=float)
    start = time.monotonic()
    progress(f"Fitting {year} {model}; train={train.stop-train.start:,}; validation={validation.stop-validation.start:,}")
    with threadpool_limits(limits=threads):
        fitted, selection = fit_annual_model(model, design[train], y[train], design[validation], y[validation], protocol,
                                             seed=protocol["seed"]+year, threads=threads, device=device,
                                             progress=lambda item: progress(json.dumps(item)))
        # Only after estimation/selection is frozen do we construct test forecasts.
        test = panel.test_frame(year)
        validate_information_timing(test)
        predictions = fitted.predict(DesignMatrix.from_panel(test, panel.codebook))
    output = test[["permno", "asof_month", "target_month", "y_true", "market_equity_lag"]].copy()
    output["model"], output["y_pred"] = model, predictions
    token = uuid.uuid4().hex
    checkpoint, forecast = directory/f"fit_{token}.pkl", directory/f"predictions_{token}.parquet"
    with checkpoint.open("xb") as stream:
        pickle.dump(fitted, stream, protocol=pickle.HIGHEST_PROTOCOL)
    with forecast.open("xb") as stream:
        output.to_parquet(stream, index=False)
    report = {"complete": True, "created_utc": datetime.now(timezone.utc).isoformat(), "identity": identity,
              "identity_sha256": key, "source_origin": "original_wrds_rebuild", "formal_run": True,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
              "split": vars(split), "selection": selection, "forecast_rows": len(output),
              "labeled_test_rows": int(output.y_true.notna().sum()), "seconds": time.monotonic()-start,
              "versions": versions, "python": sys.version.split()[0], "threads": threads,
              "panel_report": str(panel_report), "inputs_report": str(inputs_report),
              "checkpoint_file": checkpoint.name, "forecast_file": forecast.name,
              "files_sha256": {path.name: file_sha256(path) for path in [checkpoint, forecast]}}
    path = directory/f"complete_{token}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    progress(f"ANNUAL_MODEL_COMPLETED: {path}")
    return path
