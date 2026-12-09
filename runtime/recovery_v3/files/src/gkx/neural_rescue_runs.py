"""Additive, explicitly versioned unfused neural forecasts and combined lineage.

Accepted historical forecasts are retained. Failed neural cases use a new
checkpoint namespace and preserve the original training/validation protocol.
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

from .artifacts import file_sha256, signature
from .deadline_lineage import (
    implementation_hashes as original_hashes,
    matching_forecasts as original_matches,
    validate_selection as original_selection_check,
    verify_forecast,
)
from .industry_design import DesignMatrix
from .model_runs import load_supervised_inputs
from .splits import annual_split, validate_information_timing
from .training_inputs import PanelSnapshot, date_slice

ROOT = Path(__file__).resolve().parents[2]
RESCUE_SOLVER = "bounded_cache_unfolded_torch_neural_v1"
NEW_FILES = ["src/gkx/neural_state_rescue.py", "src/gkx/neural_rescue_runs.py"]


def implementation_hashes(root=ROOT):
    root = Path(root)
    return {**original_hashes(root), **{n: file_sha256(root/n) for n in NEW_FILES}}


def validate_selection(model, selection, protocol):
    original_selection_check(model, selection, protocol)
    if (selection.get("unfolded_state_replay_verified") is not True
            or selection.get("batchnorm_folded") is not False):
        raise ValueError("Rescue output requires verified original, unfolded CPU network states.")


def matching_forecasts(root, panel_identity, protocol_sha, year, model):
    root = Path(root)
    matches = original_matches(root, panel_identity, protocol_sha, year, model)
    if not model.startswith("NN"):
        return matches
    paths = list((root/f"_output/annual_models/{model}/{year}").glob("*/complete_*.json"))
    rescue = []
    for path in paths:
        report = json.loads(path.read_text())
        identity = report.get("identity", {})
        if identity.get("solver") != RESCUE_SOLVER:
            continue
        if (report.get("complete") and report.get("formal_run")
                and report.get("source_origin") == "original_wrds_rebuild"
                and identity.get("panel_identity") == panel_identity
                and identity.get("protocol_sha256") == protocol_sha
                and identity.get("year") == year and identity.get("model") == model
                and identity.get("code") == implementation_hashes(root)):
            protocol_path = root/"config/estimation_protocol.json"
            if file_sha256(protocol_path) != protocol_sha:
                raise ValueError("Neural recovery must use the unchanged original statistical protocol.")
            if report.get("identity_sha256") != signature(identity):
                raise ValueError("Neural rescue forecast identity changed.")
            validate_selection(model, report["selection"], json.loads(protocol_path.read_text()))
            rescue.append((path, report))
    matches += rescue
    if len(matches) > 1:
        raise ValueError(f"Competing accepted forecasts for {year} {model}; no performance-based selection allowed.")
    return matches


def completed_case(plan, case, verify=False, *, root=ROOT):
    matches = matching_forecasts(root, plan["panel_identity"], plan["protocol_sha256"], **case)
    if not matches:
        return None
    if verify:
        verify_forecast(*matches[0])
    return matches[0][0]


def status(plan, *, root=ROOT):
    done = [(c["year"], c["model"]) for c in plan["cases"] if completed_case(plan, c, root=root)]
    models = list(dict.fromkeys(c["model"] for c in plan["cases"]))
    return {"complete": len(done) == len(plan["cases"]), "completed": len(done),
            "expected": len(plan["cases"]), "paper_completed": sum(y <= 2016 for y, _ in done),
            "paper_expected": sum(c["year"] <= 2016 for c in plan["cases"]),
            "by_model": {m: {"completed_years": sorted(y for y, name in done if name == m)} for m in models}}


def run_annual_rescue(panel_report, inputs_report, year, model, protocol_path,
                      output_root, *, threads=4, progress=print):
    if model not in {f"NN{i}" for i in range(1, 6)}:
        raise ValueError("This additive recovery runner accepts neural models only.")
    if threads != 4:
        raise ValueError("Neural recovery retains the verified four-thread environment.")
    panel = PanelSnapshot(panel_report)
    if not 1987 <= year <= int(panel.report["last_target_month"][:4]):
        raise ValueError("Recovery year is outside the supplied empirical panel.")
    protocol_path = Path(protocol_path)
    if protocol_path.resolve() != (ROOT/"config/estimation_protocol.json").resolve():
        raise ValueError("Use the unchanged original protocol file.")
    protocol = json.loads(protocol_path.read_text())
    if not protocol.get("recorded_before_formal_results"):
        raise ValueError("Original statistical declaration is required.")
    matches = matching_forecasts(ROOT, panel.cache.key, file_sha256(protocol_path), year, model)
    if matches:
        verify_forecast(*matches[0])
        return matches[0][0]
    metadata = json.loads(Path(inputs_report).read_text())
    versions = {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "torch"]}
    identity = {"stage": "formal_annual_prediction", "source_origin": "original_wrds_rebuild",
                "year": year, "model": model, "panel_identity": panel.cache.key,
                "training_inputs_identity": metadata["identity_sha256"],
                "protocol_sha256": file_sha256(protocol_path), "device": "cuda", "versions": versions,
                "python": sys.version.split()[0], "solver": RESCUE_SOLVER,
                "code": implementation_hashes(ROOT), "threads": threads}
    key = signature(identity)
    directory = Path(output_root)/model/str(year)/key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    _, design, index = load_supervised_inputs(inputs_report, panel)
    split = annual_split(year, end_month=panel.report["last_target_month"])
    train = date_slice(index.target_month, split.train_start, split.train_end)
    validation = date_slice(index.target_month, split.validation_start, split.validation_end)
    if train.stop <= train.start or validation.start < train.stop or validation.stop <= validation.start:
        raise ValueError("Invalid chronological training/validation windows.")
    y = index.y_true.to_numpy(dtype=float)
    started = time.monotonic()
    import torch
    from .neural_state_rescue import fit_state_neural
    torch.set_num_threads(threads)
    emit = lambda value: progress(json.dumps(value))
    progress(f"Fitting rescue {year} {model}; train={train.stop-train.start:,}; validation={validation.stop-validation.start:,}")
    with threadpool_limits(limits=threads):
        fitted, selection = fit_state_neural(model, design[train], y[train], design[validation], y[validation],
            protocol, seed=protocol["seed"]+year, device="cuda",
            directory=ROOT/"_data/neural_state_checkpoints"/key[:24], identity=identity, progress=emit)
        selection["solver"] = RESCUE_SOLVER
        validate_selection(model, selection, protocol)
        test = panel.test_frame(year)
        validate_information_timing(test)
        prediction = fitted.predict(DesignMatrix.from_panel(test, panel.codebook))
    if not np.isfinite(prediction).all():
        raise ValueError("Recovered neural forecasts must be finite.")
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
              "selection": selection, "forecast_rows": len(output),
              "labeled_test_rows": int(output.y_true.notna().sum()), "seconds": time.monotonic()-started,
              "seconds_scope": "this invocation; original failed attempts retained separately",
              "versions": versions, "python": sys.version.split()[0], "threads": threads,
              "panel_report": str(panel_report), "inputs_report": str(inputs_report),
              "checkpoint_file": checkpoint.name, "forecast_file": forecast.name,
              "files_sha256": {p.name: file_sha256(p) for p in [checkpoint, forecast]}}
    path = directory/f"complete_{token}.json"
    with path.open("x") as stream:
        json.dump(report, stream, indent=2)
    progress(f"ANNUAL_MODEL_COMPLETED: {path}")
    return path
