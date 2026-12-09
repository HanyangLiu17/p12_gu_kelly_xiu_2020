"""Additive, explicit numerical implementations; old receipts stay untouched.

The statistical protocol, samples and validation rule remain unchanged. A new
optimizer or parallel fit is never mislabeled as the historical APG runner.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .artifacts import file_sha256, signature
from .forecast_lineage import FAST_SOLVER, implementation_hashes as legacy_hashes
from .glm_lineage import matching_forecasts as legacy_matches, verify_forecast

SOLVERS = {"OLS+H": "full_history_exact_huber_irls_v1",
           "GLM+H": "full_history_exact_huber_checkpoint_v1",
           "GBRT+H": "parallel_checkpointed_exact_gbrt_v1"}
SOLVERS.update({f"NN{k}": "cached_independent_stream_neural_v1" for k in range(1, 6)})
EXTRA_FILES = ["deadline_lineage.py", "deadline_runs.py", "deadline_boosting.py", "deadline_neural.py",
               "huber_irls.py", "glm_checkpointing.py", "glm_checkpoint_runs.py"]


def implementation_hashes(root):
    root = Path(root)
    return {**legacy_hashes(root, FAST_SOLVER),
            **{name: file_sha256(root/"src/gkx"/name) for name in EXTRA_FILES}}


def validate_selection(model, selection, protocol):
    if (selection.get("test_data_used_for_selection") is not False
            or selection.get("validation_refitted_into_training") is not False):
        raise ValueError("The unchanged training/validation separation is required.")
    records = selection.get("candidates", [])
    if model in {"OLS+H", "GLM+H"}:
        penalties = ([0.] if model == "OLS+H" else np.logspace(
            protocol["penalty_log10_start"], protocol["penalty_log10_end"],
            protocol["penalty_points"])[::-1].tolist())
        if (len(records) != len(penalties)
                or not np.allclose([r["parameters"]["lambda"] for r in records], penalties,
                                   rtol=1e-14, atol=0)
                or not selection.get("full_row_certificates_verified")
                or any(not r.get("full_row_certificate_verified")
                       or not 0 <= r["stationarity"] <= protocol["huber_stationarity_tolerance"]
                       or not 0 <= r["iterations"] <= protocol["huber_max_iterations"]
                       for r in records)):
            raise ValueError("Huber output lacks its complete grid/full-row certificate.")
    elif model == "GBRT+H":
        from .nonlinear_models import candidate_grid
        expected = sorted(candidate_grid(model), key=lambda x: (x["depth"], x["learning_rate"], x["trees"]))
        if [r["parameters"] for r in records] != expected:
            raise ValueError("Parallel boosting did not evaluate the entire original grid.")
    elif model.startswith("NN"):
        from .nonlinear_models import candidate_grid
        if ([r["parameters"] for r in records] != candidate_grid(model)
                or selection.get("neural_ensemble_members") != 10
                or selection.get("independent_seeds_and_early_stopping") is not True
                or any(r.get("ensemble_members") != 10 for r in records)):
            raise ValueError("Accelerated neural output must retain every candidate and all ten independent members.")
    if (not records or any(not np.isfinite(r["validation_mse"]) for r in records)
            or selection["selected_parameters"] != min(records, key=lambda r: r["validation_mse"])["parameters"]
            or selection["validation_mse"] != min(r["validation_mse"] for r in records)):
        raise ValueError("Selection must use the first validation-MSE minimum, never test returns.")


def matching_forecasts(root, panel_identity, protocol_sha, year, model):
    matches = legacy_matches(root, panel_identity, protocol_sha, year, model)
    if model not in SOLVERS:
        return matches
    root = Path(root)
    protocol_path = root/"config/estimation_protocol.json"
    if file_sha256(protocol_path) != protocol_sha:
        raise ValueError("Accelerated history requires the unchanged statistical protocol.")
    protocol, hashes = json.loads(protocol_path.read_text()), implementation_hashes(root)
    slug = model.replace("+", "p").replace("-", "_")
    for path in (root/f"_output/annual_models/{slug}/{year}").glob("*/complete_*.json"):
        report = json.loads(path.read_text())
        identity = report.get("identity", {})
        if (report.get("complete") and report.get("formal_run")
                and report.get("source_origin") == "original_wrds_rebuild"
                and identity.get("panel_identity") == panel_identity
                and identity.get("protocol_sha256") == protocol_sha
                and identity.get("year") == year and identity.get("model") == model
                and identity.get("solver") == SOLVERS[model] and identity.get("code") == hashes):
            if report.get("identity_sha256") != signature(identity):
                raise ValueError("Accelerated forecast identity changed.")
            validate_selection(model, report["selection"], protocol)
            matches.append((path, report))
    if len(matches) > 1:
        raise ValueError(f"Competing completed fits for {year} {model}; no result selected by performance.")
    return matches
