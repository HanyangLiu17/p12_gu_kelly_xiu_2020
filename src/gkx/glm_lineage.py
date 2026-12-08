"""Accept the explicitly versioned GLM checkpoint runner alongside frozen fits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .artifacts import file_sha256
from .forecast_lineage import FAST_SOLVER, implementation_hashes as base_hashes
from .numerical_protocols import matching_forecasts as base_matches, verify_forecast

SOLVER = "training_gram_exact_huber_checkpoint_v1"
EXTRA_FILES = ["glm_checkpointing.py", "glm_checkpoint_runs.py", "glm_lineage.py"]


def implementation_hashes(root):
    return {**base_hashes(root, FAST_SOLVER),
            **{name: file_sha256(Path(root)/"src/gkx"/name) for name in EXTRA_FILES}}


def matching_forecasts(root, panel_identity, protocol_sha, year, model):
    matches = base_matches(root, panel_identity, protocol_sha, year, model)
    if model != "GLM+H" or year != 1987:
        return matches
    root = Path(root)
    hashes = implementation_hashes(root)
    protocol_path = root/"config/estimation_protocol.json"
    if file_sha256(protocol_path) != protocol_sha:
        raise ValueError("Checkpoint GLM requires the unchanged original statistical protocol.")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    grid = np.logspace(protocol["penalty_log10_start"], protocol["penalty_log10_end"], protocol["penalty_points"])[::-1]
    for path in (root/"_output/annual_models/GLMpH/1987").glob("*/complete_*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        identity = value.get("identity", {})
        if (not value.get("complete") or not value.get("formal_run")
                or value.get("source_origin") != "original_wrds_rebuild"
                or identity.get("solver") != SOLVER or identity.get("code") != hashes
                or identity.get("panel_identity") != panel_identity or identity.get("protocol_sha256") != protocol_sha
                or identity.get("year") != year or identity.get("model") != model):
            continue
        selection = value.get("selection", {})
        candidates = selection.get("candidates", [])
        if (len(candidates) != len(grid) or not selection.get("full_row_certificates_verified")
                or selection.get("test_data_used_for_selection") is not False
                or selection.get("validation_refitted_into_training") is not False
                or not np.allclose([item["parameters"]["lambda"] for item in candidates], grid, rtol=1e-14, atol=0)
                or any(not item.get("full_row_certificate_verified")
                       or not 0 <= item["stationarity"] <= protocol["huber_stationarity_tolerance"]
                       or not 0 < item["iterations"] <= protocol["huber_max_iterations"] for item in candidates)):
            raise ValueError("Checkpoint GLM lacks the unchanged complete-grid/full-row certificates.")
        matches.append((path, value))
    if len(matches) > 1:
        raise ValueError("Competing completed GLM implementations require review; no performance-based choice.")
    return matches
