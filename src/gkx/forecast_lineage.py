"""Explicit estimator implementations accepted by formal forecast evaluation."""

from __future__ import annotations

from pathlib import Path

from .artifacts import file_sha256
from .model_status import MODEL_FILES

FAST_SOLVER = "training_gram_exact_huber_v1"
FAST_MODELS = {"OLS+H", "ENet+H", "GLM+H"}
FAST_FILES = ["huber_cached.py", "fast_huber_runs.py", "forecast_lineage.py"]


def implementation_hashes(root, solver=None):
    if solver not in {None, FAST_SOLVER}:
        raise ValueError("Unknown formal estimator implementation.")
    names = [*MODEL_FILES, *(FAST_FILES if solver == FAST_SOLVER else [])]
    return {name: file_sha256(Path(root)/"src/gkx"/name) for name in names}


def matching_forecasts(root, panel_identity, protocol_sha, year, model):
    """No performance-based choice between implementations or duplicated fits."""
    slug = model.replace("+", "p").replace("-", "_")
    hashes = {None: implementation_hashes(root)}
    if model in FAST_MODELS:
        hashes[FAST_SOLVER] = implementation_hashes(root, FAST_SOLVER)
    result = []
    import json
    for path in (Path(root)/f"_output/annual_models/{slug}/{year}").glob("*/complete_*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        identity = value.get("identity", {})
        solver = identity.get("solver")
        if (value.get("complete") and value.get("formal_run") and value.get("source_origin") == "original_wrds_rebuild"
                and identity.get("model") == model and identity.get("year") == year
                and identity.get("panel_identity") == panel_identity and identity.get("protocol_sha256") == protocol_sha
                and solver in hashes and identity.get("code") == hashes[solver]):
            if identity.get("solver") == FAST_SOLVER and not value.get("selection", {}).get("full_row_certificates_verified"):
                raise ValueError("Accelerated Huber forecast is missing its original full-row convergence certificates.")
            result.append((path, value))
    if len(result) > 1:
        raise ValueError(f"Multiple matching formal forecasts for {year} {model}; review before evaluation.")
    return result


def verify_forecast(path, report):
    if set(report["files_sha256"]) != {report["checkpoint_file"], report["forecast_file"]}:
        raise ValueError("Forecast artifact manifest is incomplete.")
    for name, expected in report["files_sha256"].items():
        if Path(name).name != name or file_sha256(Path(path).parent/name) != expected:
            raise ValueError(f"Annual model artifact changed: {Path(path).parent/name}")

