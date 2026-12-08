"""Explicit, model-specific iteration budgets without changing the experiment.

Only OLS+H's iteration cap may increase. The original protocol, APG code,
Huber calibration, convergence tolerance and statistical tuning stay fixed.
Each derived file remains distinct and is reconciled explicitly at evaluation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .artifacts import file_sha256, signature
from .direct_runs import write_immutable
from .forecast_lineage import FAST_SOLVER, matching_forecasts as base_matches, verify_forecast
from .slurm_submission import read_json, write_new


def create_budget_policy(root, max_iterations, *, year=1987, authorization="explicit CLI execution"):
    root = Path(root)
    base_path = root/"config/estimation_protocol.json"
    base = read_json(base_path)
    if (type(max_iterations) is not int or not base["huber_max_iterations"] < max_iterations <= 1000000
            or year != 1987):
        raise ValueError("The first-year OLS cap must increase, with a finite maximum of 1,000,000.")
    identity = {"model": "OLS+H", "year": year, "base_protocol_sha256": file_sha256(base_path),
                "max_iterations": max_iterations, "algorithm": "unchanged_cached_APG"}
    directory = root/"_output/numerical_policies"/signature(identity)[:24]
    directory.mkdir(parents=True, exist_ok=True)
    protocol_path = directory/"protocol.json"
    derived = {**base, "huber_max_iterations": max_iterations}
    write_immutable(protocol_path, derived)
    policy_path = directory/"policy.json"
    if not policy_path.exists():
        write_new(policy_path, {**identity, "created_utc": datetime.now(timezone.utc).isoformat(),
            "base_protocol_file": str(base_path), "derived_protocol_file": str(protocol_path),
            "derived_protocol_sha256": file_sha256(protocol_path), "authorization_reference": authorization,
            "amended_after_pilot_failure": True, "changed_fields": ["huber_max_iterations"],
            "statistical_settings_changed": False, "validation_or_test_performance_used_for_amendment": False})
    validate_budget_policy(policy_path, root, identity["base_protocol_sha256"])
    return policy_path


def validate_budget_policy(path, root, base_sha):
    root, path = Path(root), Path(path)
    policy = read_json(path)
    base_path = root/"config/estimation_protocol.json"
    derived_path = path.parent/"protocol.json"
    if (policy.get("model") != "OLS+H" or policy.get("year") != 1987
            or policy.get("algorithm") != "unchanged_cached_APG"
            or policy.get("base_protocol_sha256") != base_sha or file_sha256(base_path) != base_sha
            or Path(policy["base_protocol_file"]).resolve() != base_path.resolve()
            or Path(policy["derived_protocol_file"]).resolve() != derived_path.resolve()
            or file_sha256(derived_path) != policy["derived_protocol_sha256"]
            or policy.get("changed_fields") != ["huber_max_iterations"]
            or policy.get("statistical_settings_changed") is not False
            or policy.get("validation_or_test_performance_used_for_amendment") is not False):
        raise ValueError("Unverified OLS-only numerical budget policy.")
    base, derived = read_json(base_path), read_json(derived_path)
    changed = {name for name in set(base)|set(derived) if base.get(name) != derived.get(name)}
    cap = derived.get("huber_max_iterations")
    if (set(base) != set(derived) or changed != {"huber_max_iterations"}
            or type(cap) is not int or not base["huber_max_iterations"] < cap <= 1000000
            or cap != policy["max_iterations"]):
        raise ValueError("A numerical amendment may change only the iteration cap, never statistical settings or tolerance.")
    return policy, derived


def matching_forecasts(root, panel_identity, base_protocol_sha, year, model):
    matches = base_matches(root, panel_identity, base_protocol_sha, year, model)
    if model != "OLS+H" or year != 1987:
        return matches
    seen = set()
    for path in (Path(root)/"_output/numerical_policies").glob("*/policy.json"):
        raw = read_json(path)
        if raw.get("base_protocol_sha256") != base_protocol_sha:
            continue
        policy, derived = validate_budget_policy(path, root, base_protocol_sha)
        sha = policy["derived_protocol_sha256"]
        if sha in seen:
            continue
        seen.add(sha)
        for report_path, report in base_matches(root, panel_identity, sha, year, model):
            candidates = report.get("selection", {}).get("candidates", [])
            if (report["identity"].get("solver") != FAST_SOLVER or len(candidates) != 1
                    or not candidates[0].get("full_row_certificate_verified")
                    or not candidates[0]["stationarity"] <= derived["huber_stationarity_tolerance"]
                    or not 0 < candidates[0]["iterations"] <= derived["huber_max_iterations"]):
                raise ValueError("OLS numerical-budget result lacks its unchanged APG/full-row convergence certificate.")
            matches.append((report_path, report))
    if len(matches) > 1:
        raise ValueError("Multiple completed OLS forecasts across numerical budgets require review; no performance-based selection.")
    return matches
