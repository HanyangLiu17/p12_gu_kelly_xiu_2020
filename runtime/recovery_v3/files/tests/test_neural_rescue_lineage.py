"""Combined lineage never replaces accepted forecasts or accepts partial grids."""
import copy
import json
from pathlib import Path

import pytest

from gkx.artifacts import file_sha256, signature
from gkx.nonlinear_models import candidate_grid
from gkx import neural_rescue_runs as rescue


@pytest.fixture
def report(tmp_path, monkeypatch):
    config = tmp_path/"config/estimation_protocol.json"
    config.parent.mkdir()
    config.write_bytes((Path(__file__).resolve().parents[1]/"config/estimation_protocol.json").read_bytes())
    protocol_sha = file_sha256(config)
    records = [{"parameters": p, "validation_mse": float(i+1), "ensemble_members": 10}
               for i, p in enumerate(candidate_grid("NN5"))]
    selection = {"model": "NN5", "candidates": records, "selected_parameters": records[0]["parameters"],
                 "validation_mse": 1., "neural_ensemble_members": 10,
                 "independent_seeds_and_early_stopping": True,
                 "test_data_used_for_selection": False, "validation_refitted_into_training": False,
                 "unfolded_state_replay_verified": True, "batchnorm_folded": False}
    identity = {"solver": rescue.RESCUE_SOLVER, "panel_identity": "panel", "protocol_sha256": protocol_sha,
                "year": 1990, "model": "NN5", "code": {"new": "verified"}}
    value = {"complete": True, "formal_run": True, "source_origin": "original_wrds_rebuild",
             "identity": identity, "identity_sha256": signature(identity), "selection": selection}
    path = tmp_path/"_output/annual_models/NN5/1990/new/complete_one.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(value))
    monkeypatch.setattr(rescue, "original_matches", lambda *a: [])
    monkeypatch.setattr(rescue, "implementation_hashes", lambda *a: {"new": "verified"})
    return tmp_path, path, value, protocol_sha


def matches(report):
    root, _, _, protocol = report
    return rescue.matching_forecasts(root, "panel", protocol, 1990, "NN5")


def test_accepts_complete_unfolded_grid_and_checks_artifacts_when_requested(report, monkeypatch):
    root, path, value, protocol = report
    assert matches(report) == [(path, value)]
    verified = []
    monkeypatch.setattr(rescue, "verify_forecast", lambda *a: verified.append(a))
    plan = {"panel_identity": "panel", "protocol_sha256": protocol,
            "cases": [{"year": 1990, "model": "NN5"}]}
    assert rescue.completed_case(plan, plan["cases"][0], verify=True, root=root) == path
    assert verified == [(path, value)]
    assert rescue.status(plan, root=root)["complete"]


def test_old_accepted_results_are_preserved_and_competing_runs_are_rejected(report, monkeypatch):
    root, path, _, protocol = report
    old = (Path("accepted_old.json"), {"original": True})
    monkeypatch.setattr(rescue, "original_matches", lambda *a: [old])
    with pytest.raises(ValueError, match="Competing accepted"):
        matches(report)
    path.unlink()
    assert rescue.matching_forecasts(root, "panel", protocol, 1990, "NN5") == [old]
    assert rescue.matching_forecasts(root, "panel", protocol, 1990, "RF") == [old]


@pytest.mark.parametrize("change", ["missing_candidate", "missing_member", "folded", "unverified", "test_selection"])
def test_incomplete_or_unverified_experiments_are_never_accepted(report, change):
    _, path, original, _ = report
    value = copy.deepcopy(original)
    selection = value["selection"]
    if change == "missing_candidate":
        selection["candidates"].pop()
    elif change == "missing_member":
        selection["candidates"][0]["ensemble_members"] = 9
    elif change == "folded":
        selection["batchnorm_folded"] = True
    elif change == "unverified":
        selection["unfolded_state_replay_verified"] = False
    else:
        selection["test_data_used_for_selection"] = True
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        matches(report)


def test_changed_source_identity_is_not_mislabeled_as_the_recovery(report):
    _, path, original, _ = report
    value = copy.deepcopy(original)
    value["identity"]["code"] = {"unreviewed": "source"}
    value["identity_sha256"] = signature(value["identity"])
    path.write_text(json.dumps(value))
    assert matches(report) == []


def test_protocol_edit_is_rejected(report):
    root, _, _, _ = report
    (root/"config/estimation_protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="unchanged original"):
        matches(report)
