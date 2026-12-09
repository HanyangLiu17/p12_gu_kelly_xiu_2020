"""Independent numerical and scheduling checks for the additive deadline path."""
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))
from gkx.annual_models import fit_annual_model
from gkx.artifacts import signature
from gkx.deadline_boosting import fit_boosting_paths
from gkx.deadline_lineage import validate_selection
from gkx.deadline_runs import fit_ols_irls
from gkx.huber_cached import HuberMoments
from gkx.huber_irls import fit_unpenalized_irls
from gkx.linear_models import huber_value_gradient
from gkx.nonlinear_models import candidate_grid, fit_candidates
import accelerate_history as history


@pytest.fixture
def observations():
    rng = np.random.default_rng(456)
    xt = rng.normal(size=(160, 4)).astype("float32")
    xv = rng.normal(size=(90, 4)).astype("float32")
    yt = .03+.07*xt[:, 0]-.02*xt[:, 1]+rng.normal(0, .04, len(xt))
    yv = .03+.07*xv[:, 0]-.02*xv[:, 1]+rng.normal(0, .04, len(xv))
    yt[:3] += [.5, -.8, 1.2]
    return xt, yt, xv, yv


@pytest.mark.parametrize("rank_deficient", [False, True])
def test_irls_matches_frozen_huber_predictions_and_objective(observations, rank_deficient):
    xt, yt, xv, yv = observations
    if rank_deficient:
        xt, xv = np.column_stack([xt, xt[:, 0], np.ones(len(xt))]), np.column_stack([xv, xv[:, 0], np.ones(len(xv))])
    protocol = json.loads((ROOT/"config/estimation_protocol.json").read_text())
    with threadpool_limits(limits=1):
        reference, before = fit_annual_model("OLS+H", xt, yt, xv, yv, protocol, seed=1)
        actual, after = fit_ols_irls(xt, yt, xv, yv, protocol)
    validate_selection("OLS+H", after, protocol)
    assert after["selected_parameters"] == before["selected_parameters"]
    np.testing.assert_allclose(actual.predict(xv), reference.predict(xv), atol=2e-5, rtol=1e-5)
    assert abs(actual.estimator.objective-reference.estimator.objective) < 1e-10


def test_irls_satisfies_independent_scipy_huber_optimum():
    rng = np.random.default_rng(72)
    x = np.column_stack([np.ones(120), rng.normal(size=(120, 5))])
    y = .05+.1*x[:, 1]+rng.normal(0, .1, 120)
    y[:8] += 3
    delta = .2
    with threadpool_limits(limits=1):
        actual, _ = fit_unpenalized_irls(HuberMoments(x, y, delta), tolerance=1e-8)
        independent = minimize(lambda b: huber_value_gradient(x, y, b, delta), np.zeros(x.shape[1]),
            jac=True, method="BFGS", options={"gtol": 1e-10})
    assert actual.stationarity <= 1e-8
    assert abs(actual.objective-independent.fun) < 1e-10
    np.testing.assert_allclose(x@actual.coef, x@independent.x, atol=1e-6)


def test_unconverged_irls_is_never_accepted(observations):
    xt, yt, _, _ = observations
    with pytest.raises(RuntimeError, match="did not converge"):
        fit_unpenalized_irls(HuberMoments(xt, yt, .03), max_iter=1, tolerance=1e-15)


def small_grid():
    return [{"depth": d, "learning_rate": rate, "trees": trees}
            for d in [1, 2] for rate in [.01, .1] for trees in [1, 5, 12]]


@pytest.mark.parametrize("workers", [1, 4])
def test_parallel_warm_start_boosting_is_identical_to_frozen_fit(tmp_path, observations, workers):
    xt, yt, xv, yv = observations
    with threadpool_limits(limits=1):
        original, parameters, scores = fit_candidates("GBRT+H", xt, yt, xv, yv,
            candidates=small_grid(), seed=23)
        fitted, selected, actual = fit_boosting_paths(xt, yt, xv, yv, small_grid(),
            seed=23, directory=tmp_path, identity={"fixture": True}, workers=workers, checkpoint_every=4)
    assert selected == parameters
    assert [r["parameters"] for r in actual] == [r["parameters"] for r in scores]
    np.testing.assert_allclose([r["validation_mse"] for r in actual], [r["validation_mse"] for r in scores], atol=1e-15)
    np.testing.assert_allclose(fitted.predict(xv), original.predict(xv), atol=1e-14)


def test_interrupted_tree_path_resumes_without_changing_predictions(tmp_path, observations):
    xt, yt, xv, yv = observations
    def interrupt(record):
        if record["phase"] == "boosting_path_checkpoint" and record["depth"] == 1 and record["learning_rate"] == .01:
            raise RuntimeError("simulated interruption")
    with threadpool_limits(limits=1):
        with pytest.raises(RuntimeError, match="simulated interruption"):
            fit_boosting_paths(xt, yt, xv, yv, small_grid(), seed=19, directory=tmp_path,
                identity={"fixture": True}, workers=1, checkpoint_every=4, progress=interrupt)
        records = []
        resumed, parameters, actual = fit_boosting_paths(xt, yt, xv, yv, small_grid(), seed=19,
            directory=tmp_path, identity={"fixture": True}, workers=4, checkpoint_every=4, progress=records.append)
        original, expected, _ = fit_candidates("GBRT+H", xt, yt, xv, yv, candidates=small_grid(), seed=19)
    assert any(r["phase"] == "boosting_path_resumed" for r in records)
    assert parameters == expected
    assert len(actual) == len(small_grid())
    np.testing.assert_allclose(resumed.predict(xv), original.predict(xv), atol=1e-14)


def test_changed_boosting_checkpoint_fails_hash_validation(tmp_path, observations):
    xt, yt, xv, yv = observations
    with threadpool_limits(limits=1):
        fit_boosting_paths(xt, yt, xv, yv, small_grid(), seed=19,
            directory=tmp_path, identity={"fixture": True}, checkpoint_every=12)
    receipt = next(tmp_path.glob("*/receipt_*.json"))
    value = json.loads(receipt.read_text())
    with (receipt.parent/value["file"]).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        fit_boosting_paths(xt, yt, xv, yv, small_grid(), seed=19,
            directory=tmp_path, identity={"fixture": True}, checkpoint_every=12)


def test_formal_boosting_lineage_rejects_reduced_grids():
    records = [{"parameters": p, "validation_mse": 1.} for p in candidate_grid("GBRT+H")]
    records.sort(key=lambda r: (r["parameters"]["depth"], r["parameters"]["learning_rate"], r["parameters"]["trees"]))
    selection = {"candidates": records, "selected_parameters": records[0]["parameters"], "validation_mse": 1.,
                 "test_data_used_for_selection": False, "validation_refitted_into_training": False}
    validate_selection("GBRT+H", selection, {})
    with pytest.raises(ValueError, match="entire original grid"):
        validate_selection("GBRT+H", {**selection, "candidates": records[:-1]}, {})


def test_all_years_and_models_are_scheduled_without_waiting_for_unrelated_pilots():
    cases = history.ordered_cases(2024)
    assert len(cases) == 494
    assert len({history.case_key(c) for c in cases}) == 494
    assert sum(c["year"] <= 2016 for c in cases) == 390
    assert {c["model"] for c in cases} == set(history.CPU_MODELS+history.GPU_MODELS)
    ready = history.eligible_cases(cases, {(1987, "NN1")}, {(1987, "GLM+H")}, {(1987, "GBRT+H")})
    assert {"year": 1988, "model": "NN1"} in ready
    assert {"year": 1988, "model": "GLM+H"} in ready
    assert {"year": 1987, "model": "GLM+H"} not in ready
    assert {"year": 1987, "model": "GBRT+H"} not in ready


def test_optional_per_model_pilot_does_not_block_other_models():
    cases = history.ordered_cases(1988)
    ready = history.eligible_cases(cases, {(1987, "NN1")}, set(), set(), require_pilot=True)
    assert {"year": 1988, "model": "NN1"} in ready
    assert {"year": 1988, "model": "GLM+H"} not in ready


def test_existing_glm_and_amended_ols_job_names_are_respected(tmp_path):
    policy = tmp_path/"_output/numerical_policies/fixture"
    policy.mkdir(parents=True)
    (policy/"policy.json").write_text(json.dumps({"base_protocol_sha256": "base", "derived_protocol_sha256": "amended"}))
    cases = [{"year": 1987, "model": m} for m in ["GLM+H", "OLS+H"]]
    jobs = [{"id": str(i), "name": "p12c-"+signature({"panel": "panel", "protocol": p, "case": c})[:16],
             "partition": "caslake", "state": "RUNNING"}
            for i, (p, c) in enumerate(zip(["base", "amended"], cases))]
    with patch.object(history, "ROOT", tmp_path):
        active = history.external_cases({"panel_identity": "panel", "protocol_sha256": "base", "cases": cases}, jobs)
    assert active == {(1987, "GLM+H"), (1987, "OLS+H")}


def test_gpu_allocation_requests_one_gpu_and_the_frozen_python(tmp_path):
    plan = {"resources": {"gpu": {"partition": "gpu", "cpus": 4, "memory": "32G", "time": "36:00:00"}},
            "gpu_python": "/fixture/gpu/python", "cpu_python": "/fixture/cpu/python", "plan_path": "/fixture/plan.json",
            "panel_identity": "fixture", "protocol_sha256": "fixture"}
    command = history.allocation_command(plan, {"year": 1988, "model": "NN1"}, tmp_path)
    assert "--gres=gpu:1" in command
    assert "--time=36:00:00" in command
    assert "/fixture/gpu/python" in command


def test_new_annual_forecast_lineage_is_explicit_and_rejects_bad_certificates(tmp_path, observations):
    import shutil
    from gkx.deadline_lineage import EXTRA_FILES, implementation_hashes, matching_forecasts, verify_forecast
    from gkx.forecast_lineage import FAST_FILES
    from gkx.model_status import MODEL_FILES
    from gkx.artifacts import file_sha256
    (tmp_path/"src/gkx").mkdir(parents=True)
    (tmp_path/"config").mkdir()
    for name in set(MODEL_FILES+FAST_FILES+EXTRA_FILES):
        shutil.copyfile(ROOT/"src/gkx"/name, tmp_path/"src/gkx"/name)
    shutil.copyfile(ROOT/"config/estimation_protocol.json", tmp_path/"config/estimation_protocol.json")
    protocol = json.loads((tmp_path/"config/estimation_protocol.json").read_text())
    with threadpool_limits(limits=1):
        _, selection = fit_ols_irls(*observations, protocol)
    identity = {"model": "OLS+H", "year": 1988, "panel_identity": "synthetic_fixture",
        "protocol_sha256": file_sha256(tmp_path/"config/estimation_protocol.json"),
        "solver": "full_history_exact_huber_irls_v1", "code": implementation_hashes(tmp_path)}
    directory = tmp_path/"_output/annual_models/OLSpH/1988/fixture"
    directory.mkdir(parents=True)
    fit, forecast = directory/"fit_fixture", directory/"forecast_fixture"
    fit.write_text("synthetic fixture only")
    forecast.write_text("synthetic fixture only")
    report = {"identity": identity, "identity_sha256": signature(identity), "selection": selection,
        "source_origin": "original_wrds_rebuild", "formal_run": True, "complete": True,
        "fixture_only": True, "checkpoint_file": fit.name, "forecast_file": forecast.name,
        "files_sha256": {p.name: file_sha256(p) for p in [fit, forecast]}}
    path = directory/"complete_fixture.json"
    path.write_text(json.dumps(report))
    matches = matching_forecasts(tmp_path, "synthetic_fixture", identity["protocol_sha256"], 1988, "OLS+H")
    assert len(matches) == 1
    verify_forecast(*matches[0])
    report["selection"]["candidates"][0]["stationarity"] = .01
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="full-row certificate"):
        matching_forecasts(tmp_path, "synthetic_fixture", identity["protocol_sha256"], 1988, "OLS+H")


def test_all_4000_boosting_scores_match_the_full_original_grid(tmp_path):
    rng = np.random.default_rng(83)
    xt, xv = rng.normal(size=(48, 3)).astype("float32"), rng.normal(size=(24, 3)).astype("float32")
    yt, yv = .1*xt[:, 0]+rng.normal(0, .03, 48), .1*xv[:, 0]+rng.normal(0, .03, 24)
    with threadpool_limits(limits=1):
        original, expected, scores = fit_candidates("GBRT+H", xt, yt, xv, yv, seed=32800)
        actual, selected, records = fit_boosting_paths(xt, yt, xv, yv, candidate_grid("GBRT+H"),
            seed=32800, directory=tmp_path, identity={"synthetic_fixture": True}, workers=4)
    assert len(records) == len(scores) == 4000
    assert selected == expected
    np.testing.assert_allclose([r["validation_mse"] for r in records], [r["validation_mse"] for r in scores], atol=1e-15)
    np.testing.assert_allclose(actual.predict(xv), original.predict(xv), atol=1e-14)


def test_resumed_controller_recognizes_orphaned_own_allocations(tmp_path):
    case = {"year": 2001, "model": "NN3"}
    plan = {"panel_identity": "panel", "protocol_sha256": "protocol", "cases": [case]}
    jobs = [{"id": "1234", "name": history.job_name(plan, case), "partition": "gpu", "state": "RUNNING"}]
    with patch.object(history, "ROOT", tmp_path):
        assert history.external_cases(plan, jobs) == {(2001, "NN3")}


def test_cpu_failure_does_not_stop_other_models_or_gpu_lane(tmp_path):
    from datetime import datetime, timezone, timedelta
    from types import SimpleNamespace
    cases = [{"year": 1987, "model": m} for m in ["OLS-3+H", "PLS", "NN1"]]
    plan = {"semantic_key": "fixture", "panel_identity": "fixture", "protocol_sha256": "fixture",
        "cases": cases, "concurrency": {"cpu": 2, "gpu": 1}, "require_model_pilot": False,
        "deadline": (datetime.now(timezone.utc)+timedelta(hours=1)).isoformat(), "reserve_minutes": 20,
        "last_year": 1987, "controller_host": "fixture", "session": "fixture"}
    directory = tmp_path/"plan"
    directory.mkdir()
    args = SimpleNamespace(plan=directory/"plan.json", resume=False, no_evaluate=True)
    finished = set()
    def completion(plan, case, verify=False):
        return Path("fixture_complete") if history.case_key(case) in finished else None
    def run(plan, case):
        if case["model"] == "OLS-3+H":
            return {"case": case, "complete": False, "returncode": 1}
        finished.add(history.case_key(case))
        return {"case": case, "complete": True, "returncode": 0}
    with patch.object(history, "ROOT", tmp_path), patch.object(history, "validate_plan", return_value=plan), \
         patch.object(history, "queued_jobs", return_value=[]), patch.object(history, "completed_case", side_effect=completion), \
         patch.object(history, "run_case", side_effect=run), patch.object(history.time, "sleep"):
        history.controller(args)
    report = json.loads(next(directory.glob("controller_end_*.json")).read_text())
    assert report["completed"] == 2
    assert len(report["errors"]) == 1
    assert not report["complete"]
    assert (1987, "NN1") in finished
    assert (1987, "PLS") in finished


def test_queue_expands_array_tasks_before_counting_gpu_submission_slots():
    from types import SimpleNamespace
    response = SimpleNamespace(stdout="123_0|old-array|gpu|PENDING\n123_1|old-array|gpu|PENDING\n")
    with patch.object(history.subprocess, "run", return_value=response) as run:
        jobs = history.queued_jobs()
    assert "--array" in run.call_args.args[0]
    assert len(jobs) == 2


def test_compact_status_reports_real_epoch_timing(tmp_path, capsys):
    plan = {"plan_path": str(tmp_path/"plan.json"), "last_year": 2024, "deadline": "fixture"}
    log = tmp_path/"cases/1988_NN1/attempt_fixture/worker.log"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps({"phase": "neural_batched_epoch", "epoch": 2, "seconds": 1.25})+"\n")
    report = {"completed": 11, "expected": 494, "paper_completed": 11, "paper_expected": 390,
              "by_model": {"NN1": {"completed_years": [1987]}}}
    with patch.object(history, "status", return_value=report), patch.object(history, "queued_jobs", return_value=[]):
        history.print_compact_status(plan)
    output = capsys.readouterr().out
    assert "11/494" in output and '"seconds": 1.25' in output


def test_only_verified_dead_pending_arrays_are_released(tmp_path):
    import getpass, os
    from types import SimpleNamespace
    from unittest.mock import Mock
    owner = os.environ.get("USER") or getpass.getuser()
    response = SimpleNamespace(returncode=0, stderr="", stdout=(
        f"64602122_0|p12-annual-cpu|{owner}|PENDING|DependencyNeverSatisfied\n"
        f"64602124_0|p12-annual-gpu|{owner}|RUNNING|None\n"))
    run = Mock(side_effect=[response, SimpleNamespace(returncode=0, stderr="")])
    cancelled = history.clear_obsolete_arrays({"plan_path": str(tmp_path/"plan.json")}, run=run)
    assert cancelled == ["64602122"]
    assert run.call_args_list[1].args[0] == ["scancel", "64602122"]


def test_dependency_cleanup_refuses_another_owner_before_any_cancellation(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    run = Mock(return_value=SimpleNamespace(returncode=0, stderr="",
        stdout="64602122_0|p12-annual-cpu|another-owner|PENDING|DependencyNeverSatisfied\n"))
    with pytest.raises(ValueError, match="another job/owner"):
        history.clear_obsolete_arrays({"plan_path": str(tmp_path/"plan.json")}, run=run)
    assert run.call_count == 1
