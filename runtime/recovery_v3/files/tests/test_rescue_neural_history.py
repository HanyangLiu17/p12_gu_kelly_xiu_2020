"""Recovery planning tests use no actual Slurm allocations or panel data."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rescue_neural_history as rescue


@pytest.fixture
def parent(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    path = root / "_output/accelerated_history/main/plan.json"
    path.parent.mkdir(parents=True)
    cases = [{"year": 1989, "model": "NN1"}, {"year": 1989, "model": "NN5"},
             {"year": 1990, "model": "NN5"}, {"year": 1989, "model": "GLM+H"}]
    plan = {"cases": cases, "plan_path": str(path), "semantic_key": "semantic",
            "panel_identity": "panel", "protocol_sha256": "protocol", "deadline": "2026-12-10T13:00:00-06:00",
            "resources": {"gpu": {"partition": "gpu", "cpus": 4, "memory": "48G", "time": "24:00:00"}},
            "gpu_python": "/approved/gpu/python", "cpu_python": "/approved/cpu/python"}
    path.write_text(json.dumps(plan))
    snapshot = path.parent / "snapshot_one.json"
    snapshot.write_text(json.dumps({"failed_cases": cases[:2] + [cases[-1]]}))
    monkeypatch.setattr(rescue, "ROOT", root)
    monkeypatch.setattr(rescue.history, "ROOT", root)
    monkeypatch.setattr(rescue.history, "validate_plan", lambda p: plan)
    monkeypatch.setattr(rescue.history, "queued_jobs", lambda: [])
    monkeypatch.setattr(rescue, "completed_case", lambda p, c, **k: None)
    monkeypatch.setattr(rescue, "rescue_hashes", lambda: {"fixture": "immutable"})
    args = SimpleNamespace(plan=path, gpu_jobs=4, memory="64G", hours=8)
    return SimpleNamespace(root=root, plan=plan, path=path, args=args, snapshot=snapshot)


def test_only_explicitly_failed_missing_nn_cases_selected(parent, monkeypatch):
    spec = rescue.prepare(parent.args)
    assert spec["targets"] == parent.plan["cases"][:2]
    monkeypatch.setattr(rescue, "completed_case", lambda p, c, **k: Path("accepted") if c["model"] == "NN1" else None)
    assert rescue.prepare(parent.args)["targets"] == [parent.plan["cases"][1]]


def test_existing_project_gpu_work_blocks_new_lane(parent, monkeypatch):
    name = rescue.history.job_name(parent.plan, parent.plan["cases"][0])
    monkeypatch.setattr(rescue.history, "queued_jobs", lambda: [{"partition": "gpu", "name": name, "state": "PENDING"}])
    with pytest.raises(ValueError, match="still active/queued"):
        rescue.prepare(parent.args)


def test_allocation_preserves_original_worker_identity_and_has_no_time_min(parent, monkeypatch):
    spec = rescue.prepare(parent.args)
    monkeypatch.setattr(rescue, "now", lambda: datetime(2026, 12, 9, 12, tzinfo=timezone.utc))
    attempt = Path(spec["spec_path"]).parent / "cases/1989_NN1/attempt_fixture"
    command = rescue.allocation(spec, parent.plan, spec["targets"][0], attempt)
    assert "--cpus-per-task=4" in command and "--mem=64G" in command and "--time=08:00:00" in command
    assert "/approved/gpu/python" in command
    assert command[command.index("--plan") + 1] == str(parent.path)
    assert any(x.startswith("--job-name=p12nnr-") for x in command)
    assert not any("time-min" in x.lower() for x in command)
    assert command[command.index("--attempt") + 1] == str(attempt)


def test_gpu_cap_counts_external_pending_and_running_jobs():
    jobs = [{"partition": "gpu", "name": "elsewhere"}] * 11
    assert rescue.gpu_slots(jobs, set(), 4) == 1
    assert rescue.gpu_slots(jobs + [{"partition": "gpu", "name": "own"}], {"own"}, 4) == 1
    assert rescue.gpu_slots(jobs * 2, set(), 4) == 0


@pytest.mark.parametrize("text, expected", [("AssertionError: not equal to tolerance", "assertion"),
    ("CANCELLED DUE TO TIME LIMIT", "transient"), ("CUDA out of memory", "memory"),
    ("Frozen source changed", "identity"), ("Nonfinite validation", "nonfinite")])
def test_failure_classifier_never_relabels_deterministic_errors_transient(text, expected):
    assert rescue.failure_kind(text) == expected


def test_new_snapshot_name_does_not_bypass_existing_submission_intent(parent, monkeypatch):
    calls = []
    monkeypatch.setattr(rescue.subprocess, "run", lambda args, **k: calls.append(args) or SimpleNamespace(returncode=0))
    spec = rescue.prepare(parent.args)
    first = rescue.launch(spec)
    assert first["status"] == "launch_requested"
    parent.snapshot.rename(parent.snapshot.with_name("snapshot_newer.json"))
    later = rescue.prepare(parent.args)
    assert later["spec_path"] == spec["spec_path"]
    assert rescue.launch(later)["status"] == "already_recorded"
    assert len(calls) == 1 and calls[0][:2] == ["tmux", "new-session"]
    assert json.loads(parent.path.read_text()) == parent.plan


def run_controller_fixture(parent, monkeypatch, run_case):
    spec = rescue.prepare(parent.args)
    path = Path(spec["spec_path"])
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(rescue, "validate_spec", lambda p: (spec, parent.plan))
    monkeypatch.setattr(rescue, "run_case", run_case)
    monkeypatch.setattr(rescue, "main_lock_free", lambda p: False)
    monkeypatch.setattr(rescue, "actual_status", lambda p: {"complete": False, "completed": 185, "expected": 494})
    import time
    real_sleep = time.sleep
    monkeypatch.setattr(rescue.time, "sleep", lambda delay: real_sleep(.005))
    monkeypatch.setattr(rescue, "now", lambda: datetime(2026, 12, 9, 12, tzinfo=timezone.utc))
    rescue.controller(path)
    return json.loads((path.parent / "controller_end.json").read_text())


def test_deterministic_pilot_failures_are_not_retried_or_evaluated(parent, monkeypatch):
    calls = []
    def fail(spec, plan, case):
        calls.append(case)
        return {"case": case, "complete": False, "failure_kind": "assertion"}
    final = run_controller_fixture(parent, monkeypatch, fail)
    assert calls == parent.plan["cases"][:1]
    assert not final["evaluation_submitted"] and not final["ready_for_evaluation"]


def test_each_timeout_has_only_one_additional_checkpoint_attempt(parent, monkeypatch):
    parent.snapshot.write_text(json.dumps({"failed_cases": parent.plan["cases"][:1]}))
    calls = []
    def timeout(spec, plan, case):
        calls.append(case)
        return {"case": case, "complete": False, "failure_kind": "transient"}
    final = run_controller_fixture(parent, monkeypatch, timeout)
    assert len(calls) == 2 and len(final["results"]) == 2


def test_canaries_prioritize_folded_early_and_largest_late_failure(parent):
    parent.plan["cases"].append({"year": 2024, "model": "NN5"})
    cases = parent.plan["cases"]
    targets = rescue.target_cases(parent.plan, {"failed_cases": cases})
    assert targets[:2] == [{"year": 1990, "model": "NN5"}, {"year": 2024, "model": "NN5"}]


def test_two_successful_canaries_are_required_before_concurrency_expands(parent, monkeypatch):
    import threading
    parent.snapshot.write_text(json.dumps({"failed_cases": parent.plan["cases"][:3]}))
    counters, lock = {"active": 0, "peak": 0, "finished": []}, threading.Lock()
    def succeed(spec, plan, case):
        with lock:
            counters["active"] += 1
            counters["peak"] = max(counters["peak"], counters["active"])
            if len(counters["finished"]) < 2:
                assert counters["active"] == 1
            counters["finished"].append(case)
            counters["active"] -= 1
        return {"case": case, "complete": True}
    monkeypatch.setattr(rescue, "start_finalizer", lambda s, p: {"status": "test_requested"})
    snapshots, original_journal = [], rescue.journal
    def capture(directory, value):
        snapshots.append(value)
        original_journal(directory, value)
    monkeypatch.setattr(rescue, "journal", capture)
    final = run_controller_fixture(parent, monkeypatch, succeed)
    assert len(counters["finished"]) == 3 and final["finalizer"]["status"] == "test_requested"
    assert all(len(v["active"]) <= 1 for v in snapshots if v.get("pilot_passed") is False)
    assert any(v.get("pilot_completed") == 1 and v.get("pilot_passed") is False for v in snapshots)


@pytest.mark.parametrize("already_accepted", [False, True])
def test_new_worker_uses_new_solver_original_lock_and_preserves_existing_results(parent, monkeypatch, already_accepted):
    spec = rescue.prepare(parent.args)
    attempt = Path(spec["spec_path"]).parent / "cases/1989_NN1/attempt_new"
    attempt.mkdir(parents=True)
    report = parent.root / "_output/annual_models/NN1/1989/versioned/complete.json"
    report.parent.mkdir(parents=True)
    report.write_text('{"formal_run": true}')
    stage = parent.root / "input_receipt.json"
    stage.write_text(json.dumps({"panel_report": "unchanged-panel", "inputs_report": "unchanged-inputs"}))
    parent.plan.update({"gpu_python": sys.executable, "panel_report_sha256": "panelsha",
                        "input_receipt": str(stage), "protocol_file": "unchanged-protocol"})
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    monkeypatch.setattr(rescue.socket, "gethostname", lambda: "midway3-0277")
    accepted, calls = {"path": report if already_accepted else None}, []
    monkeypatch.setattr(rescue, "completed_case", lambda *a, **k: accepted["path"])
    def fit(*args, **kwargs):
        calls.append((args, kwargs))
        accepted["path"] = report
        return report
    monkeypatch.setitem(sys.modules, "gkx.neural_rescue_runs", SimpleNamespace(run_annual_rescue=fit))
    args = SimpleNamespace(year=1989, model="NN1", plan=parent.path, attempt=attempt)
    original = parent.path.read_bytes()
    rescue.worker(args, spec, parent.plan)
    result = json.loads((attempt / "worker_result.json").read_text())
    assert result["output_report_sha256"] == rescue.file_sha256(report)
    assert parent.path.read_bytes() == original
    key = rescue.signature({"panel_report_sha256": "panelsha", "protocol_sha256": "protocol", "year": 1989, "model": "NN1"})
    assert (parent.root / "_output/model_case_locks" / (key + ".lock")).exists()
    assert len(calls) == (0 if already_accepted else 1)
    if calls:
        assert calls[0][0] == ("unchanged-panel", "unchanged-inputs")
        assert calls[0][1]["threads"] == 4 and calls[0][1]["protocol_path"] == "unchanged-protocol"


def test_existing_complete_tables_require_exact_lineage_and_csv_hashes(parent):
    runs = {}
    for case in parent.plan["cases"]:
        path = parent.root / "reports" / f"{case['year']}_{case['model']}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(case))
        runs[(case["year"], case["model"])] = path
    directory = parent.root / "_output/b_tables/complete_fixture"
    directory.mkdir(parents=True)
    csv = directory / "table1.csv"
    csv.write_text("model,r2\nNN1,0.1\n")
    report = {"complete": True, "panel_identity": "panel", "protocol_sha256": "protocol",
              "annual_runs": [{"year": y, "model": m, "completion_report": str(path),
                               "report_sha256": rescue.file_sha256(path)} for (y, m), path in runs.items()],
              "outputs_sha256": {csv.name: rescue.file_sha256(csv)}}
    path = directory / "complete.json"
    path.write_text(json.dumps(report))
    assert rescue.verified_tables(parent.plan, runs) == path
    csv.write_text("modified")
    with pytest.raises(ValueError, match="CSV changed"):
        rescue.verified_tables(parent.plan, runs)


def setup_finalizer(parent, monkeypatch):
    spec = rescue.prepare(parent.args)
    parent.plan["panel_job"] = "64604480"
    monkeypatch.setattr(rescue, "validate_spec", lambda p: (spec, parent.plan))
    monkeypatch.setattr(rescue, "now", lambda: datetime(2026, 12, 9, 12, tzinfo=timezone.utc))
    monkeypatch.setattr(rescue, "actual_status", lambda p: {"complete": True, "completed": 494, "expected": 494})
    return spec, rescue.finalizer_directory(parent.plan)


def test_finalizer_reuses_verified_tables_without_any_allocation(parent, monkeypatch):
    spec, directory = setup_finalizer(parent, monkeypatch)
    monkeypatch.setattr(rescue, "verified_runs", lambda p: {})
    monkeypatch.setattr(rescue, "verified_tables", lambda p, r: Path("verified_tables.json"))
    monkeypatch.setattr(rescue.subprocess, "run", lambda *a, **k: pytest.fail("No allocation may be submitted"))
    rescue.finalize(Path(spec["spec_path"]))
    assert json.loads((directory / "latest.json").read_text())["reused"] is True
    assert not (directory / "evaluation_intent.json").exists()


def test_new_solver_allows_single_composite_evaluation_while_old_main_is_busy(parent, monkeypatch):
    spec, directory = setup_finalizer(parent, monkeypatch)
    report = parent.root / "rescued.json"
    report.write_text(json.dumps({"identity": {"solver": "new_solver"}}))
    monkeypatch.setitem(sys.modules, "gkx.neural_rescue_runs", SimpleNamespace(RESCUE_SOLVER="new_solver"))
    monkeypatch.setattr(rescue, "verified_runs", lambda p: {(1989, "NN1"): report})
    tables, calls = [None, Path("complete_tables.json")], []
    monkeypatch.setattr(rescue, "verified_tables", lambda p, r: tables.pop(0))
    monkeypatch.setattr(rescue, "main_lock_free", lambda p: False)
    def allocate(command, **kwargs):
        assert (directory / "evaluation_intent.json").exists()
        calls.append(command)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(rescue.subprocess, "run", allocate)
    rescue.finalize(Path(spec["spec_path"]))
    assert len(calls) == 1 and calls[0][0] == "srun"
    assert "--cpus-per-task=8" in calls[0] and "--mem=64G" in calls[0]
    assert "/approved/gpu/python" in calls[0] and not any("--gres" in a for a in calls[0])
    assert json.loads((directory / "latest.json").read_text())["status"] == "complete"


def test_existing_evaluation_intent_blocks_uncertain_duplicate_allocation(parent, monkeypatch):
    spec, directory = setup_finalizer(parent, monkeypatch)
    directory.mkdir(parents=True)
    (directory / "evaluation_intent.json").write_text("{}")
    report = parent.root / "rescued.json"
    report.write_text(json.dumps({"identity": {"solver": "new_solver"}}))
    monkeypatch.setitem(sys.modules, "gkx.neural_rescue_runs", SimpleNamespace(RESCUE_SOLVER="new_solver"))
    monkeypatch.setattr(rescue, "verified_runs", lambda p: {(1989, "NN1"): report})
    monkeypatch.setattr(rescue, "verified_tables", lambda p, r: None)
    monkeypatch.setattr(rescue.subprocess, "run", lambda *a, **k: pytest.fail("Uncertain evaluation must not be repeated"))
    rescue.finalize(Path(spec["spec_path"]))
    assert json.loads((directory / "latest.json").read_text())["status"] == "evaluation_outcome_needs_review"
