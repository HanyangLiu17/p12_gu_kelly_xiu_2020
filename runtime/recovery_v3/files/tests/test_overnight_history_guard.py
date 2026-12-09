"""No-Slurm scheduling and cold-fit evidence checks for the overnight guard."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import overnight_history_guard as guard


def test_conservative_budgets_and_rolling_horizon():
    sample = {"one": {"model": "NN1", "year": 1989, "seconds": 341}}
    assert guard.budget({"model": "NN1", "year": 1991}, sample) == 60
    assert guard.budget({"model": "NN1", "year": 1992}, sample) is None
    assert guard.budget({"model": "NN5", "year": 1990}, sample) == 360
    assert guard.budget({"model": "GLM+H", "year": 1988}, sample) is None
    assert guard.budget({"model": "PCR", "year": 2024}, sample) == 60
    assert guard.budget({"model": "RF", "year": 1988}, sample) == 480
    assert guard.budget({"model": "RF", "year": 2000}, sample) is None
    assert guard.minutes("1-10:31:00") == 2071


@pytest.fixture
def queue(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    plan_path = root / "_output/accelerated_history/test/plan.json"
    plan_path.parent.mkdir(parents=True)
    cases = [{"model": "NN1", "year": 1989}, {"model": "NN5", "year": 1988}]
    plan = {"cases": cases, "plan_path": str(plan_path), "panel_identity": "p", "protocol_sha256": "s",
            "resources": {"gpu": {"partition": "gpu"}}, "session": "main"}
    name = guard.history.job_name(plan, cases[0])
    rows = [f"11|{name}|{os.getuid()}|finm32800|gpu|PENDING",
            f"12|{name}|{os.getuid()}|finm32800|gpu|RUNNING",
            f"13|{name}|{os.getuid()+1}|finm32800|gpu|PENDING",
            f"14|{name}|{os.getuid()}|other|gpu|PENDING"]
    calls, settings = [], {"minimum": "12:00:00"}
    def run(args, **kwargs):
        calls.append(args)
        text = "\n".join(rows) if args[0] == "squeue" else ""
        if args[:4] == ["scontrol", "-o", "show", "job"]:
            text = (f"JobId=11 JobName={name} UserId=user({os.getuid()}) Account=finm32800 "
                    f"Partition=gpu WorkDir={root} JobState=PENDING TimeLimit=1-10:31:00 TimeMin={settings['minimum']}")
        return SimpleNamespace(returncode=0, stdout=text, stderr="")
    return SimpleNamespace(root=root, plan=plan, run=run, calls=calls, rows=rows, settings=settings)


def test_only_exact_pending_owner_account_jobs_are_tuned_once(queue):
    state = guard.fresh_state()
    report = guard.observe(queue.plan, state, apply=True, run=queue.run, root=queue.root)
    updates = [c for c in queue.calls if c[:2] == ["scontrol", "update"]]
    assert updates == [["scontrol", "update", "JobId=11", "TimeMin=60"]]
    assert report["slurm_states"] == {"PENDING": 3, "RUNNING": 1}
    guard.observe(queue.plan, state, apply=True, run=queue.run, root=queue.root)
    assert len([c for c in queue.calls if c[:2] == ["scontrol", "update"]]) == 1
    queue.settings["minimum"] = "01:00:00"
    state["samples"]["slower"] = {"model": "NN1", "year": 1989, "seconds": 1000}
    guard.observe(queue.plan, state, apply=True, run=queue.run, root=queue.root)
    assert queue.calls[-1] == ["scontrol", "update", "JobId=11", "TimeMin=134"]


@pytest.mark.parametrize("reused", [False, True])
def test_only_complete_matching_cold_fits_inform_estimates(queue, monkeypatch, reused):
    report = queue.root / "_output/annual_models/NN1/1989/fit/complete_one.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"complete": True, "formal_run": True, "slurm_job_id": "99",
        "identity": {"model": "NN1", "year": 1989, "solver": guard.SOLVERS["NN1"]}}))
    attempt = Path(queue.plan["plan_path"]).parent / "cases/1989_NN1/attempt_one"
    attempt.mkdir(parents=True)
    (attempt / "launch.json").write_text("{}")
    (attempt / "worker_result.json").write_text(json.dumps({"complete": True, "slurm_job_id": "99", "output_report": str(report),
        "output_report_sha256": guard.file_sha256(report)}))
    events = [{"phase": "neural_backend_probe_reused"}]
    if reused:
        events.append({"phase": "neural_candidate_reused"})
    (attempt / "worker.log").write_text("\n".join(map(json.dumps, events)))
    monkeypatch.setattr(guard.history, "completed_case", lambda *a, **k: report)
    run = lambda *a, **k: SimpleNamespace(returncode=0, stdout="99|COMPLETED|341|\n", stderr="")
    state = guard.fresh_state()
    guard.learn(queue.plan, state, run, queue.root)
    assert len(state["samples"]) == (0 if reused else 1)
    if not reused:
        assert next(iter(state["samples"].values()))["seconds"] == 341


def test_snapshot_failures_preserved_and_read_only_never_updates(queue):
    snapshot = Path(queue.plan["plan_path"]).parent / "snapshot_one.json"
    snapshot.write_text(json.dumps({"completed": 12, "expected": 494,
        "failed_cases": [{"model": "NN5", "year": 1988}], "created_utc": "now"}))
    value = guard.observe(queue.plan, guard.fresh_state(), run=queue.run, root=queue.root)
    assert value["completed"] == 12 and value["failed_cases"][0]["model"] == "NN5"
    assert not any(c[0] == "scontrol" for c in queue.calls)


def test_start_is_shared_intent_idempotent_and_backup_failure_is_visible(queue, monkeypatch):
    monkeypatch.setattr(guard, "ROOT", queue.root)
    monkeypatch.setattr(guard, "queue_backup", lambda **k: (_ for _ in ()).throw(RuntimeError("source check failed")))
    directory = queue.root / "_output/overnight_history/test"
    first = guard.start(queue.plan, directory, run=queue.run)
    assert first["backup"]["status"] == "needs_review"
    assert first["status"] == "launch_requested"
    count = len(queue.calls)
    assert guard.start(queue.plan, directory, run=queue.run)["status"] == "already_recorded"
    assert len(queue.calls) == count


def test_saved_summary_is_short_and_keeps_failure_visibility(queue):
    value = {"created_utc": "now", "completed": 12, "expected": 494,
             "failed_cases": [{"model": "NN5", "year": 1988}],
             "jobs": [{"partition": "gpu", "state": "PENDING"}] * 12}
    summary = guard.summarize(value, queue.root)
    assert summary["slurm_by_partition_state"] == {"gpu/PENDING": 12}
    assert summary["failed_cases"] == value["failed_cases"] and "jobs" not in summary
