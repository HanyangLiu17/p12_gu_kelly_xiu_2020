"""Use actual RCC rejection wording to distinguish a refused request from a lost receipt."""

import sys
from pathlib import Path
from types import SimpleNamespace

TEAM = Path(__file__).resolve().parents[1] / "scripts/team"
sys.path.insert(0, str(TEAM))

from campaign import atomic, read
from slurm_budget import RECHECK_SECONDS, allow_request, su_denied
from submit import pending_receipts
from supervise import finish

DENIED = """sbatch: error: Partition: caslake
sbatch: error: Account: finm32800
sbatch: error: Verification: ***REJECTED***
sbatch: error: Reason: No sufficient SU allocations for a shared partition
sbatch: error: Batch job submission failed: Access/permission denied"""


def test_old_denials_release_only_their_pairs(tmp_path, monkeypatch):
    hist = tmp_path / "submissions"
    atomic(
        hist / "refused.json",
        {"pairs": [[2025, "GLM"], [2019, "NN5"]], "response": DENIED},
    )
    atomic(
        hist / "uncertain.json",
        {"pairs": [[2006, "NN4"]], "response": "Connection timed out"},
    )
    atomic(hist / "running.json", {"pairs": [[2019, "NN5"]], "job": "123"})
    monkeypatch.setattr(
        "submit.subprocess.run",
        lambda *a, **k: SimpleNamespace(stdout="123|123_0|RUNNING"),
    )
    assert pending_receipts(tmp_path) == {(2019, "NN5"), (2006, "NN4")}
    assert not su_denied({"response": DENIED + "\n123;cluster"})
    assert not su_denied({"response": DENIED, "returncode": 0})
    assert not su_denied({"response": DENIED, "status": "unconfirmed"})


def test_recheck_cooldown_and_restoration(tmp_path, monkeypatch):
    account, part = "finm32800", "caslake"
    atomic(tmp_path / "submissions/old.json", {"response": DENIED, "created": 10})
    clock = [11]
    monkeypatch.setattr("slurm_budget.time.time", lambda: clock[0])
    result = SimpleNamespace(returncode=1, stdout="", stderr=DENIED)
    calls = []

    def invoke(args, **kwargs):
        calls.append(args)
        return result

    monkeypatch.setattr("slurm_budget.subprocess.run", invoke)
    args = ["sbatch", "--parsable", "--mem", "96G", "worker.sh"]
    assert not allow_request(tmp_path, account, part, args) and not calls
    assert allow_request(tmp_path, account, "different", args) and not calls
    clock[0] += RECHECK_SECONDS
    assert not allow_request(tmp_path, account, part, args) and calls == [
        ["sbatch", "--test-only", "--mem", "96G", "worker.sh"]
    ]
    assert not allow_request(tmp_path, account, part, args) and len(calls) == 1
    result.returncode, result.stderr = 0, ""
    assert (
        allow_request(tmp_path, account, part, args, check_now=True) and len(calls) == 2
    )
    atomic(
        tmp_path / "submissions/ok.json",
        {"created": clock[0], "job": "1111", "account": account, "partition": part},
    )
    assert allow_request(tmp_path, account, part, args) and len(calls) == 2


def test_report_retries_quota_but_preserves_submitted_id(tmp_path, monkeypatch):
    receipt = tmp_path / "report-submission.json"
    atomic(receipt, {"name": "gkr-report-prior", "response": DENIED, "created": 1})
    calls = []

    def submit(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(
            returncode=0,
            stdout=("Test succeeded" if "--test-only" in args else "2345"),
            stderr="",
        )

    monkeypatch.setattr("supervise.subprocess.run", submit)
    assert finish(tmp_path, tmp_path)
    assert (
        len(calls) == 2 and "--test-only" in calls[0] and "--test-only" not in calls[1]
    )
    assert (
        read(receipt)["job"] == "2345"
        and (tmp_path / "report-attempts/gkr-report-prior.json").is_file()
    )
    assert finish(tmp_path, tmp_path) and len(calls) == 2
