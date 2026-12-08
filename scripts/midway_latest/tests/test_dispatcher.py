"""Persist the ledger on each poll, including restart, OOM, existing outputs and final report."""

import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import controller as c
import common


def test_entire_dispatch_restarts_and_recovers(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "RUN", tmp_path)
    p = {**c.POLICY, "inflight": 2, "submit_per_poll": 2, "accounting_grace_seconds": 0}
    monkeypatch.setattr(c, "policy", lambda: p)
    policy = {
        "caslake": {
            "hours": 36,
            "maxjobs": 4,
            "maxsubmit": 20,
            "cpu": None,
            "mem": None,
            "nodes": [(48, 167936)],
            "idle_cpus": 40,
        },
        "beagle3-bigmem": {
            "hours": 48,
            "maxjobs": 12,
            "maxsubmit": 20,
            "cpu": 64,
            "mem": None,
            "nodes": [(32, 512000)],
            "idle_cpus": 32,
        },
    }
    monkeypatch.setattr(c, "resources", lambda p: policy)
    q = {}
    history = {}
    count = Counter()
    consumed = []
    done = {"1990/OLS"}
    log = []

    def marker(key):
        return key in done

    monkeypatch.setattr(c, "marker", marker)
    monkeypatch.setattr(c, "progress", lambda k: "")
    monkeypatch.setattr(c, "queue", lambda: list(q.values()))
    monkeypatch.setattr(
        c,
        "acct",
        lambda ids, names, since: {
            tok: v for tok, v in history.items() if v[0] in ids or tok in names
        },
    )

    def command(program, *args):
        if args[0] == "--test-only":
            return SimpleNamespace(returncode=0, stdout="", stderr="feasible")
        token = args[args.index("--job-name") + 1]
        job = str(100 + len(log))
        kind = args[args.index(str(tmp_path / "ops/worker.sh")) + 2 :]
        key = kind[1] + "/" + kind[2] if kind[0] == "fit" else kind[0]
        part = args[args.index("-p") + 1]
        cpu = args[args.index("-c") + 1]
        mem = args[args.index("--mem") + 1]
        count[key] += 1
        log.append((job, key, token, mem))
        q[token] = [job, token, "RUNNING", part, "finm32800", cpu, "node1"]
        return SimpleNamespace(
            returncode=0,
            stdout="site verification passed\n" + job + ";midway3\n",
            stderr="",
        )

    monkeypatch.setattr(c, "invoke", command)
    ledger = c.initial()
    for i in range(26):
        c.tick(ledger, {}, {})
        ledger = common.read(tmp_path / "ledger.json")
        assert len(q) <= 2
        if ledger["status"] == "DONE":
            break
        for job, key, tok, mem in list(log):
            if job in consumed:
                continue
            consumed.append(job)
            q.pop(tok)
            state = (
                "OUT_OF_MEMORY"
                if key == "1990/GLM" and count[key] == 1
                else "COMPLETED"
            )
            history[tok] = (job, state, "0:9" if state == "OUT_OF_MEMORY" else "0:0")
            if state == "COMPLETED":
                done.add(key)
                if key == "prepare":
                    common.save(
                        tmp_path / "ready.json", {"first_year": 1990, "last_year": 1990}
                    )
    assert (
        ledger["status"] == "DONE" and count["1990/OLS"] == 0 and count["1990/GLM"] == 2
    )
    assert [row[-1] for row in log if row[1] == "1990/GLM"] == ["120G", "174G"]
    assert len(done) == 15 and log[-1][1] == "report"


def test_no_immediate_resubmit_when_slurm_has_no_record(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "RUN", tmp_path)
    monkeypatch.setattr(c, "acct", lambda *args: {})
    monkeypatch.setattr(c, "marker", lambda k: False)
    ledger = c.initial()
    x = c.entry()
    x.update(state="INTENT", attempts=[{"token": "token", "missing_since": 0}])
    ledger["tasks"]["report"] = x
    c.reconcile(ledger, [], c.POLICY)
    assert x["state"] == "UNKNOWN" and len(x["attempts"]) == 1
