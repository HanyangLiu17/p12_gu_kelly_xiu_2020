"""Offline regression checks. GKX_REPO points to the project's year/model working tree."""

import datetime as dt
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
if os.getenv("GKX_REPO"):
    sys.path.insert(0, str(Path(os.environ["GKX_REPO"]) / "src"))
import common, controller as c, engine, sources, resume_fit


def test_clocks_and_interior(tmp_path, monkeypatch):
    from gkx.features import MACROS

    monkeypatch.setattr(sources, "RUN", tmp_path)
    m = pd.period_range("2025-10", "2026-03", freq="M")
    f = pd.DataFrame({"date": m.to_timestamp("M")})
    for k in [*MACROS, "rf", *sources.REPORT_COLS]:
        f[k] = 1.0
    f.loc[f.date > "2025-12-31", list(MACROS) + ["sp500_return"]] = np.nan
    ab = set(m)
    limits = sources.end_months(f, m[1], m[-1], ab, ab, ab)
    assert limits == ("2026-01", "2025-12")
    f.loc[f.date == pd.Timestamp("2025-11-30"), "rf"] = np.nan
    with pytest.raises(ValueError, match="gap"):
        sources.end_months(f, m[1], m[-1], ab, ab, ab)


def test_typed_copy_and_no_duplicate(tmp_path):
    class Stream:
        def __enter__(self):
            return [
                b"gvkey,datadate,saleq\n000123,2025-12-31,3.25\n000124,2025-12-31,#GKX_NULL#\n"
            ]

        def __exit__(self, *args):
            pass

    class Cursor:
        rowcount = 2

        def __init__(self):
            self.calls = []

        def copy(self, sql, bounds):
            self.calls.append(bounds)
            return Stream()

    from wrds_format import Query, convert

    cur = Cursor()
    q = Query("demo", "select demo from t", 2025, 2026)
    with patch.object(sources, "RAW", tmp_path):
        for _ in range(2):
            stem = sources.export(
                cur,
                q,
                [("gvkey", 25), ("datadate", 1082), ("saleq", 1700)],
                dt.date(2026, 1, 6),
                2026,
            )
    assert len(cur.calls) == 1 and cur.calls[0]["hi"] == dt.date(2026, 1, 7)
    dst = tmp_path / "demo.parquet"
    convert(tmp_path / (stem + ".csv"), dst, common.read(tmp_path / (stem + ".json")))
    f = pd.read_parquet(dst)
    assert f.gvkey.tolist() == ["000123", "000124"] and pd.isna(f.saleq[1])


def test_stock_publication_integrity(tmp_path):
    folder = tmp_path / "years/1990"
    sub = folder / "RF"
    sub.mkdir(parents=True)
    common.save(
        folder / "complete.json",
        {"year": 1990, "signature": "f" * 64, "models": ["RF"]},
    )
    common.save(sub / "fit.json", {"year": 1990, "model": "RF"})
    for n in ("importance.csv", "predictions.csv", "checkpoint.pkl"):
        (sub / n).write_text("X")
    assert engine.marked(folder) == ["RF"]
    (sub / "predictions.csv").write_text("")
    with pytest.raises(ValueError):
        engine.marked(folder)


def partition():
    return {
        "caslake": {
            "nodes": [(48, 167936)],
            "hours": 36,
            "maxjobs": 4,
            "maxsubmit": 3,
            "cpu": 48,
            "mem": None,
            "idle_cpus": 20,
        }
    }


def test_quota_and_walltime():
    p = c.POLICY
    s = partition()
    entry = c.entry()
    opts = c.options("1987/GBRT", entry, p, s, [])
    assert opts[0][-1] == 36 * 60
    jobs = [["1", "foreign", "RUNNING", "caslake", "other", "1", "n"]] * 3
    assert c.options("1987/GBRT", entry, p, s, jobs) == []
    entry["oom"] = 5
    assert c.options("1987/GBRT", entry, p, s, []) == []
    assert c.wall_hours("1-12:00:00") == 36 and c.wall_hours("2-00:00:00") == 48


def test_submit_crash_reconcile(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "RUN", tmp_path)
    monkeypatch.setattr(c, "progress", lambda k: "")
    ledger = c.initial()
    item = c.entry()
    ledger["tasks"]["1987/RF"] = item
    calls = []

    def cli(program, *args):
        calls.append(args[0])
        if args[0] == "--test-only":
            return SimpleNamespace(returncode=0, stdout="", stderr="feasible")
        raise c.subprocess.TimeoutExpired(program, 75)

    monkeypatch.setattr(c, "invoke", cli)
    with pytest.raises(c.subprocess.TimeoutExpired):
        c.dispatch("1987/RF", item, c.POLICY, partition(), [], ledger, {})
    saved = common.read(tmp_path / "ledger.json")
    task = saved["tasks"]["1987/RF"]
    token = task["attempts"][0]["token"]
    assert task["state"] == "INTENT"
    c.reconcile(
        saved,
        [["1337", token, "RUNNING", "caslake", "finm32800", "12", "node"]],
        c.POLICY,
    )
    assert (
        task["state"] == "SUBMITTED"
        and task["attempts"][0]["job"] == "1337"
        and calls.count("--parsable") == 1
    )


def test_retry_and_missing_artifacts(monkeypatch):
    monkeypatch.setattr(c, "marker", lambda k: False)
    monkeypatch.setattr(c, "progress", lambda k: "")
    item = c.entry()
    item["attempts"] = [{"token": "t", "job": "4"}]
    c.terminal("1987/RF", item, "OUT_OF_MEMORY", "0:9", c.POLICY)
    assert item["oom"] == 1 and item["state"] == "WAIT"
    c.terminal("1987/RF", item, "COMPLETED", "0:0", c.POLICY)
    assert item["state"] == "BLOCKED"
    c.terminal("1987/RF", item, "CANCELLED", "0:15", c.POLICY)
    assert item["state"] == "BLOCKED"


def test_gbrt_resumed_equals_monolithic(tmp_path, monkeypatch):
    from gkx import training, models

    raw = np.random.RandomState(3)
    x = raw.normal(size=(90, 7)).astype("f4")
    y = raw.normal(size=90).astype("f4")
    grid = [
        {"depth": d, "trees": n, "learning_rate": 0.1}
        for d in (1, 2)
        for n in (3, 6, 12)
    ]
    spec = ("GBRT", x[:60], y[:60], x[60:], y[60:], grid, (), "midway", True, 45, "cpu")
    baseline = models.fit_best(*spec)
    monkeypatch.setattr(training, "model_artifacts", training.model_artifacts)
    monkeypatch.setattr(training, "fit_best", training.fit_best)
    resume_fit.enable(tmp_path)
    real_store = resume_fit.store
    yielded = []

    def interrupted(p, o):
        real_store(p, o)
        if p.name == "boost-0.pkl" and not yielded:
            yielded.append(p)
            raise InterruptedError("simulate Slurm TIMEOUT")

    monkeypatch.setattr(resume_fit, "store", interrupted)
    with pytest.raises(InterruptedError):
        training.fit_best(*spec)
    assert resume_fit.load(yielded[0]).n_estimators_ == 5
    result = training.fit_best(*spec)
    assert result[1:] == baseline[1:]
    np.testing.assert_array_equal(result[0].predict(x), baseline[0].predict(x))


def test_last_memory_step_uses_actual_node_ceiling():
    job = c.entry()
    job["oom"] = 1
    job["attempts"] = [{"terminal": "OUT_OF_MEMORY", "GiB": 120}]
    opts = c.options("2010/GLM", job, c.POLICY, partition(), [])
    assert opts[0][3] == 164
    job["attempts"].append({"terminal": "OUT_OF_MEMORY", "GiB": 164})
    assert not c.options("2010/GLM", job, c.POLICY, partition(), [])
