"""Exercise the console against real project snapshots and controlled Slurm receipts."""

import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
DESK = REPO / "scripts/midway_console"
OPS = REPO / "scripts/midway_latest"


@pytest.fixture
def desk(monkeypatch):
    monkeypatch.syspath_prepend(str(OPS))
    monkeypatch.syspath_prepend(str(DESK))
    return DESK


@pytest.fixture
def setup(desk, tmp_path, monkeypatch):
    import trials
    from workspace import Project

    from gkx.data import prepare_data

    path = prepare_data(tmp_path / "_data", debug=True)
    current = Project(
        dict(
            base=str(tmp_path),
            data=str(path),
            run=str(tmp_path / "latest-run"),
            space=str(tmp_path / "console"),
            account="test",
            python=sys.executable,
            commit="a" * 40,
        )
    )
    monkeypatch.setattr(trials, "ensure_dispatcher", lambda project: None)
    return current, current.sources()[0][0]


def batch(source, model="PCR", candidates=None, mode="independent"):
    return dict(
        source=source["id"],
        model=model,
        years=[2003],
        profile="midway",
        candidates=candidates
        if candidates is not None
        else [{"components": 1}, {"components": 3}],
        mode=mode,
    )


def execute(root):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        SLURM_CPUS_PER_TASK="1",
    )
    return subprocess.run(
        ["bash", DESK / "worker.sh", sys.executable, DESK / "worker.py", root],
        env=env,
        text=True,
        capture_output=True,
    )


def test_scope_and_grouping(setup):
    import trials
    from catalog import read

    p, s = setup
    result = trials.submit(p, batch(s))
    assert (result["created"], result["existing"]) == (2, 0)
    assert trials.submit(p, batch(s))["ids"] == result["ids"]
    joint = trials.submit(p, batch(s, mode="joint"))
    default = trials.submit(p, batch(s, mode="defaults"))
    assert joint["created"] == default["existing"] == 1
    assert (
        read(p.spool / "requests" / joint["ids"][0] / "spec.json")["candidates"]
        == batch(s)["candidates"]
    )
    with pytest.raises(ValueError):
        trials.submit(p, dict(batch(s), years=[2004]))
    with pytest.raises(ValueError):
        trials.submit(p, batch(s, candidates=[{"components": 0}]))
    with pytest.raises(ValueError):
        trials.control(p, "../latest-run", "pause")
    assert not p.run.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Midway workers run on Linux")
def test_isolated_fit_resume_and_scores(setup, tmp_path):
    import trials
    from catalog import read
    from evidence import forecasts

    from gkx.training import train_year

    p, s = setup
    ids = trials.submit(p, batch(s, "OLS-3", [{}]))["ids"]
    root = p.spool / "requests" / ids[0]
    trials.control(p, ids[0], "pause")
    assert execute(root).returncode == 75
    assert not (root / "finished.json").exists()
    trials.control(p, ids[0], "resume")
    proc = execute(root)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    result = read(root / "finished.json")
    out = Path(result["path"])
    assert result["oos"]["months"] == 12 and result["oos"]["rows"] > 0
    # Full design path for OLS-3 provides a reference for the projected single-model route.
    panel = pd.read_parquet(Path(s["path"]) / "panel.parquet")
    train_year(panel, year=2003, output=tmp_path / "reference", models=("OLS-3", "PLS"))
    ref = tmp_path / "reference/2003/OLS-3"
    fields = ["permno", "date", "model"]
    new, old = (pd.read_csv(f / "predictions.csv") for f in [out, ref])
    pd.testing.assert_frame_equal(new[fields], old[fields])
    np.testing.assert_allclose(new.prediction, old.prediction, rtol=1e-10, atol=1e-13)
    assert result["mse"] == pytest.approx(
        read(ref / "fit.json")["validation_scores"][0]["validation_mse"], abs=1e-14
    )
    groups = forecasts(
        p, dict(year=2003, model="OLS-3", source=s["id"], profile="midway")
    )["groups"]
    assert (
        groups[0]["rows"][0]["default"] and groups[0]["rows"][0]["oos"] == result["oos"]
    )
    assert not p.run.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Midway workers run on Linux")
def test_joint_boosting_equals_independent_paths(setup):
    import trials
    from catalog import read

    p, s = setup
    payload = batch(
        s, "GBRT", [dict(depth=1, learning_rate=0.1, trees=n) for n in [3, 6]]
    )
    roots = [
        p.spool / "requests" / i
        for mode in ("independent", "joint")
        for i in trials.submit(p, dict(payload, mode=mode))["ids"]
    ]
    results = []
    for folder in roots:
        proc = execute(folder)
        assert proc.returncode == 0, proc.stderr + proc.stdout
        results.append(read(folder / "finished.json"))
    best = min(results[:2], key=lambda r: r["mse"])
    assert results[2]["selection"] == best["selection"]
    np.testing.assert_allclose(results[2]["mse"], best["mse"], rtol=1e-12)
    assert len(read(Path(results[2]["path"]) / "fit.json")["validation_scores"]) == 2
    assert (Path(best["path"]) / "predictions.csv").read_bytes() == (
        Path(results[2]["path"]) / "predictions.csv"
    ).read_bytes()


@pytest.mark.skipif(sys.platform != "linux", reason="Midway scheduler uses Linux")
def test_dispatch_hold_resume_oom_and_completed(setup, monkeypatch):
    import controller
    import dispatcher
    import trials
    from catalog import read

    p, s = setup
    ident = trials.submit(p, batch(s, "OLS-3", [{}]))["ids"][0]
    monkeypatch.setattr(controller, "RUN", p.spool)
    key = ident + "/OLS-3"
    live, receipts, calls = [], {}, []
    monkeypatch.setattr(controller, "queue", lambda: [list(row) for row in live])
    monkeypatch.setattr(
        controller,
        "resources",
        lambda _: {
            "caslake": dict(
                nodes=[(48, 170000)],
                hours=48,
                maxjobs=3,
                maxsubmit=4,
                cpu=48,
                mem=170000,
                idle_cpus=40,
            )
        },
    )
    monkeypatch.setattr(controller, "acct", lambda *args: receipts)

    def slurm(*args):
        calls.append(args)
        if args[:2] == ("sbatch", "--parsable"):
            token = args[args.index("--job-name") + 1]
            job = str(220 + len(calls))
            live.append([job, token, "PENDING", "caslake", "test", "2", "Priority"])
            return SimpleNamespace(returncode=0, stdout=job, stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(controller, "invoke", slurm)

    def tick():
        dispatcher.run(p.spool, once=True)
        return read(p.spool / "ledger.json")["tasks"][key]

    first = tick()["attempts"][0]
    trials.control(p, ident, "pause")
    tick()
    assert ("scontrol", "hold", first["job"]) in calls
    trials.control(p, ident, "resume")
    tick()
    assert ("scontrol", "release", first["job"]) in calls
    live.clear()
    receipts[first["token"]] = (first["job"], "OUT_OF_MEMORY", "0:125")
    second = tick()["attempts"][-1]
    assert second["GiB"] > first["GiB"] and second["token"] != first["token"]
    live.clear()
    receipts[second["token"]] = (second["job"], "FAILED", "75:0")
    trials.control(p, ident, "pause")
    assert tick()["state"] == "WAIT"
    assert len([args for args in calls if args[:2] == ("sbatch", "--parsable")]) == 2
    assert not p.run.exists()


def test_local_http_authorization(desk, tmp_path):
    from app import server

    class Fake:
        def handle(self, action, params):
            return {"action": action}

    with server(Fake(), 0, "test-token") as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{httpd.server_port}"
            assert "Cluster overview" in urllib.request.urlopen(url).read().decode()
            headers = {
                "Content-Type": "application/json",
                "Authorization": "Bearer test-token",
            }

            def send(headers):
                return urllib.request.urlopen(
                    urllib.request.Request(
                        url + "/api", b'{"action":"overview"}', headers
                    )
                )

            assert json.load(send(headers)) == {"action": "overview"}
            for override in (
                {"Origin": "https://example.invalid"},
                {"Authorization": "Bearer wrong"},
            ):
                with pytest.raises(urllib.error.HTTPError) as exc:
                    send(dict(headers, **override))
                assert exc.value.code == 403
        finally:
            httpd.shutdown()
            thread.join()


def test_snapshot_footer_and_missing_file(setup):
    from catalog import datasets
    from evidence import inspect_snapshot

    p, s = setup
    meta = inspect_snapshot(p, s["id"])
    panel = next(f for f in meta["files"] if f["name"] == "panel.parquet")
    assert panel["rows"] == s["rows"] and len(panel["sha256"]) == 64
    (Path(s["path"]) / "coverage.parquet").unlink()
    rows, errors = datasets([s["path"]])
    assert not rows and "Incomplete snapshot" in errors[0]


@pytest.mark.skipif(sys.platform != "linux", reason="Midway workers run on Linux")
def test_glm_checkpoint_grid_matches_native(desk, tmp_path, monkeypatch):
    import resume_fit

    from gkx import training
    from gkx.models import spline_basis

    rng = np.random.default_rng(77)
    x = rng.standard_normal((4400, 68)).astype("float32")
    knots, basis = resume_fit.glm_design(x)
    np.testing.assert_array_equal(
        knots, np.quantile(x, (0.25, 0.5, 0.75), axis=0).astype("float32")
    )
    np.testing.assert_array_equal(basis, spline_basis(x, knots))
    xt, xv = x[:190, :14], x[190:320, :14]
    y = rng.standard_normal(320).astype("float32") * 0.025
    args = (
        "GLM",
        xt,
        y[:190],
        xv,
        y[190:],
        [{"penalty": 0.001}, {"penalty": 0.004}],
        (),
        "midway",
        True,
        21,
        "cpu",
    )
    ref, selected, scores = training.fit_best(*args)
    calls = []
    make = resume_fit.glm_design

    def measure(x):
        calls.append(x.shape)
        return make(x)

    monkeypatch.setattr(resume_fit, "glm_design", measure)
    monkeypatch.setattr(training, "fit_best", training.fit_best)
    monkeypatch.setattr(training, "model_artifacts", training.model_artifacts)
    resume_fit.enable(tmp_path / "work")
    result, choice, observed = training.fit_best(*args)
    np.testing.assert_array_equal(result.predict(xv), ref.predict(xv))
    assert choice == selected and observed == scores and calls == [xt.shape]
    training.fit_best(*args)
    assert calls == [xt.shape]
