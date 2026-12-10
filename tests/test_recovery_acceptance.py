"""Exercise failures that could otherwise label a partial study as complete."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "scripts/team"),
    str(ROOT / "replications/jerry/acceleration"),
]
from campaign import FILES, atomic, certified_candidate, read, size_time, tail
from native import library, spline
from supervise import filters, report_phase


def test_precision_dispatch_matches_reference_with_double_knots(tmp_path):
    from native import qualify_spline

    def basis(x, knots):
        terms = np.empty((len(x), x.shape[1], 4), dtype=np.float32)
        terms[:, :, 0] = x
        for i, knot in enumerate(knots, 1):
            terms[:, :, i] = np.maximum(x - knot, 0) ** 2 - np.maximum(-knot, 0) ** 2
        return terms.reshape(len(x), -1)

    x = np.random.default_rng(32800).normal(size=(128, 32)).astype("f4")
    knots = np.quantile(x, [0.25, 0.5, 0.75], axis=0)
    assert not np.array_equal(basis(x, knots), basis(x, knots.astype("f4")))
    assert np.array_equal(spline(x, knots, basis, object()), basis(x, knots))
    lib = library(tmp_path)
    if lib is not None:
        assert np.array_equal(
            spline(x, knots.astype("f4"), basis, lib), basis(x, knots.astype("f4"))
        )
        _, timing = qualify_spline(x, basis, lib)
        assert timing["identical"] and all(
            t > 0 for t in timing["median_seconds"].values()
        )


def test_certificate_progress_and_external_pilot(tmp_path):
    candidate = {
        "optimizer": {"converged": True, "kkt_tolerance": 1e-7, "kkt_residual": 1e-8}
    }
    assert certified_candidate(candidate)
    candidate["optimizer"]["kkt_residual"] = float("nan")
    assert not certified_candidate(candidate)
    assert not certified_candidate({"optimizer": {"converged": True}})
    p = tmp_path / "worker.log"
    p.write_text(
        "penalty=0.1 steps=20/6000 active=2/100 preceding_full_KKT=0.02 elapsed_s=45\n"
        "penalty=0.1 steps=50/6000 active=5/100 preceding_full_KKT=0.01 elapsed_s=105\n"
    )
    assert "30.0 solver steps/min" in tail(p) and "ETA" not in tail(p)
    rows = [
        dict(model="ENet", year=y, decision="refit", source="campaign")
        for y in (1995, 2023)
    ]
    assert list(filters(rows, False, {(1995, "ENet")})) == [
        ["--models", "ENet", "--years", "2023"]
    ]


def test_report_waits_for_matching_complete_grid(tmp_path, monkeypatch):
    run, dest = tmp_path / "run", tmp_path / "repairs"
    fit = run / "1987/OLS"
    fit.mkdir(parents=True)
    for filename in FILES:
        (fit / filename).write_text("fixture")
    atomic(run / "ready.json", {"signature": "this-campaign", "report_end": "2025-12"})
    rows = [dict(year=1987, model="OLS", source="campaign", path=str(fit))]
    final, team = dest / "reports/current/final", dest / "reports/current/team-final"
    generation = hashlib.sha256(
        json.dumps([[1987, "OLS", "campaign", size_time(fit)]], sort_keys=True).encode()
    ).hexdigest()
    atomic(
        dest / "report-submission.json",
        dict(
            name="test",
            output=str(final),
            team_output=str(team),
            job="123",
            generation=generation,
        ),
    )
    monkeypatch.setattr(
        "supervise.subprocess.run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="123|RUNNING|"),
    )
    assert not report_phase(run, dest, rows)
    atomic(
        final / "manifest.json",
        dict(
            signature=generation,
            source_signature="this-campaign",
            model_years=1,
            report_end="2025-12",
        ),
    )
    atomic(
        team / "manifest.json",
        {"jerry": {"signature": generation}, "ivonne": {"sample": "Historical sample"}},
    )
    for folder in [final, team / "jerry", team / "ivonne"]:
        for period in ["original", "update"]:
            for n in [1, 3, 4, 5, 7, 8]:
                p = folder / period / f"table_{n:02}.csv"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("model,r2\nOLS,0.1\n")
    assert not report_phase(run, dest, rows)
    (team / "comparison").mkdir()
    for path in ["index.html", "chartbook.toml", "comparison/table_01_comparison.csv"]:
        (team / path).write_text("results")
    assert not report_phase(run, dest, rows)
    for folder in [final, team / "jerry", team / "ivonne"]:
        for period in ["original", "update"]:
            for n in (4, 5, 9):
                (folder / period / f"figure_{n:02}.png").write_bytes(
                    b"\x89PNG\r\n\x1a\n"
                )
            if folder != team / "ivonne":
                (folder / period / "report.pdf").write_bytes(b"%PDF-1.4")
    assert report_phase(run, dest, rows)
    assert read(dest / "report-verified.json")["signature"] == generation
    assert (dest / "team-final").resolve() == team
    (fit / FILES[0]).write_text("changed size and input")
    assert not report_phase(run, dest, rows)


def test_report_timeout_retries_but_running_and_ambiguous_receipts_hold(
    tmp_path, monkeypatch
):
    fit = tmp_path / "fit"
    fit.mkdir()
    for name in FILES:
        (fit / name).write_text("test")
    rows = [dict(year=1987, model="OLS", source="campaign", path=str(fit))]
    calls = []

    def slurm(argv, **kwargs):
        calls.append(argv[0])
        if argv[0] == "sacct":
            return SimpleNamespace(stdout="123|TIMEOUT|", returncode=0)
        return SimpleNamespace(stdout="124", stderr="", returncode=0)

    monkeypatch.setattr("supervise.subprocess.run", slurm)
    atomic(
        tmp_path / "report-submission.json",
        dict(name="first", output=str(tmp_path / "absent"), job="123"),
    )
    assert not report_phase(tmp_path, tmp_path, rows)
    assert calls == ["sacct", "sbatch"]
    assert read(tmp_path / "report-submission.json")["job"] == "124"
    assert not report_phase(tmp_path, tmp_path, rows)
    assert calls == ["sacct", "sbatch", "sacct"]


def test_ridge_matches_direct_penalized_least_squares():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "ridge_comparison", ROOT / "extension/jerry_ridge/compare.py"
    )
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    rng = np.random.default_rng(32800)
    x = rng.normal(size=(40, 5))
    x[:, 4] = x[:, 2]
    y = rng.normal(size=40) + 7
    xc, yc = x - x.mean(0), y - y.mean()
    beta, intercept = ext.ridge_path(xc.T @ xc, xc.T @ yc, x.mean(0), y.mean(), len(y))
    for i, lam in enumerate(ext.PENALTIES):
        expected = np.linalg.solve(
            xc.T @ xc + len(y) * lam * np.eye(x.shape[1]), xc.T @ yc
        )
        np.testing.assert_allclose(beta[:, i], expected, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            x @ beta[:, i] + intercept[i], yc.mean() + y.mean() + xc @ expected
        )


class _ConstantDesign:
    width = 1
    characteristics = ("size",)
    macros = industries = ()

    def matrix(self, frame):
        return np.ones((len(frame), 1))


class _ConstantFit:
    def predict(self, x):
        return np.zeros(len(x))


def test_ols_empty_importance_survives_checkpoint_replay(tmp_path):
    import pickle
    import pandas as pd
    from verify_fit import replay

    dates = pd.to_datetime(["2003-01-31", "2003-02-28"])
    panel = pd.DataFrame(
        {"target_date": dates, "permno": [1, 1], "excess_return": [0.1, -0.2]}
    )
    for model in ("OLS", "OLS-3"):
        meta = dict(
            year=2003,
            model=model,
            profile="midway",
            debug=False,
            train_months=["1990-01", "1999-12"],
            validation_months=["2000-01", "2002-12"],
            test_months=["2003-01", "2003-02"],
            train_rows=10,
            validation_rows=4,
            test_rows=2,
            features=1,
            characteristics=["size"],
            macros=[],
            sic2=[],
            validation_scores=[{"params": {}, "validation_mse": 0.01}],
            selected={},
        )
        atomic(tmp_path / "fit.json", meta)
        (tmp_path / "checkpoint.pkl").write_bytes(
            pickle.dumps((_ConstantDesign(), _ConstantFit(), meta))
        )
        pd.DataFrame(
            {"date": dates, "permno": [1, 1], "model": model, "prediction": 0.0}
        ).to_csv(tmp_path / "predictions.csv", index=False)
        (tmp_path / "importance.csv").write_text("year,model,kind,variable,delta_r2\n")
        assert replay(tmp_path, panel, 2003, model, "midway")["rows"] == 2
