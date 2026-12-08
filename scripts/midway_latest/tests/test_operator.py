"""Operator regressions for existing campaigns and part-written legacy years."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import common
import controller
import legacy_staging as legacy
import pytest


def test_archive_staged_keeps_files_after_cleanup(tmp_path, capsys):
    years = tmp_path / "years"
    model = years / ".1987-first/1987/RF"
    model.mkdir(parents=True)
    for name in legacy.MODEL_FILES:
        (model / name).write_text("test")
    (model / "fit.json").write_text(json.dumps({"year": 1987, "model": "RF"}))
    partial = model.with_name("GBRT")
    partial.mkdir()
    (partial / "predictions.csv").write_text("still writing")
    archive = tmp_path / "saved"
    assert legacy.inspect_staging(years, archive) == (1, 1)
    saved = archive / "1987-first/1987/RF"
    assert all((saved / name).samefile(model / name) for name in legacy.MODEL_FILES)
    assert not (saved.parent / "GBRT").exists()
    assert legacy.inspect_staging(years, archive) == (1, 1)
    assert "0 saved, 1 already present" in capsys.readouterr().out
    # A different attempt with the same name must not replace the retained files.
    (model / "predictions.csv").unlink()
    (model / "predictions.csv").write_text("replacement")
    with pytest.raises(ValueError, match="collision"):
        legacy.inspect_staging(years, archive)
    shutil.rmtree(years)
    assert (saved / "predictions.csv").read_text() == "test"


def test_log_resolves_only_an_actual_job(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, "RUN", tmp_path)
    with pytest.raises(ValueError, match="No task ledger"):
        controller.log_path("1987/RF")
    task = {"state": "WAIT", "attempts": []}
    ledger = {"tasks": {"1987/RF": task}}
    common.save(tmp_path / "ledger.json", ledger)
    with pytest.raises(ValueError, match="No task report"):
        controller.log_path("report")
    with pytest.raises(ValueError, match="no assigned Slurm ID"):
        controller.log_path("1987/RF")
    task["attempts"] = [
        {"token": "first", "job": "124"},
        {"token": "second", "job": None},
    ]
    common.save(tmp_path / "ledger.json", ledger)
    with pytest.raises(ValueError, match="no assigned Slurm ID"):
        controller.log_path("1987/RF")
    task["attempts"][-1]["job"] = "234"
    common.save(tmp_path / "ledger.json", ledger)
    assert controller.log_path("1987/RF") == tmp_path / "logs/second-234.log"


def test_launcher_help_and_frozen_status(tmp_path):
    launcher = Path(__file__).resolve().parents[1] / "gkx.sh"
    run = tmp_path / "run with spaces"
    env = dict(
        os.environ, GKX_ROOT=str(tmp_path), GKX_RUN=str(run), GKX_PYTHON="/missing"
    )

    def call(*args):
        return subprocess.run(
            ["bash", launcher, *args], env=env, capture_output=True, text=True
        )

    assert "Usage:" in call("--help").stdout
    assert call("result", "1987").returncode == 2
    assert not run.exists()
    (run / "ops").mkdir(parents=True)
    (run / "python.path").write_text(sys.executable + "\n")
    (run / "ops/controller.py").write_text("print('frozen controller')\n")
    assert call().stdout.strip() == "frozen controller"
    res = call("log", "prepare")
    assert res.returncode != 0 and "No task ledger" in res.stderr
