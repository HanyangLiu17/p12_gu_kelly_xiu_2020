"""Exercise the public grading inputs, independent comparison and local access settings."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from gkx_reference import audit_release, comparison

ROOT = Path(__file__).resolve().parents[1]
PUBLICATION = ROOT / "publication/p12"


def test_reviewed_numbers_and_tamper_detection(tmp_path):
    audit = audit_release(PUBLICATION)
    for period in ("original", "update"):
        assert audit[period]["checks_using_archived_observation"] == [
            "Return calendar gaps"
        ]
        assert (
            sum(audit[period]["status_counts"].values())
            == audit[period]["checks_recomputed_from_exhibits"] + 1
        )
    candidate = tmp_path / "release"
    shutil.copytree(PUBLICATION, candidate)
    file = candidate / "update/table_01.csv"
    table = pd.read_csv(file)
    row = table.universe.eq("all") & table.model.eq("OLS")
    table.loc[row, "r2_oos_pct"] += 1
    table.to_csv(file, index=False)
    with pytest.raises(ValueError, match="update"):
        audit_release(candidate)
    output = tmp_path / "delta.csv"
    comparison(PUBLICATION, candidate, output)
    delta = pd.read_csv(output)
    changed = delta.loc[delta.difference.abs() > 1e-10]
    assert len(changed) == 1
    assert changed.iloc[0][["period", "model", "metric"]].tolist() == [
        "update",
        "OLS",
        "r2_oos_pct",
    ]
    assert changed.difference.iloc[0] == pytest.approx(1)


def test_env_template_with_blank_fields_and_fixed_analysis_dates(tmp_path):
    (tmp_path / "src").mkdir()
    shutil.copy(ROOT / "src/settings.py", tmp_path / "src/settings.py")
    (tmp_path / ".env").write_text(
        (ROOT / ".env.example").read_text() + "\nEND_DATE=1900-01-01\n"
    )
    env = dict(os.environ, PYTHONPATH=str(tmp_path / "src"))
    for key in ("DATA_DIR", "WRDS_USERNAME", "WRDS_PASSWORD", "PGPASSFILE"):
        env.pop(key, None)
    code = (
        "import json; from settings import config; "
        'print(json.dumps([str(config("DATA_DIR")), config("WRDS_USERNAME"), config("PGPASSFILE"), '
        'str(config("END_DATE").date()), config("UNDECLARED_OPTIONAL")]))'
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == [
        str(tmp_path / "_data"),
        "",
        "",
        "2025-12-31",
        None,
    ]


def test_midway_alias_and_private_env(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/team"))
    import sync_midway

    local = tmp_path / ".env"
    local.write_text(
        'MIDWAY_SSH="class-cluster"\nMIDWAY_RUN=/project/group/jerry/run\n'
    )
    monkeypatch.delenv("MIDWAY_RUN", raising=False)
    monkeypatch.setenv("MIDWAY_SSH", "teacher@host")
    values = sync_midway.login_settings(local)
    assert values == {
        "MIDWAY_SSH": "teacher@host",
        "MIDWAY_RUN": "/project/group/jerry/run",
    }
    cfg = {"base": "/project/group/{user}", "run": "{base}/campaign"}
    assert (
        sync_midway.campaign_path("teacher@host", cfg)
        == "/project/group/teacher/campaign"
    )

    def ssh(args, **kwargs):
        assert args == ["ssh", "-G", "--", "class-cluster"]
        return subprocess.CompletedProcess(args, 0, stdout="user teacher\n")

    monkeypatch.setattr(sync_midway.subprocess, "run", ssh)
    assert (
        sync_midway.campaign_path("class-cluster", cfg)
        == "/project/group/teacher/campaign"
    )
