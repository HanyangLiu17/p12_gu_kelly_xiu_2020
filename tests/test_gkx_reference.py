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
from gkx_release import V4_REF, release_manifest, restore_handoff

ROOT = Path(__file__).resolve().parents[1]
PUBLICATION = ROOT / "publication/p12"


def test_final_workbook_uses_the_reviewed_edition_date(tmp_path):
    from datetime import UTC, datetime

    from openpyxl import load_workbook

    from gkx_release import V4_EPOCH
    from gkx_review import write_replication_workbook

    first, second = tmp_path / "first.xlsx", tmp_path / "second.xlsx"
    write_replication_workbook(PUBLICATION, first)
    write_replication_workbook(PUBLICATION, second)
    assert first.read_bytes() == second.read_bytes()
    book = load_workbook(first, read_only=True)
    try:
        assert len(book.sheetnames) == 12
        edition = datetime.fromtimestamp(V4_EPOCH, UTC).replace(tzinfo=None)
        assert book.properties.created == book.properties.modified == edition
    finally:
        book.close()


def test_reviewed_numbers_and_tamper_detection(tmp_path):
    audit = audit_release(PUBLICATION)
    for period in ("original", "update"):
        assert audit[period]["checks_using_archived_observation"] == []
        assert audit[period]["calendar_source"] == "forecast_counts.csv"
        assert audit[period]["calendar_gaps"] == 0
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


def test_v4_handoff_and_unscored_exhibits_are_pinned(tmp_path):
    public = tmp_path / "public"
    shutil.copytree(PUBLICATION, public)
    handoff = tmp_path / "handoff"
    pin = restore_handoff(public, handoff)
    release = release_manifest(public)
    assert pin["source_ref"] == V4_REF
    assert len(release["publication_sha256"]) == 37
    assert sorted(
        p.relative_to(handoff).as_posix() for p in handoff.rglob("*.csv")
    ) == sorted(name for name in pin["input_sha256"] if name.endswith(".csv"))
    native = json.loads((handoff / "run_summary.json").read_bytes())
    assert (
        native["periods"]
        == json.loads((public / "run_summary.json").read_bytes())["periods"]
    )
    assert (
        native["forecast_inputs"]["model_sha256"]
        == json.loads(
            (public / "transaction_cost_inputs/handoff_audit.json").read_bytes()
        )["forecast_inputs"]["model_sha256"]
    )
    # Update Table 3 has no independent paper target to detect drift.
    with (public / "update/table_03.csv").open("a", encoding="utf-8") as out:
        out.write("\n")
    with pytest.raises(ValueError, match="update/table_03.csv"):
        restore_handoff(public, handoff)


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
