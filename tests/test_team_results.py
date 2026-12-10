"""Keep the two calendars and heterogeneous source populations explicit."""

import sys
from pathlib import Path

import pandas as pd

TEAM = Path(__file__).resolve().parents[1] / "scripts/team"
sys.path.insert(0, str(TEAM))
from collect import load_status, table1


def test_status_distinguishes_queue_and_archive(tmp_path):
    p = tmp_path / "console.txt"
    p.write_text(
        "Last poll: 2026-12-10T02:55:42-06:00\n  2001: 2/13  OLS, GBRT\n2001/GLM 123 caslake PENDING (Priority)\n2006/NN4 BLOCKED FAILED exit=1:0; see logs/x-456.log\n"
    )
    s, when = load_status(p)
    assert len(s) == 4 and when.endswith("-06:00")
    assert s[2001, "GBRT"]["ledger"] == "DONE" and s[2001, "GLM"]["ledger"] == "PENDING"
    assert s[2006, "NN4"]["job"] == "456"
    wide = pd.DataFrame(
        {"universe": ["All", "Bottom 1,000"], "ENet": [0.12, float("nan")]}
    )
    t = table1(wide).set_index("universe")
    assert t.at["all", "jerry_r2_pct"] == 0.12 and pd.isna(
        t.at["bottom_1000", "jerry_r2_pct"]
    )


def test_progress_rate_is_specific_to_current_stage(tmp_path):
    from campaign import tail

    p = tmp_path / "slurm.log"
    p.write_text(
        "2026-12-10T02:12:00-06:00 GBRT path 1/2: 25/250 trees\n"
        "2026-12-10T02:12:30-06:00 GBRT path 1/2: 30/250 trees\n"
    )
    assert "600 trees/h | stage ETA 22.0 min" in tail(p)
    with p.open("a") as f:
        f.write("2026-12-10T02:12:55-06:00 GBRT path 2/2: 5/250 trees\n")
    assert "ETA" not in tail(p)


def test_supervisor_expands_only_after_pilot_and_skips_active():
    from supervise import filters

    def row(m, y, d="refit", src="campaign"):
        return {"model": m, "year": y, "decision": d, "source": src}

    rows = [
        row("GLM", 2024),
        row("GLM", 2025),
        row("GLM", 2016, "in_flight"),
        row("ENet", 1995),
        row("ENet", 2001),
        row("NN5", 1994),
    ]
    flags = {f[1]: f[3:] for f in filters(rows, False)}
    assert flags == {"GLM": ["2025"], "ENet": ["1995"], "NN5": ["1994"]}
    rows[1] = row("GLM", 2025, "accept", "repair")
    rows[3] = row("ENet", 1995, "accept", "campaign")
    rows.extend([row("GLM", 2021), row("ENet", 2002)])
    flags = {f[1]: f[3:] for f in filters(rows, False)}
    assert flags["GLM"] == ["2024", "2021"] and flags["ENet"] == ["2001"]


def test_joint_chartbook_has_readme_and_existing_table_paths(tmp_path):
    import tomllib

    from catalogue import write_catalogue

    for owner in ("jerry", "ivonne"):
        folder = tmp_path / owner / "original"
        folder.mkdir(parents=True)
        (folder / "table_01.csv").write_text("model,r2\nOLS,0.2\n")
    (tmp_path / "comparison").mkdir()
    write_catalogue(tmp_path)
    config = tomllib.loads((tmp_path / "chartbook.toml").read_text())
    assert (tmp_path / "README.md").is_file() and (tmp_path / "index.html").is_file()
    assert {entry["path"] for entry in config["dataframes"].values()} == {
        "jerry/original/table_01.csv",
        "ivonne/original/table_01.csv",
    }
