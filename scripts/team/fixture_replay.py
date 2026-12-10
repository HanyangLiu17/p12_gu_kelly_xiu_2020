"""Replay every fitted model in the offline course fixture."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from campaign import atomic, read, sha
from verify_fit import replay

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "replications/jerry/src"))
from gkx.data import snapshot_path
from gkx.models import MODEL_NAMES


def verify(root):
    exp = root / "_output/debug/midway"
    summary = read(exp / "exhibits/manifest.json")
    snapshot = snapshot_path(root / "_data", True, 32800)
    panel = snapshot / "panel.parquet"
    if (
        not summary["fixture"]
        or set(summary["models"]) != set(MODEL_NAMES)
        or sha(panel) != summary["snapshot_sha256"]["panel.parquet"]
    ):
        raise ValueError("Fixture configuration, panel or model universe changed")
    checks = {}
    for year in summary["years"]:
        folder = exp / "years" / str(year)
        marker = read(folder / "complete.json")
        if marker["signature"] != summary["signature"] or set(marker["models"]) != set(
            MODEL_NAMES
        ):
            raise ValueError(f"Incomplete fixture model directory for {year}")
        test = pd.read_parquet(
            panel,
            filters=[
                ("target_date", ">=", pd.Timestamp(year, 1, 1)),
                ("target_date", "<", pd.Timestamp(year + 1, 1, 1)),
            ],
        )
        for model in MODEL_NAMES:
            checks[f"{year}/{model}"] = replay(
                folder / model, test, year, model, summary["profile"], historical=False
            )
    atomic(
        exp / "fixture_replay.json",
        dict(signature=summary["signature"], fixture=True, models=checks),
    )
    print(f"Verified {len(checks)} saved fixture checkpoints", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    verify(p.parse_args().root.resolve())
