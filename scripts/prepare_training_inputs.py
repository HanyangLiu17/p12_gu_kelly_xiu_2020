"""Expand a structurally checked original-WRDS panel once for all 13 models."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.training_inputs import PanelSnapshot, build_supervised_inputs
from gkx.formation_audit import validate_formation_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--panel-report", type=Path)
    source.add_argument("--panel-job")
    args = parser.parse_args()
    if args.panel_job:
        matches = []
        for candidate in (ROOT / "_data/panel_prepared").glob("*/panel_complete_*.json"):
            value = json.loads(candidate.read_text(encoding="utf-8"))
            if str(value.get("slurm_job_id")) == args.panel_job and value.get("ready_for_model_fitting"):
                matches.append(candidate)
        if len(matches) != 1:
            raise ValueError(f"Expected one ready panel report for job {args.panel_job}; found {len(matches)}.")
        args.panel_report = matches[0]
    panel = PanelSnapshot(args.panel_report)
    formation_audit = validate_formation_history(panel, ROOT)
    path = build_supervised_inputs(panel, ROOT / "_data/training_inputs", lambda message: print(message, flush=True))
    if os.environ.get("SLURM_JOB_ID"):
        stage = ROOT / "_output/training_inputs"
        stage.mkdir(parents=True, exist_ok=True)
        receipt = stage / f"job-{os.environ['SLURM_JOB_ID']}.json"
        with receipt.open("x", encoding="utf-8") as stream:
            json.dump({"complete": True, "inputs_report": str(path), "panel_report": str(args.panel_report),
                       "formation_audit": str(formation_audit)}, stream, indent=2)
    print(f"TRAINING_INPUTS_COMPLETED: {path}", flush=True)


if __name__ == "__main__":
    main()
