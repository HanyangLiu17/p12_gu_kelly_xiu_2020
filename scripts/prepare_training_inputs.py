"""Expand a structurally checked original-WRDS panel once for all 13 models."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.training_inputs import PanelSnapshot, build_supervised_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-report", type=Path, required=True)
    args = parser.parse_args()
    panel = PanelSnapshot(args.panel_report)
    path = build_supervised_inputs(panel, ROOT / "_data/training_inputs", lambda message: print(message, flush=True))
    print(f"TRAINING_INPUTS_COMPLETED: {path}", flush=True)


if __name__ == "__main__":
    main()
