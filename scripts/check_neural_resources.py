"""Inspect the current environment and dry-run GPU allocation; no training job."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_version = None
    result = subprocess.run(["sbatch", "--test-only", "--account=finm32800", "--partition=gpu",
                             "--gres=gpu:1", "--cpus-per-task=4", "--mem=32G", "--time=00:10:00",
                             "--wrap=/bin/true"], cwd=ROOT, capture_output=True, text=True)
    report = {"python": sys.version.split()[0], "python_executable": sys.executable,
              "torch_version": torch_version, "gpu_dry_run_ok": result.returncode == 0,
              "gpu_dry_run_output": (result.stdout+result.stderr).strip(), "training_submitted": False}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
