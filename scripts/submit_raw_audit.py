"""Check downloaded-source completeness, dry-run Slurm resources, and submit audit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.raw_store import RawStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=1950)
    parser.add_argument("--end-year", type=int, default=2024)
    args = parser.parse_args()
    if os.name != "posix":
        raise RuntimeError("Submit this audit from the Midway project directory.")
    inventory = RawStore(ROOT / "_data/wrds_raw").inventory(args.start_year, args.end_year)
    if not inventory["all_sources_complete"]:
        print(json.dumps(inventory, indent=2))
        raise SystemExit("Raw download is incomplete for the current field specification; finish/resume it first.")
    logs = ROOT / "_output/data_audit"
    logs.mkdir(parents=True, exist_ok=True)
    command = ["sbatch", "--parsable", f"--chdir={ROOT}", f"--output={logs}/slurm-%j.log",
               str(ROOT / "hpc/audit_raw.sbatch"), "--start-year", str(args.start_year),
               "--end-year", str(args.end_year)]
    subprocess.run([command[0], "--test-only", *command[1:]], cwd=ROOT, check=True)
    submitted = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)
    job = submitted.stdout.strip().split(";", 1)[0]
    print(f"Submitted raw-source audit job: {job}")
    print(f"Log: {logs}/slurm-{job}.log")
    print(f"Check progress: squeue -j {job}")


if __name__ == "__main__":
    main()
