"""Submit the approved derived-accounting normalization and US-universe audit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--end-year", type=int, default=2024)
    args = parser.parse_args()
    if os.name != "posix":
        raise RuntimeError("Submit this stage from the Midway project directory.")
    logs = ROOT / "_output/data_audit"
    logs.mkdir(parents=True, exist_ok=True)
    command = ["sbatch", "--parsable", f"--chdir={ROOT}", f"--output={logs}/accounting-%j.log",
               str(ROOT / "hpc/prepare_accounting.sbatch"), "--end-year", str(args.end_year)]
    subprocess.run([command[0], "--test-only", *command[1:]], cwd=ROOT, check=True)
    result = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    job = result.stdout.strip().split(";", 1)[0]
    if not job.isdigit():
        raise ValueError(f"Unexpected Slurm response: {result.stdout}")
    log = logs / f"accounting-{job}.log"
    print(f"Submitted accounting preparation job: {job}\nLog: {log}", flush=True)
    if not args.wait:
        return
    previous = None
    while True:
        result = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True)
        if result.returncode and "invalid job id" not in result.stderr.lower():
            raise RuntimeError(result.stderr.strip())
        state = result.stdout.strip() if result.returncode == 0 else ""
        if not state:
            break
        if state != previous:
            print(f"Accounting job {job}: {state}", flush=True)
            previous = state
        time.sleep(15)
    if log.exists():
        print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-250:]))
    reports = sorted((ROOT / "_data/accounting_prepared").glob("*/complete.json"), reverse=True)
    for path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("slurm_job_id") == job and report.get("normalization_complete"):
            print(f"COMPLETED: {path}", flush=True)
            return
    raise SystemExit("Accounting job ended without a completed report. Send the final error lines above.")


if __name__ == "__main__":
    main()
