"""Run a single direct-allocation stage, on compute nodes only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.artifacts import file_sha256
from gkx.direct_runs import validate_plan
from gkx.slurm_submission import submission_lock, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--kind", choices=["inputs", "cpu", "gpu"], required=True)
    parser.add_argument("--run-set", type=Path)
    parser.add_argument("--case", type=int)
    args = parser.parse_args()
    plan = validate_plan(args.plan, ROOT)
    job = os.environ.get("SLURM_JOB_ID")
    node = socket.gethostname()
    if not job or "login" in node.lower():
        raise RuntimeError("Direct workers require an allocated compute node.")
    expected_python = plan["gpu_python"] if args.kind == "gpu" else plan["cpu_python"]
    if str(Path(sys.executable)) != expected_python:
        raise RuntimeError("Worker is using a different Python environment from its frozen plan.")
    common = {"panel_identity": plan["panel_identity"], "slurm_job_id": job, "hostname": node,
              "kind": args.kind, "created_utc": datetime.now(timezone.utc).isoformat()}
    write_new(args.attempt/"worker_started.json", common)
    try:
        if args.kind == "inputs":
            locks = ROOT/"_output/input_build_locks"
            locks.mkdir(parents=True, exist_ok=True)
            with submission_lock(locks/f"{plan['panel_identity']}.lock"):
                subprocess.run([sys.executable, "-u", str(ROOT/"scripts/prepare_training_inputs.py"),
                                "--panel-report", plan["panel_report"]], cwd=ROOT, check=True)
            report = ROOT/f"_output/training_inputs/job-{job}.json"
        else:
            if args.run_set is None or args.case is None:
                raise ValueError("Model worker requires a run-set and case.")
            from train_annual import run_case
            report = run_case(args.run_set, args.case)
        write_new(args.attempt/"worker_result.json", {**common, "complete": True, "output_report": str(report),
                  "output_report_sha256": file_sha256(report)})
    except Exception as error:
        write_new(args.attempt/"worker_result.json", {**common, "complete": False, "error": f"{type(error).__name__}: {error}"})
        raise


if __name__ == "__main__":
    main()
