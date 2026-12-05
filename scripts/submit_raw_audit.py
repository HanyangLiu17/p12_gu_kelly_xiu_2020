"""Check downloaded-source completeness, dry-run Slurm resources, and submit audit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.raw_store import RawStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=1950)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--wait", action="store_true", help="Wait for the audit and print its compact results.")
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
    print(f"Submitted raw-source audit job: {job}", flush=True)
    print(f"Log: {logs}/slurm-{job}.log", flush=True)
    print(f"Check progress: squeue -j {job}", flush=True)
    if args.wait:
        previous = None
        while True:
            queued = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"],
                                    capture_output=True, text=True)
            if queued.returncode and "invalid job id" not in queued.stderr.lower():
                raise RuntimeError(f"Cannot query Slurm job: {queued.stderr.strip()}")
            state = queued.stdout.strip() if queued.returncode == 0 else ""
            if not state:
                break
            if state != previous:
                print(f"Audit job {job}: {state}", flush=True)
                previous = state
            time.sleep(15)
        for path in sorted(logs.glob("raw_audit_*.json"), reverse=True):
            report = json.loads(path.read_text(encoding="utf-8"))
            if report.get("slurm_job_id") != job:
                continue
            compact = {key: report.get(key) for key in ["raw_download_complete", "source_keys_unique",
                       "fiscal_periods_unique", "ready_for_accounting_formulas", "diagnostics"]}
            compact["sic2_codes"] = {
                key: ",".join(map(str, codes))
                for key, codes in report.get("sic2_from_effective_listed_name_intervals", {}).items()}
            compact["report_path"] = str(path)
            print(json.dumps(compact, indent=2))
            return
        log = logs / f"slurm-{job}.log"
        if log.exists():
            print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]))
        raise SystemExit("Audit ended without a completed report; inspect the printed job log.")


if __name__ == "__main__":
    main()
