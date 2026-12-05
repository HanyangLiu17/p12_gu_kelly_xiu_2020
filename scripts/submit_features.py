"""Submit a reviewed offline market/panel build, with an optional progress wait."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["market", "panel"])
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--first-year", type=int, default=1957)
    parser.add_argument("--last-year", type=int, default=2024)
    parser.add_argument("--accounting-directory", type=Path)
    parser.add_argument("--market-report", type=Path)
    parser.add_argument("--market-job-id")
    parser.add_argument("--after-job")
    parser.add_argument("--public-directory", type=Path)
    parser.add_argument("--currency-policy", choices=["usd_statements_only"])
    args = parser.parse_args()
    if os.name != "posix":
        raise RuntimeError("Submit from the Midway project directory.")
    if args.stage == "market":
        arguments = ["--first-year", str(args.first_year), "--last-year", str(args.last_year)]
    else:
        arguments = []
        for flag in ["accounting_directory", "public_directory", "currency_policy"]:
            value = getattr(args, flag)
            if value is None:
                parser.error(f"panel requires --{flag.replace('_', '-')}; no policy or input is chosen implicitly")
            arguments.extend(["--"+flag.replace("_", "-"), str(value)])
        if bool(args.market_report) == bool(args.market_job_id):
            parser.error("panel requires exactly one of --market-report and --market-job-id")
        arguments.extend(["--market-report", str(args.market_report)] if args.market_report else
                         ["--market-job-id", str(args.market_job_id)])
    logs = ROOT / "_output/data_audit"
    logs.mkdir(parents=True, exist_ok=True)
    command = ["sbatch", "--parsable", f"--chdir={ROOT}", f"--output={logs}/{args.stage}-%j.log",
               str(ROOT / f"hpc/build_{args.stage}.sbatch"), *arguments]
    if args.after_job:
        if not args.after_job.isdigit():
            parser.error("--after-job must be a numeric Slurm job ID")
        command.insert(2, f"--dependency=afterok:{args.after_job}")
    subprocess.run([command[0], "--test-only", *command[1:]], cwd=ROOT, check=True)
    result = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    job = result.stdout.strip().split(";", 1)[0]
    if not job.isdigit():
        raise ValueError(f"Unexpected Slurm response: {result.stdout}")
    log = logs / f"{args.stage}-{job}.log"
    print(f"Submitted {args.stage} build: {job}\nLog: {log}", flush=True)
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
            print(f"{args.stage} build {job}: {state}", flush=True)
            previous = state
        time.sleep(15)
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    print("\n".join(text.splitlines()[-100:]), flush=True)
    accounting = subprocess.run(["sacct", "-n", "-P", "-j", job, "--format=JobID,State,ExitCode,MaxRSS"],
                                capture_output=True, text=True)
    print(accounting.stdout.strip(), flush=True)
    marker = "MARKET_COMPLETED:" if args.stage == "market" else "PANEL_REPORT:"
    success = marker in text and (args.stage != "panel" or '"ready_for_model_fitting": true' in text)
    if not success:
        raise SystemExit("Build ended without the expected completed-stage marker; send the final error lines above.")


if __name__ == "__main__":
    main()
