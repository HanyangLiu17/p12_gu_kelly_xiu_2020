"""Submit the explicitly approved panel build after an identified market job."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def unique_report(paths, predicate, label):
    matches = []
    for path in paths:
        value = json.loads(path.read_text(encoding="utf-8"))
        if predicate(value):
            matches.append((path, value))
    if len(matches) != 1:
        raise ValueError(f"Expected one {label}; found {len(matches)}. No input chosen implicitly.")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accounting-job", required=True)
    parser.add_argument("--market-job", required=True)
    args = parser.parse_args()
    if not args.accounting_job.isdigit() or not args.market_job.isdigit():
        parser.error("Use numeric Slurm job IDs")
    choices = json.loads((ROOT / "config/approved_data_choices.json").read_text(encoding="utf-8"))
    accounting_path, _ = unique_report((ROOT / "_data/accounting_prepared").glob("*/complete.json"),
        lambda r: str(r.get("slurm_job_id")) == args.accounting_job and r.get("normalization_complete"),
        "completed accounting report for the specified job")

    def matching_public(report):
        return (report.get("start_month") == choices["public_start_month"]
                and report.get("end_month") == choices["public_end_month"]
                and all(report.get("sources", {}).get(name, {}).get("sha256") == value
                        for name, value in choices["public_sources_sha256"].items()))

    public_path, _ = unique_report((ROOT / "_data/public").glob("prepared*/complete.json"), matching_public,
                                  "approved public snapshot")
    market_paths = []
    for path in (ROOT / "_data/market_prepared").glob("*/market_complete_*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        if str(value.get("slurm_job_id")) == args.market_job and value.get("market_complete"):
            market_paths.append(path)
    if len(market_paths) > 1:
        raise ValueError("Multiple completed market reports require review.")
    command = [sys.executable, str(ROOT / "scripts/submit_features.py"), "panel",
               "--accounting-directory", str(accounting_path.parent), "--public-directory", str(public_path.parent),
               "--currency-policy", choices["currency_policy"]]
    if market_paths:
        command.extend(["--market-report", str(market_paths[0])])
    else:
        queued = subprocess.run(["squeue", "-h", "-j", args.market_job, "-o", "%T"], capture_output=True, text=True)
        if queued.returncode or not queued.stdout.strip():
            log = ROOT / f"_output/data_audit/market-{args.market_job}.log"
            if log.exists():
                print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]), flush=True)
            raise RuntimeError("The market job is not queued and has no completed report. Review its log before submitting a dependent job.")
        print(f"Market job {args.market_job}: {queued.stdout.strip()}", flush=True)
        log = ROOT / f"_output/data_audit/market-{args.market_job}.log"
        if log.exists():
            print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]), flush=True)
        command.extend(["--market-job-id", args.market_job, "--after-job", args.market_job])
    print(f"Approved accounting: {accounting_path.parent}", flush=True)
    print(f"Approved public snapshot: {public_path.parent}", flush=True)
    print("Industry vocabulary will be checked on target months 1957-03 through 1974-12; 74 codes required.", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
