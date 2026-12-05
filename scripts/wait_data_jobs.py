"""Wait for existing market/panel jobs and print their results; never submit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-job", required=True)
    parser.add_argument("--panel-job", required=True)
    parser.add_argument("--once", action="store_true", help="Print one progress snapshot without waiting.")
    args = parser.parse_args()
    jobs = {"market": args.market_job, "panel": args.panel_job}
    if not all(job.isdigit() for job in jobs.values()):
        parser.error("Use numeric Slurm job IDs")
    previous = {}
    while True:
        active = False
        for stage, job in jobs.items():
            result = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T|%R"], capture_output=True, text=True)
            if result.returncode and "invalid job id" not in result.stderr.lower():
                raise RuntimeError(result.stderr.strip())
            state = result.stdout.strip() if result.returncode == 0 else ""
            active |= bool(state)
            if state != previous.get(stage):
                print(f"{stage} {job}: {state or 'LEFT QUEUE; checking saved result'}", flush=True)
                previous[stage] = state
                path = ROOT / f"_output/data_audit/{stage}-{job}.log"
                if path.exists():
                    print("\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]), flush=True)
            if "DependencyNeverSatisfied" in state:
                raise SystemExit("The upstream market job did not succeed; do not resubmit. Send its final error lines.")
            if stage == "market" and not state:
                reports = (ROOT / "_data/market_prepared").glob("*/market_complete_*.json")
                complete = any(str(value.get("slurm_job_id")) == job and value.get("market_complete")
                               for value in (json.loads(path.read_text(encoding="utf-8")) for path in reports))
                if not complete:
                    path = ROOT / f"_output/data_audit/market-{job}.log"
                    if path.exists():
                        print("\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-65:]), flush=True)
                    raise SystemExit("Market job ended without a completed report; send the error above. No jobs were resubmitted or cancelled.")
        if not active:
            break
        if args.once:
            return
        time.sleep(15)
    for stage, job in jobs.items():
        path = ROOT / f"_output/data_audit/{stage}-{job}.log"
        if path.exists():
            print(f"--- {stage} job log ---\n"+"\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-135:]))
    paths = []
    for path in (ROOT / "_data/panel_prepared").glob("*/panel_complete_*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        if str(value.get("slurm_job_id")) == args.panel_job:
            paths.append((path, value))
    if len(paths) != 1:
        raise SystemExit("No unique completed panel report. Send the final error lines above.")
    path, report = paths[0]
    keys = ["panel_complete", "ready_for_model_fitting", "total_stock_months", "labeled_stock_months",
            "never_observed_characteristics", "first_target_month", "last_target_month"]
    print(json.dumps({**{key: report.get(key) for key in keys}, "industry_count": report["industry_codebook"]["industry_count"],
                      "feature_count": report["industry_codebook"]["feature_count"], "report_path": str(path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
