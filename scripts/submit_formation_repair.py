"""Submit a confirmed immutable formation repair once, or inspect its status."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.artifacts import file_sha256, signature
from gkx.formation_policy import require_formation_approval

REPAIR_FILES = ["scripts/repair_formation_panel.py", "src/gkx/formation_policy.py", "src/gkx/formation_audit.py",
                "src/gkx/panel_build.py", "src/gkx/availability.py", "src/gkx/announcement_features.py",
                "src/gkx/industry_design.py", "src/gkx/accounting_features.py", "src/gkx/panel_primitives.py",
                "src/gkx/splits.py", "hpc/repair_formation_panel.sbatch"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def status(directory, receipt):
    job = receipt["repair_panel_job_id"]
    result = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T|%r"], capture_output=True, text=True)
    if result.returncode and "invalid job id" not in result.stderr.lower():
        raise RuntimeError(result.stderr.strip())
    print(f"Repair job {job}: {result.stdout.strip() or 'not in queue; checking completed report'}", flush=True)
    path = directory/f"repair-{job}.log"
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as stream:
            print("".join(deque(stream, maxlen=18)).strip(), flush=True)
    matches = [(path, read_json(path)) for path in (ROOT/"_data/panel_prepared").glob("*/panel_complete_*.json")
               if str(read_json(path).get("slurm_job_id")) == job]
    if len(matches) > 1:
        raise ValueError("More than one completion report needs review before model submission.")
    if matches:
        path, report = matches[0]
        print(json.dumps({"panel_report": str(path), **{key: report[key] for key in
              ["ready_for_model_fitting", "total_stock_months", "labeled_stock_months", "excluded_formation_stock_months", "existing_realized_returns_preserved"]}}, indent=2), flush=True)
        if report["ready_for_model_fitting"]:
            print(f'NEXT_AFTER_COMPLETION: "$HOME/.venvs/p12/bin/python" scripts/submit_model_pilot.py --panel-job {job}', flush=True)
    elif not result.stdout.strip():
        print("No repaired completion report. Review the error above before any model submission.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-job", required=True)
    parser.add_argument("--status", action="store_true", help="Only inspect an already-submitted repair; never submit.")
    args = parser.parse_args()
    if not args.inputs_job.isdigit():
        parser.error("Pass the numeric failed shared-input job ID.")
    if args.status:
        candidates = [(path.parent, read_json(path)) for path in (ROOT/"_output/formation_repair").glob("*/submitted.json")
                      if read_json(path).get("original_inputs_job_id") == args.inputs_job]
        if len(candidates) != 1:
            raise ValueError("Require exactly one already-submitted repair for this original input job.")
        status(*candidates[0])
        return
    parents = [path.parent for path in (ROOT/"_output/model_scheduling").glob("*/inputs_submitted.json")
               if str(read_json(path).get("job_id")) == args.inputs_job]
    if len(parents) != 1:
        raise ValueError("Require one original model run-set for this input job.")
    parent_run = read_json(parents[0]/"submitted.json")
    spec = read_json(parent_run["run_sets"]["cpu"])
    panel_path = Path(spec["panel_report"])
    panel = read_json(panel_path)
    log = (parents[0]/f"inputs-{args.inputs_job}.log").read_text(encoding="utf-8", errors="replace")
    paths = re.findall(r"FORMATION_AUDIT: passed=\w+; needs_review=\d+; report=(.+)", log)
    if len(paths) != 1:
        raise ValueError("Require one saved formation audit from the specified failed input job.")
    audit_path = Path(paths[0].strip())
    if audit_path.parent.resolve() != (ROOT/"_output/data_audit").resolve():
        raise ValueError("Audit is outside the recorded data-audit directory.")
    cases_path = audit_path.with_name(audit_path.name.replace("formation_audit_", "formation_cases_")).with_suffix(".parquet")
    choices = read_json(ROOT/"config/approved_data_choices.json")
    decision = require_formation_approval(choices, panel["identity_sha256"], audit_path.name)
    if decision["reviewed_input_job_id"] != args.inputs_job:
        raise ValueError("This approval concerns another original input job.")
    plan = {"original_inputs_job_id": args.inputs_job, "parent_panel_report": str(panel_path),
            "parent_panel_report_sha256": file_sha256(panel_path), "audit_report": str(audit_path), "audit_sha256": file_sha256(audit_path),
            "cases_file": str(cases_path), "cases_sha256": file_sha256(cases_path),
            "approval_sha256": file_sha256(ROOT/"config/approved_data_choices.json"),
            "repair_code": {name: file_sha256(ROOT/name) for name in REPAIR_FILES}}
    directory = ROOT/"_output/formation_repair"/signature(plan)[:24]
    if (directory/"submitted.json").is_file():
        print("This exact repair was already submitted; no duplicate job created.", flush=True)
        status(directory, read_json(directory/"submitted.json"))
        return
    if (directory/"started.json").exists():
        raise ValueError("An interrupted submission requires review; no job was resubmitted.")
    directory.mkdir(parents=True, exist_ok=True)
    plan_path = directory/"plan.json"
    if not plan_path.exists():
        with plan_path.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2)
    command = ["sbatch", "--parsable", f"--chdir={ROOT}", f"--output={directory}/repair-%j.log",
               str(ROOT/"hpc/repair_formation_panel.sbatch"), str(plan_path)]
    subprocess.run([command[0], "--test-only", *command[1:]], check=True, cwd=ROOT)
    with (directory/"started.json").open("x", encoding="utf-8") as stream:
        json.dump({"created_utc": datetime.now(timezone.utc).isoformat(), "command": command}, stream, indent=2)
    result = subprocess.run(command, check=True, cwd=ROOT, capture_output=True, text=True)
    job = result.stdout.strip().split(";", 1)[0]
    if not job.isdigit():
        raise ValueError(f"Unexpected submission response: {result.stdout}")
    receipt = {"original_inputs_job_id": args.inputs_job, "repair_panel_job_id": job, "plan": str(plan_path),
               "log": str(directory/f"repair-{job}.log"), "raw_files_changed": False, "old_jobs_cancelled": False}
    with (directory/"submitted.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps(receipt, indent=2), flush=True)
    print(f'CHECK_PROGRESS: "$HOME/.venvs/p12/bin/python" scripts/submit_formation_repair.py --inputs-job {args.inputs_job} --status', flush=True)


if __name__ == "__main__":
    main()
