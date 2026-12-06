"""Print one concise snapshot of already-submitted models, without submitting."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.model_status import read_progress


def tail(path, count):
    if path and Path(path).is_file():
        with Path(path).open(encoding="utf-8", errors="replace") as stream:
            return "\n".join(deque(stream, maxlen=count)).strip()
    return ""


def queue(job):
    value = subprocess.run(["squeue", "--array", "-h", "-j", job, "-o", "%i|%T|%r"],
                           capture_output=True, text=True, timeout=30)
    if value.returncode and "invalid job id" not in value.stderr.lower():
        raise RuntimeError(value.stderr.strip())
    rows = [line.split("|", 2) for line in value.stdout.splitlines() if line.strip()]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-job", required=True)
    args = parser.parse_args()
    if not args.inputs_job.isdigit():
        parser.error("Use the numeric inputs_job_id printed by the submission helper.")
    progress = read_progress(ROOT, args.inputs_job)
    print(f"Run-set: {progress['directory']}")
    print(f"Submission receipt complete: {progress['submission_complete']}")
    if not progress["submission_complete"]:
        print("Submission is partial; inspect the scheduling receipts before retrying.")
    print("Scope: "+("full first year (1987)" if progress["pilot_only"] else "full historical sample"))
    print(f"Matching completed model receipts: {progress['completed_cases']}/{progress['total_cases']}")
    print(f"Shared inputs completed: {progress['inputs_complete']}")
    if progress["formation_audit"]:
        print(f"Formation audit: {progress['formation_audit']}")
    print(f"GPU verification receipt present: {progress['gpu_verified_receipt_present']}; job {progress['gpu_probe_job_id']}")
    jobs = {"inputs": args.inputs_job, "gpu_probe": progress["gpu_probe_job_id"], **progress["array_jobs"]}
    active = {}
    for stage, job in jobs.items():
        rows = queue(job)
        active[stage] = {item[0]: item[1] for item in rows}
        summary = dict(Counter(item[1] for item in rows))
        print(f"{stage} {job}: {summary or 'not in queue; use saved receipts/accounting'}")
        reasons = Counter(item[2] for item in rows if item[1] == "PENDING")
        if reasons:
            print(f"  Pending reasons: {dict(reasons)}")
        if not rows:
            record = subprocess.run(["sacct", "-X", "-n", "-P", "-j", job, "-o", "State,ExitCode"],
                                    capture_output=True, text=True, timeout=30)
            if record.returncode:
                print("  Accounting unavailable: "+record.stderr.strip())
            else:
                counts = Counter(line for line in record.stdout.splitlines() if line.strip())
                print(f"  Accounting state|exit: {dict(counts)}")
    if not progress["inputs_complete"]:
        print("Shared-input log tail:\n"+tail(Path(progress["directory"])/f"inputs-{args.inputs_job}.log", 45))
    if not progress["gpu_verified_receipt_present"]:
        print("GPU-check log tail:\n"+tail(ROOT/f"_output/neural_probe/gpu-{progress['gpu_probe_job_id']}.log", 30))
    for stage in ["cpu", "gpu"]:
        stage_cases = [row for row in progress["cases"] if row["stage"] == stage]
        done = Counter(row["model"] for row in stage_cases if row["complete"])
        print(f"{stage} completed by model: {dict(done)}")
        if not progress["inputs_complete"]:
            continue
        shown = 0
        for row in stage_cases:
            if row["complete"] or not row["log"] or not Path(row["log"]).is_file():
                continue
            job_key = f"{progress['array_jobs'].get(stage)}_{row['case_id']}"
            running = active.get(stage, {}).get(job_key) in {"RUNNING", "COMPLETING"}
            print(f"{row['year']} {row['model']} {'running progress' if running else 'unfinished log'}:\n"+
                  tail(row["log"], 3 if running else 35))
            shown += 1
            if shown >= 2:
                break
    print("Progress only. Final table generation separately checks every artifact hash and required return month.")


if __name__ == "__main__":
    main()
