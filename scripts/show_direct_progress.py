"""Read one compact snapshot of the background srun controller and its workers."""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tail(path, n):
    with Path(path).open(encoding="utf-8", errors="replace") as stream:
        return "".join(deque(stream, maxlen=n)).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-job", required=True)
    parser.add_argument("--full-history", action="store_true")
    args = parser.parse_args()
    candidates = []
    for path in (ROOT/"_output/direct_runs").glob("*/launch_*.json"):
        value = read(path)
        if value["panel_job_id"] == args.panel_job and (len(value["years"]) > 1) == args.full_history:
            candidates.append((value["created_utc"], value))
    if not candidates:
        raise ValueError("No direct controller launch receipt for this panel/scope.")
    launch = max(candidates, key=lambda value: value[0])[1]
    plan_path = Path(launch["plan"])
    plan = read(plan_path)
    running = subprocess.run(["tmux", "has-session", "-t", "="+launch["session"]], capture_output=True, text=True)
    model_complete, job_ids = [], []
    for path in (plan_path.parent/"stages").glob("*/complete.json"):
        value = read(read(path)["worker_result"])
        if path.parent.name != "inputs":
            report = read(value["output_report"])
            model_complete.append({"year": report["identity"]["year"], "model": report["identity"]["model"],
                                   "fit_prediction_seconds": round(report["seconds"], 1)})
        else:
            print(f"Shared inputs completed: True; job {value['slurm_job_id']}")
    for path in (plan_path.parent/"stages").glob("*/attempt_*/worker_started.json"):
        try:
            value = read(path)
        except ValueError:
            continue  # a currently-open progress receipt is not a completed result
        job_ids.append(str(value["slurm_job_id"]))
    print(json.dumps({"session": launch["session"], "session_running": running.returncode == 0,
                      "plan": str(plan_path), "completed_model_cases": len(model_complete),
                      "expected_model_cases": launch["expected_model_cases"], "completed_models": model_complete,
                      "allocated_job_ids": sorted(set(job_ids)), "controller_log": launch["controller_log"]}, indent=2), flush=True)
    print("Controller log tail:\n"+tail(launch["controller_log"], 10), flush=True)
    shown = 0
    for path in sorted((plan_path.parent/"stages").glob("*/attempt_*/worker.log"), key=lambda item: item.stat().st_mtime, reverse=True):
        if (path.parent.parent/"complete.json").exists():
            continue
        print(f"Worker log {path}:\n"+tail(path, 18), flush=True)
        shown += 1
        if shown == 3:
            break
    print("Progress only; final table evaluation verifies all required model/period artifacts.", flush=True)


if __name__ == "__main__":
    main()
