"""Read one compact snapshot of the background srun controller and its workers."""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.direct_status import allocation_snapshot, session_snapshot
from gkx.forecast_lineage import matching_forecasts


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
    model_complete, job_ids, names, warnings = [], [], set(), []
    input_done = plan_path.parent/"stages/inputs/complete.json"
    if input_done.exists():
        value = read(read(input_done)["worker_result"])
        print(f"Shared inputs completed: True; job {value['slurm_job_id']}")
    stages, controllers, recoveries = [plan_path.parent/"stages"], [("original", launch["controller_log"])], []
    for directory in (ROOT/"_output/cpu_recovery").glob("*"):
        entries = [read(path) for path in directory.glob("launch_*.json")]
        matching = [value for value in entries if value["panel_job_id"] == args.panel_job]
        if matching and not args.full_history:
            value = max(matching, key=lambda item: item["created_utc"])
            recovery_plan = read(value["plan"])
            if recovery_plan["panel_identity"] != plan["panel_identity"]:
                continue
            stages.append(directory/"stages")
            controllers.append(("cpu_recovery", value["controller_log"]))
            recoveries.append(session_snapshot(value["session"], value.get("hostname")))
    models = ["OLS-3+H", "OLS+H", "PCR", "PLS", "ENet+H", "GLM+H", "RF", "GBRT+H", "NN1", "NN2", "NN3", "NN4", "NN5"]
    for year in plan["years"]:
        for model in models:
            try:
                matches = matching_forecasts(ROOT, plan["panel_identity"], plan["protocol_file_sha256"], year, model)
            except json.JSONDecodeError:
                warnings.append(f"Completion receipt still being written: {year} {model}")
                continue
            if matches:
                _, report = matches[0]
                model_complete.append({"year": year, "model": model, "fit_prediction_seconds": round(report["seconds"], 1),
                                       "solver": report["identity"].get("solver", "original")})
    for path in [path for directory in stages for path in directory.glob("*/attempt_*/worker_started.json")]:
        try:
            value = read(path)
        except ValueError:
            continue  # a currently-open progress receipt is not a completed result
        job_ids.append(str(value["slurm_job_id"]))
    failed = []
    for directory in stages:
        for path in directory.glob("*/attempt_*/launch.json"):
            try:
                value = read(path)
                command = value["command"]
                names.update(arg.split("=", 1)[1] for arg in command if arg.startswith("--job-name="))
                result = path.parent/"client_result.json"
                if result.exists() and read(result)["returncode"] != 0:
                    failed.append({"case": value.get("case"), "log": str(path.parent/"worker.log"), "historical_attempt": True})
            except json.JSONDecodeError:
                continue
    print(json.dumps({**session_snapshot(launch["session"], launch.get("hostname")),
                      "plan": str(plan_path), "completed_model_cases": len(model_complete),
                      "expected_model_cases": launch["expected_model_cases"], "completed_models": model_complete,
                      "allocated_job_ids": sorted(set(job_ids)), "controller_log": launch["controller_log"],
                      "cpu_recovery_sessions": recoveries, "failed_attempts_retained": failed, "progress_warnings": warnings,
                      **allocation_snapshot(ROOT, names)}, indent=2), flush=True)
    for label, log in controllers:
        print(f"Controller log tail ({label}):\n"+tail(log, 10), flush=True)
    shown = 0
    logs = [path for directory in stages for path in directory.glob("*/attempt_*/worker.log")]
    for path in sorted(logs, key=lambda item: item.stat().st_mtime, reverse=True):
        if (path.parent.parent/"complete.json").exists():
            continue
        print(f"Worker log {path}:\n"+tail(path, 18), flush=True)
        shown += 1
        if shown == 3:
            break
    print("Progress only; final table evaluation verifies all required model/period artifacts.", flush=True)


if __name__ == "__main__":
    main()
