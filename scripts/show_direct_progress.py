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
from gkx.numerical_protocols import matching_forecasts

MODELS = ["OLS-3+H", "OLS+H", "PCR", "PLS", "ENet+H", "GLM+H", "RF", "GBRT+H", "NN1", "NN2", "NN3", "NN4", "NN5"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tail(path, n):
    with Path(path).open(encoding="utf-8", errors="replace") as stream:
        return "".join(deque(stream, maxlen=n)).strip()


def render_compact(report):
    years = report.get("scope_years") or sorted({item["year"] for item in report["completed_models"]})
    counts = {name: sum(item["model"] == name for item in report["completed_models"]) for name in MODELS}
    print(f"Scope: {min(years)}-{max(years)}; model-year receipts {report['completed_model_cases']}/{report['expected_model_cases']}")
    print("Completed: "+", ".join(name if len(years) == 1 else f"{name} ({counts[name]} years)" for name in MODELS if counts[name]))
    incomplete = {name for name in MODELS if counts[name] < len(years)}
    print("Still incomplete: "+(", ".join(name for name in MODELS if name in incomplete) or "none"))
    if report.get("cpu_recovery_sessions"):
        latest = max(report["cpu_recovery_sessions"], key=lambda value: value.get("created_utc", ""))
        print("Latest CPU selection: "+", ".join(latest.get("models", [])))
        if latest.get("end_complete") is True:
            status = "selected CPU run completed"
        elif latest.get("end_complete") is False:
            status = "selected CPU run stopped with an error"
        elif latest.get("waiting_for_cpu_run"):
            status = "queued; waiting for the earlier CPU run to finish"
        else:
            status = latest["session_liveness_note"]
        print(f"CPU controller: {status}; host={latest.get('session_host_recorded')}; session={latest['session']}")
        if latest.get("controller_log"):
            print("Latest CPU log: "+latest["controller_log"])
    print("Slurm query: "+("OK" if report["slurm_query_ok"] else report.get("slurm_query_error", "failed")))
    jobs = report["active_slurm_jobs"]
    print(f"Active Slurm allocations: {len(jobs)}")
    for job in jobs:
        print(f"  {job['job_id']} | {job.get('model', job['name'])} | {job['state']} | {job['elapsed']} | {job['node_or_reason']}")
    failures = {}
    for item in report["failed_attempts_retained"]:
        case = item.get("case") or {}
        if case.get("model") not in incomplete:
            continue
        path = Path(item["log"])
        modified = path.stat().st_mtime if path.exists() else 0
        key = (case.get("year"), case["model"])
        if key not in failures or modified > failures[key][0]:
            failures[key] = (modified, path)
    for (year, model), (_, path) in sorted(failures.items()):
        reason = "saved failure log retained"
        if path.exists():
            for line in reversed(tail(path, 35).splitlines()):
                if any(token in line for token in ["RuntimeError:", "ValueError:", "TIME LIMIT", "OutOfMemory"]):
                    reason = line.strip()[:350]
                    break
        print(f"Last failed attempt for unfinished {year} {model}: {reason}")
    for warning in report.get("progress_warnings", []):
        print("Progress warning: "+warning)
    print("Read-only snapshot; full logs remain available without --compact. Full-period tables are not implied by pilot completion.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-job", required=True)
    parser.add_argument("--full-history", action="store_true")
    parser.add_argument("--compact", action="store_true", help="Print a short progress summary without replaying historical tracebacks.")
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
    model_complete, job_ids, names, warnings, name_cases = [], [], set(), [], {}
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
            endings = []
            for path in directory.glob("controller_end_*.json"):
                try:
                    item = read(path)
                except json.JSONDecodeError:
                    continue  # the current controller may still be writing it
                if item.get("created_utc", "") >= value["created_utc"]:
                    endings.append(item)
            ending = max(endings, key=lambda item: item["created_utc"]) if endings else None
            recoveries.append({**session_snapshot(value["session"], value.get("hostname")),
                "created_utc": value["created_utc"], "models": [case["model"] for case in recovery_plan["cases"]],
                "controller_log": value["controller_log"], "end_complete": ending["complete"] if ending else None,
                "waiting_for_cpu_run": (recovery_plan.get("upstream_plan")
                    if not (directory/"upstream_finished.json").exists() else None)})
    for year in plan["years"]:
        for model in MODELS:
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
                for arg in command:
                    if arg.startswith("--job-name=") and value.get("case"):
                        name_cases[arg.split("=", 1)[1]] = value["case"]
                result = path.parent/"client_result.json"
                if result.exists() and read(result)["returncode"] != 0:
                    failed.append({"case": value.get("case"), "log": str(path.parent/"worker.log"), "historical_attempt": True})
            except json.JSONDecodeError:
                continue
    allocation = allocation_snapshot(ROOT, names)
    for job in allocation["active_slurm_jobs"]:
        if job["name"] in name_cases:
            job["model"] = name_cases[job["name"]]["model"]
    report = {**session_snapshot(launch["session"], launch.get("hostname")), "scope_years": plan["years"],
                      "plan": str(plan_path), "completed_model_cases": len(model_complete),
                      "expected_model_cases": launch["expected_model_cases"], "completed_models": model_complete,
                      "allocated_job_ids": sorted(set(job_ids)), "controller_log": launch["controller_log"],
                      "cpu_recovery_sessions": recoveries, "failed_attempts_retained": failed, "progress_warnings": warnings,
                      **allocation}
    if args.compact:
        render_compact(report)
        return
    print(json.dumps(report, indent=2), flush=True)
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
