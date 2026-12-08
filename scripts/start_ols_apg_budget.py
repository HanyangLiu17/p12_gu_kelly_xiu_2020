"""Queue a separately recorded OLS APG iteration budget after the current CPU run."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.artifacts import file_sha256, signature
from gkx.cpu_recovery import RECOVERY_FILES, validate_cpu_plan
from gkx.direct_runs import validate_plan, write_immutable
from gkx.forecast_lineage import FAST_SOLVER, implementation_hashes
from gkx.numerical_protocols import create_budget_policy, matching_forecasts, validate_budget_policy, verify_forecast
from gkx.slurm_submission import read_json, submission_lock, write_new


def source_and_upstream(panel_job, inputs_job):
    input_path = ROOT/f"_output/training_inputs/job-{inputs_job}.json"
    stage = read_json(input_path)
    panel = read_json(stage["panel_report"])
    if not stage.get("complete") or str(panel.get("slurm_job_id")) != panel_job or not panel.get("ready_for_model_fitting"):
        raise ValueError("Require the completed shared inputs for this exact corrected panel.")
    matches = []
    for path in (ROOT/"_output/direct_runs").glob("*/plan.json"):
        value = read_json(path)
        done = path.parent/"stages/inputs/complete.json"
        if value["panel_report"] == stage["panel_report"] and value["years"] == [1987] and done.exists():
            worker = read_json(read_json(done)["worker_result"])
            if str(worker.get("slurm_job_id")) == inputs_job:
                matches.append(path)
    if len(matches) != 1:
        raise ValueError("Require one original pilot for these completed shared inputs.")
    source_path = matches[0]
    source = validate_plan(source_path, ROOT)
    upstream = []
    for path in (ROOT/"_output/cpu_recovery").glob("*/launch_*.json"):
        receipt = read_json(path)
        if receipt["panel_job_id"] != panel_job:
            continue
        plan = read_json(receipt["plan"])
        if (plan["panel_identity"] == source["panel_identity"] and plan["inputs_job_id"] == inputs_job
                and plan["protocol_sha256"] == source["protocol_file_sha256"]):
            upstream.append((receipt["created_utc"], receipt))
    if not upstream:
        raise ValueError("Identify the existing CPU recovery run before queuing an extra OLS budget.")
    receipt = max(upstream, key=lambda item: item[0])[1]
    validate_cpu_plan(receipt["plan"], ROOT)
    return input_path, stage, source_path, source, receipt


def launch(args):
    if (os.name != "posix" or not args.panel_job or not args.inputs_job
            or not (args.panel_job+args.inputs_job).isdigit()):
        raise ValueError("Run on Midway with numeric completed panel/input job IDs.")
    if not shutil.which("tmux") or not shutil.which("srun"):
        raise RuntimeError("tmux and srun are required.")
    input_path, stage, source_path, source, upstream = source_and_upstream(args.panel_job, args.inputs_job)
    if file_sha256(ROOT/"config/estimation_protocol.json") != source["protocol_file_sha256"]:
        raise ValueError("The original statistical protocol must remain unchanged.")
    completed = matching_forecasts(ROOT, source["panel_identity"], source["protocol_file_sha256"], 1987, "OLS+H")
    if completed:
        verify_forecast(*completed[0])
        print(f"OLS_ALREADY_COMPLETED: {completed[0][0]}; no new allocation queued.", flush=True)
        return
    policy_path = create_budget_policy(ROOT, args.max_iterations)
    policy, _ = validate_budget_policy(policy_path, ROOT, source["protocol_file_sha256"])
    original_run_set = source_path.parent/"cpu_cases.json"
    spec = {**read_json(original_run_set), "cases": [{"year": 1987, "model": "OLS+H"}],
        "protocol_file": policy["derived_protocol_file"], "protocol_sha256": policy["derived_protocol_sha256"],
        "parent_run_set": str(original_run_set), "parent_run_set_sha256": file_sha256(original_run_set),
        "numerical_budget_policy": str(policy_path), "numerical_budget_policy_sha256": file_sha256(policy_path)}
    run_sets = ROOT/"_output/cpu_recovery_runsets"
    run_sets.mkdir(parents=True, exist_ok=True)
    run_set = run_sets/f"{signature(spec)}.json"
    write_immutable(run_set, spec)
    frozen = [*RECOVERY_FILES, "scripts/start_ols_apg_budget.py", "src/gkx/numerical_protocols.py",
              str(policy_path.relative_to(ROOT)), str(Path(policy["derived_protocol_file"]).relative_to(ROOT))]
    identity = {"panel_identity": source["panel_identity"], "panel_job_id": args.panel_job, "inputs_job_id": args.inputs_job,
        "protocol_sha256": policy["derived_protocol_sha256"], "base_protocol_sha256": source["protocol_file_sha256"],
        "source_plan": str(source_path), "source_plan_sha256": file_sha256(source_path),
        "source_run_set": str(run_set), "source_run_set_sha256": file_sha256(run_set),
        "input_receipt": str(input_path), "input_receipt_sha256": file_sha256(input_path), "python": sys.executable,
        "resources": source["resources"]["cpu"], "cases": spec["cases"],
        "frozen_code": {name: file_sha256(ROOT/name) for name in frozen}, "solver_code": implementation_hashes(ROOT, FAST_SOLVER),
        "numerical_budget_policy": str(policy_path), "numerical_budget_policy_sha256": file_sha256(policy_path),
        "upstream_plan": upstream["plan"], "upstream_plan_sha256": file_sha256(upstream["plan"]),
        "upstream_launch_utc": upstream["created_utc"]}
    key = signature(identity)
    directory = ROOT/"_output/cpu_recovery"/key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    plan = {**identity, "project_root": str(ROOT), "session": "p12ols_"+key[:16], "identity_sha256": key,
            "source_origin": "original_wrds_rebuild", "concurrency": 1}
    plan_path = directory/"plan.json"
    write_immutable(plan_path, plan)
    locks = ROOT/"_output/cpu_recovery_locks"
    locks.mkdir(parents=True, exist_ok=True)
    with submission_lock(locks/f"ols_budget_launch_{source['panel_identity']}.lock"):
        existing = subprocess.run(["tmux", "has-session", "-t", "="+plan["session"]], capture_output=True, text=True)
        if existing.returncode == 0:
            print(f"OLS_BUDGET_ALREADY_QUEUED: {plan['session']}", flush=True)
            return
        log = directory/f"controller_{uuid.uuid4().hex}.log"
        with log.open("xb"):
            pass
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--controller", "--plan", str(plan_path)]
        if args.resume:
            command.append("--resume")
        body = "set -e\nmodule load python\nexec "+shlex.join(command)
        shell = "exec /bin/bash -l -c "+shlex.quote(body)+" >> "+shlex.quote(str(log))+" 2>&1"
        created_utc = datetime.now(timezone.utc).isoformat()
        result = subprocess.run(["tmux", "new-session", "-d", "-s", plan["session"], "-c", str(ROOT), shell], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("Could not queue the OLS budget controller: "+result.stderr.strip())
        receipt = {"created_utc": created_utc, "panel_job_id": args.panel_job,
            "plan": str(plan_path), "session": plan["session"], "controller_log": str(log), "hostname": socket.gethostname(),
            "cpu_cases": 1, "models": ["OLS+H"], "resource_concurrency": 1, "ssh_may_disconnect": True,
            "wait_for_cpu_run": upstream["plan"], "max_iterations": args.max_iterations,
            "algorithm_changed": False, "tolerance_changed": False}
        write_new(directory/f"launch_{uuid.uuid4().hex}.json", receipt)
        print(json.dumps(receipt, indent=2), flush=True)
        print("OLS_BUDGET_QUEUED: waits for the recorded CPU run, then fits OLS only with unchanged APG.", flush=True)


def upstream_end(plan):
    if file_sha256(plan["upstream_plan"]) != plan["upstream_plan_sha256"]:
        raise ValueError("The CPU run being awaited changed.")
    endings = []
    for path in Path(plan["upstream_plan"]).parent.glob("controller_end_*.json"):
        try:
            value = read_json(path)
        except json.JSONDecodeError:
            continue
        if value.get("created_utc", "") >= plan["upstream_launch_utc"]:
            if type(value.get("complete")) is not bool:
                raise ValueError("Incomplete upstream controller termination report.")
            endings.append((value["created_utc"], path, value))
    return max(endings, key=lambda item: item[0]) if endings else None


def controller(args):
    plan = validate_cpu_plan(args.plan, ROOT)
    validate_budget_policy(plan["numerical_budget_policy"], ROOT, plan["base_protocol_sha256"])
    while True:
        ending = upstream_end(plan)
        if ending:
            _, upstream_path, upstream = ending
            break
        print(f"OLS_WAITING_FOR_CPU_RUN: {plan['upstream_plan']}", flush=True)
        time.sleep(30)
    locks = ROOT/"_output/cpu_recovery_locks"
    semantic = signature({"panel": plan["panel_identity"], "protocol": plan["base_protocol_sha256"]})
    while True:
        guard = submission_lock(locks/f"controller_{semantic}.lock")
        try:
            guard.__enter__()
        except RuntimeError as error:
            if "Another process holds" not in str(error):
                raise
            print("OLS_WAITING_FOR_CPU_CONTROLLER_LOCK", flush=True)
            time.sleep(15)
            continue
        try:
            marker = args.plan.parent/"upstream_finished.json"
            if not marker.exists():
                write_new(marker, {"complete": True, "upstream_report": str(upstream_path),
                    "upstream_report_sha256": file_sha256(upstream_path), "upstream_success": upstream["complete"]})
            completed = matching_forecasts(ROOT, plan["panel_identity"], plan["base_protocol_sha256"], 1987, "OLS+H")
            if completed:
                verify_forecast(*completed[0])
                write_new(args.plan.parent/f"controller_end_{uuid.uuid4().hex}.json", {
                    "complete": True, "completed_cpu_cases": 1, "expected_cpu_cases": 1,
                    "created_utc": datetime.now(timezone.utc).isoformat(), "reused_existing_forecast": str(completed[0][0]), "errors": []})
                print(f"OLS_ALREADY_COMPLETED: {completed[0][0]}; no new allocation started.", flush=True)
                return
            command = [sys.executable, "-u", str(ROOT/"scripts/recover_cpu_models.py"), "--controller", "--plan", str(args.plan)]
            if args.resume:
                command.append("--resume")
            child_started = datetime.now(timezone.utc).isoformat()
            result = subprocess.run(command, cwd=ROOT)
            if result.returncode:
                endings = []
                for path in args.plan.parent.glob("controller_end_*.json"):
                    try:
                        value = read_json(path)
                    except json.JSONDecodeError:
                        continue
                    if value.get("created_utc", "") >= child_started:
                        endings.append(value)
                if not endings:
                    write_new(args.plan.parent/f"controller_end_{uuid.uuid4().hex}.json", {
                        "complete": False, "completed_cpu_cases": 0, "expected_cpu_cases": 1,
                        "created_utc": datetime.now(timezone.utc).isoformat(),
                        "errors": [{"error": f"OLS controller exited with code {result.returncode}; inspect its saved log."}]})
        finally:
            guard.__exit__(None, None, None)
        raise SystemExit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-job")
    parser.add_argument("--inputs-job")
    parser.add_argument("--max-iterations", type=int, default=50000)
    parser.add_argument("--controller", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.controller:
        try:
            controller(args)
        except Exception as error:
            if args.plan is not None and args.plan.parent.is_dir():
                write_new(args.plan.parent/f"controller_end_{uuid.uuid4().hex}.json", {
                    "complete": False, "completed_cpu_cases": 0, "expected_cpu_cases": 1,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "errors": [{"error": f"{type(error).__name__}: {error}"}]})
            raise
    else:
        launch(args)


if __name__ == "__main__":
    main()
