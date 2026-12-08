"""Resume the failed first-year CPU lane without restarting live neural jobs."""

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
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.artifacts import file_sha256, signature
from gkx.cpu_recovery import RECOVERY_FILES, check_legacy_cpu_lane, execute_cpu_case, validate_cpu_plan
from gkx.direct_runs import CPU_MODELS, run_lanes, validate_plan, write_immutable
from gkx.forecast_lineage import FAST_MODELS, FAST_SOLVER, implementation_hashes
from gkx.slurm_submission import read_json, submission_lock, write_new


def select_run_set(spec, selected_models, root, original_path):
    """Select queued work only; keep each chosen model's experiment unchanged."""
    if selected_models is None:
        return original_path, spec
    if not selected_models or len(selected_models) != len(set(selected_models)) or not set(selected_models).issubset(CPU_MODELS):
        raise ValueError("Select distinct known CPU models.")
    cases = [case for case in spec["cases"] if case["model"] in selected_models]
    if {case["model"] for case in cases} != set(selected_models):
        raise ValueError("Selected model is absent from the original CPU run-set.")
    subset = {**spec, "cases": cases, "recovery_subset": True,
              "parent_run_set": str(original_path), "parent_run_set_sha256": file_sha256(original_path)}
    directory = Path(root)/"_output/cpu_recovery_runsets"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/f"{signature(subset)}.json"
    write_immutable(path, subset)
    return path, subset


def launch(args):
    if os.name != "posix" or not args.panel_job or not args.inputs_job or not (args.panel_job+args.inputs_job).isdigit():
        raise ValueError("Run on Midway with the numeric panel and completed shared-input job IDs.")
    if not shutil.which("tmux") or not shutil.which("srun"):
        raise RuntimeError("tmux and srun are required.")
    input_path = ROOT/f"_output/training_inputs/job-{args.inputs_job}.json"
    stage = read_json(input_path)
    panel = read_json(stage["panel_report"])
    if not stage.get("complete") or str(panel.get("slurm_job_id")) != args.panel_job or not panel.get("ready_for_model_fitting"):
        raise ValueError("Require completed shared inputs for the specified corrected panel.")
    candidates = []
    for path in (ROOT/"_output/direct_runs").glob("*/plan.json"):
        value = read_json(path)
        done = path.parent/"stages/inputs/complete.json"
        if value["panel_report"] == stage["panel_report"] and value["years"] == [1987] and done.exists():
            worker = read_json(read_json(done)["worker_result"])
            if str(worker.get("slurm_job_id")) == args.inputs_job:
                candidates.append(path)
    if len(candidates) != 1:
        raise ValueError(f"Require one original direct pilot for these shared inputs; found {len(candidates)}.")
    source_path = candidates[0]
    source = validate_plan(source_path, ROOT)
    run_set = source_path.parent/"cpu_cases.json"
    spec = read_json(run_set)
    if spec["cases"] != [{"year": 1987, "model": model} for model in CPU_MODELS]:
        raise ValueError("Require the complete original first-year CPU model list.")
    run_set, spec = select_run_set(spec, args.models, ROOT, run_set)
    identity = {"panel_identity": source["panel_identity"], "panel_job_id": args.panel_job,
        "inputs_job_id": args.inputs_job, "protocol_sha256": source["protocol_file_sha256"], "source_plan": str(source_path),
        "source_plan_sha256": file_sha256(source_path), "source_run_set": str(run_set), "source_run_set_sha256": file_sha256(run_set),
        "input_receipt": str(input_path), "input_receipt_sha256": file_sha256(input_path), "python": sys.executable,
        "resources": source["resources"]["cpu"], "cases": spec["cases"],
        "frozen_code": {name: file_sha256(ROOT/name) for name in RECOVERY_FILES},
        "solver_code": implementation_hashes(ROOT, FAST_SOLVER)}
    key = signature(identity)
    directory = ROOT/"_output/cpu_recovery"/key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    plan = {**identity, "project_root": str(ROOT), "session": "p12cpu_"+key[:16],
            "identity_sha256": key, "source_origin": "original_wrds_rebuild", "concurrency": 2}
    plan_path = directory/"plan.json"
    write_immutable(plan_path, plan)
    locks = ROOT/"_output/cpu_recovery_locks"
    locks.mkdir(parents=True, exist_ok=True)
    semantic = signature({"panel": plan["panel_identity"], "protocol": plan["protocol_sha256"]})
    with submission_lock(locks/f"launch_{semantic}.lock"):
        current = subprocess.run(["tmux", "has-session", "-t", "="+plan["session"]], capture_output=True, text=True)
        if current.returncode == 0:
            print(f"CPU_RECOVERY_ALREADY_RUNNING: {plan['session']}", flush=True)
            return
        with submission_lock(locks/f"controller_{semantic}.lock"):
            pass
        evidence = check_legacy_cpu_lane(source_path, plan, ROOT)
        write_new(directory/f"legacy_cpu_check_{uuid.uuid4().hex}.json", evidence)
        log = directory/f"controller_{uuid.uuid4().hex}.log"
        with log.open("xb"):
            pass
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--controller", "--plan", str(plan_path)]
        if args.resume:
            command.append("--resume")
        body = "set -e\nmodule load python\nexec "+shlex.join(command)
        shell = "exec /bin/bash -l -c "+shlex.quote(body)+" >> "+shlex.quote(str(log))+" 2>&1"
        result = subprocess.run(["tmux", "new-session", "-d", "-s", plan["session"], "-c", str(ROOT), shell], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("Cannot start CPU recovery background session: "+result.stderr.strip())
        receipt = {"created_utc": datetime.now(timezone.utc).isoformat(), "panel_job_id": args.panel_job,
            "plan": str(plan_path), "session": plan["session"], "controller_log": str(log), "hostname": socket.gethostname(),
            "cpu_cases": len(plan["cases"]), "completed_forecasts_reused": True, "neural_jobs_restarted": False,
            "models": [case["model"] for case in plan["cases"]],
            "resource_concurrency": 2, "ssh_may_disconnect": True}
        write_new(directory/f"launch_{uuid.uuid4().hex}.json", receipt)
        print(json.dumps(receipt, indent=2), flush=True)
        print("CPU_RECOVERY_STARTED: independent background controller; completed forecasts are reused.", flush=True)


def controller(args):
    plan = validate_cpu_plan(args.plan, ROOT)
    locks = ROOT/"_output/cpu_recovery_locks"
    locks.mkdir(parents=True, exist_ok=True)
    semantic = signature({"panel": plan["panel_identity"], "protocol": plan["protocol_sha256"]})
    with submission_lock(locks/f"controller_{semantic}.lock"):
        check_legacy_cpu_lane(plan["source_plan"], plan, ROOT)
        results, errors = run_lanes({"cpu": list(range(len(plan["cases"])))},
            lambda kind, case: execute_cpu_case(args.plan, ROOT, case, resume=args.resume), limits={"cpu": 2})
        report = {"complete": not errors and len(results) == len(plan["cases"]), "completed_cpu_cases": len(results),
            "expected_cpu_cases": len(plan["cases"]), "errors": errors, "created_utc": datetime.now(timezone.utc).isoformat()}
        path = args.plan.parent/f"controller_end_{uuid.uuid4().hex}.json"
        write_new(path, report)
        print(f"CPU_RECOVERY_FINISHED: complete={report['complete']}; report={path}", flush=True)
        if errors:
            for error in errors:
                print(error, flush=True)
            raise SystemExit(1)


def worker(args):
    plan = validate_cpu_plan(args.plan, ROOT)
    if args.case is None or not 0 <= args.case < len(plan["cases"]) or args.attempt is None:
        raise ValueError("CPU recovery requires a valid case number and exclusive attempt directory.")
    job, node = os.environ.get("SLURM_JOB_ID"), socket.gethostname()
    if not job or "login" in node.lower() or sys.executable != plan["python"]:
        raise RuntimeError("CPU recovery workers require the planned Python on a Slurm compute node.")
    case = plan["cases"][args.case]
    common = {"slurm_job_id": job, "hostname": node, "case": case, "panel_identity": plan["panel_identity"],
              "created_utc": datetime.now(timezone.utc).isoformat()}
    write_new(args.attempt/"worker_started.json", common)
    try:
        if case["model"] in FAST_MODELS:
            from gkx.fast_huber_runs import run_huber_annual_fast
            spec, stage = read_json(plan["source_run_set"]), read_json(plan["input_receipt"])
            locks = ROOT/"_output/model_case_locks"
            locks.mkdir(parents=True, exist_ok=True)
            key = signature({"panel_report_sha256": file_sha256(stage["panel_report"]), "protocol_sha256": plan["protocol_sha256"], **case})
            with submission_lock(locks/f"{key}.lock"):
                output = run_huber_annual_fast(stage["panel_report"], stage["inputs_report"], case["year"], case["model"],
                    spec["protocol_file"], ROOT/"_output/annual_models", threads=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
                    progress=lambda text: print(text, flush=True))
        else:
            from train_annual import run_case
            output = run_case(plan["source_run_set"], args.case)
        write_new(args.attempt/"worker_result.json", {**common, "complete": True, "output_report": str(output),
                  "output_report_sha256": file_sha256(output)})
    except Exception as error:
        write_new(args.attempt/"worker_result.json", {**common, "complete": False, "error": f"{type(error).__name__}: {error}"})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--controller", action="store_true")
    mode.add_argument("--worker", action="store_true")
    parser.add_argument("--panel-job")
    parser.add_argument("--inputs-job")
    parser.add_argument("--models", nargs="+", choices=list(CPU_MODELS),
                        help="Recover only these CPU models; preserves their original data, grid, and solver.")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--attempt", type=Path)
    parser.add_argument("--case", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.controller:
        controller(args)
    elif args.worker:
        worker(args)
    else:
        launch(args)


if __name__ == "__main__":
    main()
