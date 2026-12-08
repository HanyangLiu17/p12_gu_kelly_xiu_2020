"""Recover a verified 1987 GLM timeout with immutable APG checkpoints."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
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
from gkx.cpu_recovery import RECOVERY_FILES, cpu_job_name, validate_cpu_plan
from gkx.direct_runs import CPU_MODELS, write_immutable
from gkx.forecast_lineage import FAST_SOLVER, implementation_hashes as legacy_hashes
from gkx.glm_lineage import EXTRA_FILES, implementation_hashes, matching_forecasts, verify_forecast
from gkx.slurm_submission import read_json, submission_lock, write_new
from recover_cpu_models import select_run_set
from start_ols_apg_budget import source_and_upstream

CASE = {"year": 1987, "model": "GLM+H"}


def require_timeout(job, root=ROOT, run=subprocess.run):
    result = run(["sacct", "-X", "-n", "-P", "-j", job, "-o", "JobID,State,ExitCode"],
                 cwd=root, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError("Cannot verify the original GLM timeout: "+result.stderr.strip())
    rows = [line.strip().split("|") for line in result.stdout.splitlines() if line.strip()]
    matches = [row for row in rows if row[0] == job]
    if len(matches) != 1 or matches[0][1] != "TIMEOUT":
        raise ValueError("Require an exact Slurm TIMEOUT record; ExitCode alone is not completion evidence.")
    return {"job_id": job, "state": "TIMEOUT", "exit_code": matches[0][2],
            "checked_utc": datetime.now(timezone.utc).isoformat()}


def validate_retry(path):
    plan = validate_cpu_plan(path, ROOT)
    if (plan["checkpoint_code"] != implementation_hashes(ROOT) or plan["cases"] != [CASE]
            or plan["protocol_sha256"] != file_sha256(ROOT/"config/estimation_protocol.json")
            or plan["resources"]["cpus"] != 8 or plan["resources"]["memory"] != "64G"
            or plan["resources"]["time"] not in {"12:00:00", "24:00:00"}
            or file_sha256(plan["failure_witness"]) != plan["failure_witness_sha256"]):
        raise ValueError("GLM retry changed its frozen source, original protocol or approved resource choices.")
    return plan


def completed(plan):
    matches = matching_forecasts(ROOT, plan["panel_identity"], plan["protocol_sha256"], 1987, "GLM+H")
    if not matches:
        return None
    verify_forecast(*matches[0])
    return matches[0][0]


def launch(args):
    if (os.name != "posix" or not all(value and value.isdigit() for value in [args.panel_job, args.inputs_job, args.failed_job])
            or not shutil.which("tmux") or not shutil.which("srun")):
        raise ValueError("Run on Midway with tmux, srun and numeric completed-panel/input/failed-job IDs.")
    input_path, stage, source_path, source, _ = source_and_upstream(args.panel_job, args.inputs_job)
    existing = completed({"panel_identity": source["panel_identity"], "protocol_sha256": source["protocol_file_sha256"]})
    if existing:
        print(f"GLM_ALREADY_COMPLETED: {existing}; no new job started.", flush=True)
        return
    witnesses = []
    for path in (ROOT/"_output/cpu_recovery").glob("*/stages/*/attempt_*/worker_started.json"):
        value = read_json(path)
        if (str(value.get("slurm_job_id")) == args.failed_job and value.get("case") == CASE
                and value.get("panel_identity") == source["panel_identity"]):
            parent = validate_cpu_plan(path.parents[3]/"plan.json", ROOT)
            if parent["protocol_sha256"] == source["protocol_file_sha256"]:
                witnesses.append(path)
    if len(witnesses) != 1:
        raise ValueError("Identify one original-protocol GLM attempt for the specified failed job.")
    timeout = require_timeout(args.failed_job)
    original_set = source_path.parent/"cpu_cases.json"
    run_set, spec = select_run_set(read_json(original_set), ["GLM+H"], ROOT, original_set)
    frozen = [*RECOVERY_FILES, "scripts/start_ols_apg_budget.py", "src/gkx/numerical_protocols.py",
              "scripts/start_glm_checkpoint_retry.py", *["src/gkx/"+name for name in EXTRA_FILES]]
    names = set()
    for model in CPU_MODELS:
        for prefix in ["p12c-", "p12d-"]:
            names.add(cpu_job_name({"panel_identity": source["panel_identity"], "protocol_sha256": source["protocol_file_sha256"]},
                                   {"year": 1987, "model": model}, prefix))
    for path in (ROOT/"_output/cpu_recovery").glob("*/plan.json"):
        value = read_json(path)
        if value.get("panel_identity") == source["panel_identity"] and value.get("numerical_budget_policy"):
            names.update(cpu_job_name(value, case) for case in value["cases"])
    resource = {**source["resources"]["cpu"], "time": f"{args.hours}:00:00"}
    identity = {"panel_identity": source["panel_identity"], "panel_job_id": args.panel_job, "inputs_job_id": args.inputs_job,
        "protocol_sha256": source["protocol_file_sha256"], "source_plan": str(source_path),
        "source_plan_sha256": file_sha256(source_path), "source_run_set": str(run_set), "source_run_set_sha256": file_sha256(run_set),
        "input_receipt": str(input_path), "input_receipt_sha256": file_sha256(input_path), "python": sys.executable,
        "resources": resource, "cases": [CASE], "frozen_code": {name: file_sha256(ROOT/name) for name in frozen},
        "solver_code": legacy_hashes(ROOT, FAST_SOLVER), "checkpoint_code": implementation_hashes(ROOT),
        "failure_witness": str(witnesses[0]), "failure_witness_sha256": file_sha256(witnesses[0]),
        "failed_job_id": args.failed_job, "live_cpu_names": sorted(names)}
    key = signature(identity)
    directory = ROOT/"_output/cpu_recovery"/key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    plan = {**identity, "identity_sha256": key, "project_root": str(ROOT), "session": "p12glm_"+key[:16],
            "source_origin": "original_wrds_rebuild", "concurrency": 1, "checkpoint_retry": True}
    plan_path = directory/"plan.json"
    write_immutable(plan_path, plan)
    locks = ROOT/"_output/cpu_recovery_locks"
    locks.mkdir(parents=True, exist_ok=True)
    with submission_lock(locks/f"glm_launch_{source['panel_identity']}.lock"):
        check = subprocess.run(["tmux", "has-session", "-t", "="+plan["session"]], capture_output=True, text=True)
        if check.returncode == 0:
            print(f"GLM_RETRY_ALREADY_STARTED: {plan['session']}", flush=True)
            return
        semantic = signature({"panel": plan["panel_identity"], "protocol": plan["protocol_sha256"]})
        with submission_lock(locks/f"glm_controller_{semantic}.lock"):
            pass  # a controller on another login host must not be duplicated
        if list((directory/"stages/cpu_0000").glob("attempt_*/launch.json")) and not args.resume:
            raise RuntimeError("An interrupted GLM retry requires --resume after reviewing its retained log.")
        dry_command = ["sbatch", "--test-only", "--account=finm32800", "--partition=caslake", "--nodes=1", "--ntasks=1",
                       "--cpus-per-task=8", "--mem=64G", "--time="+resource["time"], "--export=NONE", "--wrap=/bin/true"]
        result = subprocess.run(dry_command, cwd=ROOT, capture_output=True, text=True, timeout=60)
        write_new(directory/f"resource_check_{uuid.uuid4().hex}.json", {"command": dry_command, "returncode": result.returncode,
                  "stdout": result.stdout, "stderr": result.stderr, "timeout_evidence": timeout})
        if result.returncode:
            raise RuntimeError("The requested runtime failed Slurm's dry run; no real task submitted:\n"+result.stderr.strip())
        log = directory/f"controller_{uuid.uuid4().hex}.log"
        with log.open("xb"):
            pass
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--controller", "--plan", str(plan_path)]
        if args.resume:
            command.append("--resume")
        shell = "exec /bin/bash -l -c "+shlex.quote("set -e\nmodule load python\nexec "+shlex.join(command))
        shell += " >> "+shlex.quote(str(log))+" 2>&1"
        created = datetime.now(timezone.utc).isoformat()
        result = subprocess.run(["tmux", "new-session", "-d", "-s", plan["session"], "-c", str(ROOT), shell], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("Cannot start the GLM controller: "+result.stderr.strip())
        receipt = {"created_utc": created, "panel_job_id": args.panel_job, "plan": str(plan_path), "session": plan["session"],
            "controller_log": str(log), "hostname": socket.gethostname(), "models": ["GLM+H"], "cpu_cases": 1,
            "resource_concurrency": 1, "ssh_may_disconnect": True, "hours": args.hours,
            "original_statistical_protocol_unchanged": True, "checkpoints_enabled": True}
        write_new(directory/f"launch_{uuid.uuid4().hex}.json", receipt)
        print(json.dumps(receipt, indent=2), flush=True)
        print("GLM_RETRY_CONTROLLER_STARTED: waits for a free CPU slot; completed model receipts are checked separately.", flush=True)


def wait_for_slot(plan, run=subprocess.run, sleep=time.sleep):
    while True:
        result = run(["squeue", "-h", "-u", os.environ.get("USER") or getpass.getuser(), "--name", ",".join(plan["live_cpu_names"]),
                      "-o", "%i|%j|%T|%R"], cwd=ROOT, capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError("Cannot reconcile current CPU allocations: "+result.stderr.strip())
        rows = [line.split("|") for line in result.stdout.strip().splitlines() if line.strip()]
        if any(len(row) != 4 for row in rows):
            raise ValueError("Unrecognized CPU queue response.")
        own_names = {cpu_job_name(plan, CASE), cpu_job_name(plan, CASE, "p12d-")}
        if len(rows) < 2 and not any(row[1] in own_names for row in rows):
            return
        print(f"GLM_WAITING_FOR_CPU_SLOT: {len(rows)} existing allocations", flush=True)
        sleep(30)


def controller(args):
    plan = validate_retry(args.plan)
    locks = ROOT/"_output/cpu_recovery_locks"
    semantic = signature({"panel": plan["panel_identity"], "protocol": plan["protocol_sha256"]})
    with submission_lock(locks/f"glm_controller_{semantic}.lock"):
        stage = args.plan.parent/"stages/cpu_0000"
        stage.mkdir(parents=True, exist_ok=True)
        output = completed(plan)
        if output is None:
            if list(stage.glob("attempt_*/launch.json")) and not args.resume:
                raise RuntimeError("An interrupted GLM retry requires --resume after reviewing its retained log.")
            wait_for_slot(plan)
            output = completed(plan)
        if output is None:
            attempt = stage/("attempt_"+uuid.uuid4().hex)
            attempt.mkdir()
            command = ["srun", "--account=finm32800", "--partition=caslake", "--nodes=1", "--ntasks=1", "--cpus-per-task=8",
                "--mem=64G", "--time="+plan["resources"]["time"], "--job-name="+cpu_job_name(plan, CASE), "--chdir="+str(ROOT),
                plan["python"], "-u", str(Path(__file__).resolve()), "--worker", "--plan", str(args.plan), "--attempt", str(attempt)]
            write_new(attempt/"launch.json", {"case": CASE, "command": command, "created_utc": datetime.now(timezone.utc).isoformat()})
            env = {**os.environ, "OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
            print(f"GLM_RETRY_STAGE_STARTED: log={attempt/'worker.log'}", flush=True)
            with (attempt/"worker.log").open("xb") as stream:
                result = subprocess.run(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            write_new(attempt/"client_result.json", {"returncode": result.returncode, "finished_utc": datetime.now(timezone.utc).isoformat()})
            if result.returncode:
                raise RuntimeError(f"GLM retry failed with code {result.returncode}; saved log: {attempt/'worker.log'}")
            value = read_json(attempt/"worker_result.json")
            output = completed(plan)
            if (output is None or not value.get("complete") or value["output_report"] != str(output)
                    or value["output_report_sha256"] != file_sha256(output)):
                raise ValueError("GLM worker did not produce the planned formal forecast.")
        done = {"complete": True, "case": CASE, "output_report": str(output), "output_report_sha256": file_sha256(output)}
        write_immutable(stage/"complete.json", done)
        write_new(args.plan.parent/f"controller_end_{uuid.uuid4().hex}.json", {"complete": True,
            "completed_cpu_cases": 1, "expected_cpu_cases": 1, "errors": [], "created_utc": datetime.now(timezone.utc).isoformat()})
        print(f"GLM_RETRY_COMPLETED: {output}", flush=True)


def worker(args):
    plan = validate_retry(args.plan)
    job, node = os.environ.get("SLURM_JOB_ID"), socket.gethostname()
    if not job or "login" in node.lower() or sys.executable != plan["python"] or args.attempt is None:
        raise RuntimeError("GLM fitting requires the planned Python on a Slurm compute node.")
    common = {"slurm_job_id": job, "hostname": node, "case": CASE, "panel_identity": plan["panel_identity"]}
    write_new(args.attempt/"worker_started.json", common)
    stage = read_json(plan["input_receipt"])
    spec = read_json(plan["source_run_set"])
    key = signature({"panel_report_sha256": file_sha256(stage["panel_report"]), "protocol_sha256": plan["protocol_sha256"], **CASE})
    locks = ROOT/"_output/model_case_locks"
    locks.mkdir(parents=True, exist_ok=True)
    try:
        with submission_lock(locks/f"{key}.lock"):
            from gkx.glm_checkpoint_runs import run_glm_checkpointed
            output = run_glm_checkpointed(stage["panel_report"], stage["inputs_report"], spec["protocol_file"],
                ROOT/"_output/annual_models", threads=8, progress=lambda value: print(value, flush=True))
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
    parser.add_argument("--failed-job")
    parser.add_argument("--hours", type=int, choices=[12, 24], default=24)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--attempt", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if os.name == "posix":
        os.umask(0o077)
    if args.worker:
        worker(args)
    elif args.controller:
        try:
            controller(args)
        except Exception as error:
            if args.plan is not None and args.plan.parent.is_dir():
                write_new(args.plan.parent/f"controller_end_{uuid.uuid4().hex}.json", {"complete": False,
                    "completed_cpu_cases": 0, "expected_cpu_cases": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "errors": [{"error": f"{type(error).__name__}: {error}"}]})
            raise
    else:
        launch(args)


if __name__ == "__main__":
    main()
