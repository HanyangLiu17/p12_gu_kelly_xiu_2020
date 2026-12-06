"""Independent CPU recovery while the original GPU controller continues.

No legacy frozen file is modified. Completed formal forecasts are verified
and reused, and all failed allocations/logs remain on disk.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import getpass
import os
from pathlib import Path
import subprocess
import time
import uuid

from .artifacts import file_sha256, signature
from .direct_runs import validate_plan
from .forecast_lineage import FAST_MODELS, FAST_SOLVER, implementation_hashes, matching_forecasts, verify_forecast
from .slurm_submission import read_json, write_new

RECOVERY_FILES = ["src/gkx/cpu_recovery.py", "src/gkx/huber_cached.py", "src/gkx/fast_huber_runs.py",
                  "src/gkx/forecast_lineage.py", "scripts/recover_cpu_models.py"]


def validate_cpu_plan(path, root):
    plan = read_json(path)
    validate_plan(plan["source_plan"], root)
    for label in ["source_plan", "source_run_set", "input_receipt"]:
        if file_sha256(plan[label]) != plan[f"{label}_sha256"]:
            raise ValueError(f"CPU recovery input changed: {label}")
    for name, expected in plan["frozen_code"].items():
        if file_sha256(Path(root)/name) != expected:
            raise ValueError(f"CPU recovery implementation changed: {name}")
    if plan["solver_code"] != implementation_hashes(root, FAST_SOLVER):
        raise ValueError("CPU recovery numerical implementation changed.")
    return plan


def find_completed(plan, root, case):
    matches = matching_forecasts(root, plan["panel_identity"], plan["protocol_sha256"], case["year"], case["model"])
    if not matches:
        return None
    path, report = matches[0]
    verify_forecast(path, report)
    return path


def cpu_job_name(plan, case, prefix="p12c-"):
    if prefix == "p12d-":
        value = {"panel": plan["panel_identity"], "protocol": plan["protocol_sha256"], "kind": "cpu", "case": case}
    else:
        value = {"panel": plan["panel_identity"], "protocol": plan["protocol_sha256"], "case": case}
    return prefix+signature(value)[:16]


def check_legacy_cpu_lane(source_plan, plan, root, run=subprocess.run):
    names = [cpu_job_name(plan, {"year": case["year"], "model": case["model"]}, "p12d-") for case in plan["cases"]]
    result = run(["squeue", "-h", "-u", os.environ.get("USER") or getpass.getuser(),
                  "--name", ",".join(names), "-o", "%i|%j|%T|%R"], cwd=root, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError("Cannot verify the original CPU lane: "+result.stderr.strip())
    if result.stdout.strip():
        raise RuntimeError("Original CPU allocations are still active; no recovery started:\n"+result.stdout.strip())
    attempts = [read_json(path) for path in Path(source_plan).parent.glob("stages/cpu_*/attempt_*/client_result.json")]
    if not any(item.get("returncode", 0) != 0 for item in attempts):
        raise RuntimeError("No recorded original CPU failure; review before starting an independent recovery controller.")
    return {"checked_utc": datetime.now(timezone.utc).isoformat(), "original_cpu_allocations_active": False,
            "original_failed_attempts": sum(item.get("returncode", 0) != 0 for item in attempts)}


def recovery_command(plan, plan_path, attempt, case_id):
    resource = plan["resources"]
    return ["srun", "--account=finm32800", "--partition=caslake", "--nodes=1", "--ntasks=1",
            f"--cpus-per-task={resource['cpus']}", f"--mem={resource['memory']}", f"--time={resource['time']}",
            "--job-name="+cpu_job_name(plan, plan["cases"][case_id]), "--chdir="+plan["project_root"],
            plan["python"], "-u", str(Path(plan["project_root"])/"scripts/recover_cpu_models.py"),
            "--worker", "--plan", str(plan_path), "--attempt", str(attempt), "--case", str(case_id)]


def execute_cpu_case(plan_path, root, case_id, *, resume=False, run=subprocess.run, sleep=time.sleep):
    plan = validate_cpu_plan(plan_path, root)
    case = plan["cases"][case_id]
    stage = Path(plan_path).parent/"stages"/f"cpu_{case_id:04d}"
    stage.mkdir(parents=True, exist_ok=True)
    done = stage/"complete.json"
    completed = find_completed(plan, root, case)
    if done.exists():
        value = read_json(done)
        if completed is None or str(completed) != value["output_report"] or file_sha256(completed) != value["output_report_sha256"]:
            raise ValueError("CPU recovery completion differs from its current forecast artifacts.")
        return value
    user = os.environ.get("USER") or getpass.getuser()
    while True:
        names = [cpu_job_name(plan, case), cpu_job_name(plan, case, "p12d-")]
        queue = run(["squeue", "-h", "-u", user, "--name", ",".join(names), "-o", "%i|%T"],
                    cwd=root, capture_output=True, text=True, timeout=30)
        if queue.returncode:
            raise RuntimeError("Cannot reconcile an existing CPU allocation: "+queue.stderr.strip())
        if not queue.stdout.strip():
            break
        print(f"Waiting for an existing {case['model']} allocation: {queue.stdout.strip()}", flush=True)
        sleep(15)
    completed = find_completed(plan, root, case)
    if completed is not None:
        value = {"complete": True, "case": case, "reused_existing_forecast": True,
                 "output_report": str(completed), "output_report_sha256": file_sha256(completed)}
        write_new(done, value)
        print(f"CPU_RECOVERY_REUSED: {case['model']} {case['year']}", flush=True)
        return value
    previous = list(stage.glob("attempt_*/launch.json"))
    if previous and not resume:
        raise RuntimeError("An unfinished CPU recovery attempt requires --resume after review; old logs retained.")
    attempt = stage/("attempt_"+uuid.uuid4().hex)
    attempt.mkdir()
    command = recovery_command(plan, plan_path, attempt, case_id)
    write_new(attempt/"launch.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "case": case, "command": command})
    env = os.environ.copy()
    threads = str(plan["resources"]["cpus"])
    env.update({"OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads})
    log = attempt/"worker.log"
    print(f"CPU_RECOVERY_STAGE_STARTED: {case}; log={log}", flush=True)
    with log.open("xb") as stream:
        result = run(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    write_new(attempt/"client_result.json", {"returncode": result.returncode, "finished_utc": datetime.now(timezone.utc).isoformat()})
    if result.returncode:
        with log.open(encoding="utf-8", errors="replace") as stream:
            tail = "".join(deque(stream, maxlen=30)).strip()
        raise RuntimeError(f"CPU recovery failed: {case}; log={log}\n{tail}")
    result = read_json(attempt/"worker_result.json")
    completed = find_completed(plan, root, case)
    if (not result.get("complete") or completed is None or result.get("output_report") != str(completed)
            or result.get("output_report_sha256") != file_sha256(completed)):
        raise ValueError("CPU worker did not complete its frozen model/data case.")
    value = {"complete": True, "case": case, "output_report": str(completed),
             "output_report_sha256": file_sha256(completed), "slurm_job_id": result["slurm_job_id"]}
    write_new(done, value)
    print(f"CPU_RECOVERY_STAGE_COMPLETED: {case}; job={value['slurm_job_id']}", flush=True)
    return value
