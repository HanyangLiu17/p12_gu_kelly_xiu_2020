"""Bounded direct Slurm allocations; model/data estimators are unchanged."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import uuid

from .artifacts import file_sha256, signature
from .slurm_submission import read_json, write_new

CPU_MODELS = ("OLS-3+H", "PLS", "PCR", "ENet+H", "OLS+H", "GLM+H", "RF", "GBRT+H")
GPU_MODELS = ("NN1", "NN2", "NN3", "NN4", "NN5")
RESOURCES = {"inputs": {"partition": "caslake", "cpus": 1, "memory": "24G", "time": "02:00:00"},
             "cpu": {"partition": "caslake", "cpus": 8, "memory": "64G", "time": "12:00:00"},
             "gpu": {"partition": "gpu", "cpus": 4, "memory": "32G", "time": "12:00:00"}}


def validate_plan(plan_path, root):
    plan = read_json(plan_path)
    if plan.get("source_origin") != "original_wrds_rebuild":
        raise ValueError("Direct runs require the original-WRDS rebuild.")
    for name, sha in plan["frozen_code"].items():
        if file_sha256(Path(root)/name) != sha:
            raise ValueError(f"Implementation changed after this direct run was planned: {name}")
    for name in ["panel_report", "protocol_file", "gpu_environment_report"]:
        if file_sha256(plan[name]) != plan[f"{name}_sha256"]:
            raise ValueError(f"Frozen direct-run input changed: {name}")
    return plan


def write_immutable(path, value):
    if Path(path).exists():
        if read_json(path) != value:
            raise ValueError(f"An immutable run-set differs: {path}")
    else:
        write_new(path, value)


def srun_command(plan, kind, name, worker_args):
    resource = plan["resources"][kind]
    command = ["srun", "--account=finm32800", f"--partition={resource['partition']}", "--nodes=1", "--ntasks=1",
               f"--cpus-per-task={resource['cpus']}", f"--mem={resource['memory']}", f"--time={resource['time']}",
               f"--job-name={name}", f"--chdir={plan['project_root']}"]
    if kind == "gpu":
        command.append("--gres=gpu:1")
    command += [plan["gpu_python"] if kind == "gpu" else plan["cpu_python"], "-u",
                str(Path(plan["project_root"])/"scripts/direct_worker.py"), *worker_args]
    return command


def check_worker_result(result_path, plan, case=None):
    value = read_json(result_path)
    if not value.get("complete") or value.get("panel_identity") != plan["panel_identity"]:
        raise ValueError(f"Direct worker did not complete for this panel: {result_path}")
    output = Path(value["output_report"])
    if file_sha256(output) != value["output_report_sha256"]:
        raise ValueError(f"Worker output report changed: {output}")
    report = read_json(output)
    if case is None:
        if not report.get("complete") or Path(report["panel_report"]).resolve() != Path(plan["panel_report"]).resolve():
            raise ValueError("Direct input receipt is incomplete or identifies another panel.")
        data = read_json(report["inputs_report"])
        if not data.get("complete") or data["identity"]["panel_identity"] != plan["panel_identity"]:
            raise ValueError("Direct inputs identify another data snapshot.")
    else:
        identity = report.get("identity", {})
        expected = {"panel_identity": plan["panel_identity"], "protocol_sha256": plan["protocol_file_sha256"], **case}
        if (not report.get("complete") or not report.get("formal_run")
                or report.get("source_origin") != "original_wrds_rebuild"
                or any(identity.get(key) != expected_value for key, expected_value in expected.items())
                or identity.get("code") != plan["model_code"]):
            raise ValueError("Model worker completion differs from its frozen case/data/protocol.")
    return value


def execute_stage(plan_path, root, kind, key, *, case=None, run_set=None, case_id=None, resume=False, run=subprocess.run, sleep=time.sleep):
    plan = validate_plan(plan_path, root)
    directory = Path(plan_path).parent/"stages"/key
    directory.mkdir(parents=True, exist_ok=True)
    done = directory/"complete.json"
    if done.exists():
        saved = read_json(done)
        return check_worker_result(saved["worker_result"], plan, case)
    name = "p12d-"+signature({"panel": plan["panel_identity"], "protocol": plan["protocol_file_sha256"],
                              "kind": kind, "case": case})[:16]
    user = os.environ.get("USER") or getpass.getuser()
    while True:
        queue = run(["squeue", "-h", "-u", user, "--name", name, "-o", "%i|%T"],
                    cwd=root, capture_output=True, text=True, timeout=30)
        if queue.returncode:
            raise RuntimeError("Cannot reconcile a direct allocation: "+queue.stderr.strip())
        if not queue.stdout.strip():
            break
        print(f"Waiting for the existing allocation for {key}: {queue.stdout.strip()}", flush=True)
        sleep(15)
    previous = sorted(directory.glob("attempt_*/launch.json"))
    for launch in previous:
        result_path = launch.parent/"worker_result.json"
        if result_path.exists() and read_json(result_path).get("complete"):
            value = check_worker_result(result_path, plan, case)
            write_new(done, {"worker_result": str(result_path), "complete": True})
            return value
    if previous and not resume:
        raise RuntimeError(f"An unfinished direct attempt for {key} requires --resume after review; prior logs retained.")
    attempt = directory/("attempt_"+uuid.uuid4().hex)
    attempt.mkdir()
    args = ["--plan", str(plan_path), "--attempt", str(attempt), "--kind", kind]
    if case is not None:
        args += ["--run-set", str(run_set), "--case", str(case_id)]
    command = srun_command(plan, kind, name, args)
    write_new(attempt/"launch.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "command": command,
                                      "case": case, "job_name": name})
    env = os.environ.copy()
    threads = str(plan["resources"][kind]["cpus"])
    env.update({"OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads,
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    log = attempt/"worker.log"
    print(f"DIRECT_STAGE_STARTED: {key}; Slurm name={name}; log={log}", flush=True)
    with log.open("xb") as stream:
        result = run(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    write_new(attempt/"client_result.json", {"returncode": result.returncode, "finished_utc": datetime.now(timezone.utc).isoformat()})
    if result.returncode:
        with log.open(encoding="utf-8", errors="replace") as stream:
            tail = "".join(deque(stream, maxlen=35)).strip()
        raise RuntimeError(f"Direct stage {key} failed with code {result.returncode}; log={log}\n{tail}")
    value = check_worker_result(attempt/"worker_result.json", plan, case)
    write_new(done, {"worker_result": str(attempt/"worker_result.json"), "complete": True})
    print(f"DIRECT_STAGE_COMPLETED: {key}; job={value['slurm_job_id']}", flush=True)
    return value


def run_lanes(cases, execute, limits=None):
    """Submit only as workers free up; a lane stops new work after a failure."""
    limits = {"cpu": 2, "gpu": 1} if limits is None else limits
    results, errors = [], []
    lock = threading.Lock()
    queues = {kind: deque(values) for kind, values in cases.items()}
    failed = {kind: threading.Event() for kind in cases}

    def worker(kind):
        while not failed[kind].is_set():
            with lock:
                if not queues[kind] or failed[kind].is_set():
                    return
                case = queues[kind].popleft()
            try:
                value = execute(kind, case)
                with lock:
                    results.append(value)
            except Exception as error:
                with lock:
                    errors.append({"kind": kind, "case": case, "error": str(error)})
                failed[kind].set()
                return

    with ThreadPoolExecutor(max_workers=sum(limits.values())) as executor:
        futures = [executor.submit(worker, kind) for kind in cases for _ in range(limits[kind])]
        for future in futures:
            future.result()
    return results, errors
