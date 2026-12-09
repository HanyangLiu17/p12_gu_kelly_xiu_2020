"""Additive GPU-only recovery of explicitly failed neural model-years.

Default is a read-only plan. --start requests one detached controller; no
ordinary CPU job, frozen implementation, statistical rule or accepted result
is modified. Failed cases use a separately versioned numerical implementation;
previous valid forecasts remain accepted and old checkpoint files are retained.
"""
from __future__ import annotations
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import accelerate_history as history
from gkx.artifacts import file_sha256, signature
from gkx.slurm_submission import read_json, submission_lock, write_new

DEFAULT_PLAN = ROOT / "_output/accelerated_history/e782906c10903b3d9437b3b3/plan.json"


def now():
    return datetime.now(timezone.utc)


def rescue_hashes():
    names = ["src/gkx/neural_rescue_runs.py", "src/gkx/neural_state_rescue.py", "scripts/evaluate_rescued_b.py"]
    return {name: file_sha256(ROOT / name) for name in names}


def completed_case(plan, case, verify=False):
    from gkx.neural_rescue_runs import matching_forecasts
    matches = matching_forecasts(ROOT, plan["panel_identity"], plan["protocol_sha256"], **case)
    if not matches:
        return None
    if verify:
        from gkx.forecast_lineage import verify_forecast
        verify_forecast(*matches[0])
    return matches[0][0]


def actual_status(plan):
    from gkx.neural_rescue_runs import status
    return status(plan)


def target_cases(plan, snapshot):
    allowed = {(c["year"], c["model"]) for c in plan["cases"] if c["model"].startswith("NN")}
    failed = {(c["year"], c["model"]) for c in snapshot.get("failed_cases", [])}
    priority = {(1990, "NN5"): 0, (2024, "NN5"): 1}
    ordered = sorted(allowed & failed, key=lambda c: (priority.get(c, 2), c[0], c[1]))
    return [{"year": year, "model": model} for year, model in ordered
            if not completed_case(plan, {"year": year, "model": model}, verify=True)]


def job_name(spec, case):
    return "p12nnr-" + signature({"main": spec["main_plan_sha256"], "case": case})[:12]


def gpu_slots(jobs, inflight_names, capacity):
    external = sum("gpu" in j["partition"] and j["name"] not in inflight_names for j in jobs)
    return max(0, min(capacity, 12 - external))


def failure_kind(text):
    upper = text.upper()
    if any(token in upper for token in ["TIME LIMIT", "NODE_FAIL", "PREEMPTED", "NODE FAILURE"]):
        return "transient"
    if "ASSERTIONERROR" in upper or "NOT EQUAL TO TOLERANCE" in upper:
        return "assertion"
    if "OUT OF MEMORY" in upper or "OUT_OF_MEMORY" in upper or "OOM" in upper:
        return "memory"
    if "NONFINITE" in upper:
        return "nonfinite"
    if "FROZEN" in upper or "IDENTITY" in upper:
        return "identity"
    return "other"


def prepare(args):
    plan = history.validate_plan(args.plan)
    snapshots = list(args.plan.parent.glob("snapshot_*.json"))
    if not snapshots:
        raise ValueError("The main controller has no failure snapshot.")
    snapshot_path = max(snapshots, key=lambda p: p.stat().st_mtime)
    jobs = history.queued_jobs()
    project_gpu_names = {history.job_name(plan, c) for c in plan["cases"] if c["model"].startswith("NN")}
    if any("gpu" in j["partition"] and (j["name"] in project_gpu_names or j["name"].startswith("p12nnr-")) for j in jobs):
        raise ValueError("Project GPU work is still active/queued; inspect it before starting a recovery lane.")
    targets = target_cases(plan, read_json(snapshot_path))
    if not targets:
        return {"status": "nothing_to_rescue", "main_plan": str(args.plan)}
    spec = {"main_plan": str(args.plan.resolve()), "main_plan_sha256": file_sha256(args.plan),
            "script_sha256": file_sha256(__file__), "rescue_code": rescue_hashes(), "targets": targets, "gpu_jobs": args.gpu_jobs,
            "memory": args.memory, "hours": args.hours, "source_snapshot": str(snapshot_path),
            "deadline": plan["deadline"], "max_checkpoint_retries": 1,
            "pilot_concurrency": 1, "pilot_cases": targets[:2], "same_failure_stop": 2,
            "checkpoint_policy": "new versioned scope; all ten candidates retrained; old scopes retained"}
    key = signature({k: v for k, v in spec.items() if k != "source_snapshot"})[:24]
    directory = ROOT / "_output/neural_rescue" / key
    spec.update({"spec_path": str(directory / "spec.json"), "session": "p12nnrescue_" + key[:16],
                 "lock_key": plan["semantic_key"], "status": "ready"})
    return spec


def validate_spec(path):
    spec = read_json(path)
    if (spec["script_sha256"] != file_sha256(__file__) or spec["main_plan_sha256"] != file_sha256(spec["main_plan"])
            or spec["rescue_code"] != rescue_hashes()):
        raise ValueError("Recovery source/parent plan changed; do not edit a live recovery checkout.")
    return spec, history.validate_plan(Path(spec["main_plan"]))


def allocation(spec, plan, case, attempt):
    seconds = min(spec["hours"] * 3600, int((datetime.fromisoformat(spec["deadline"]) - now()).total_seconds()) - 1200)
    seconds = seconds // 60 * 60
    if seconds < 300:
        raise ValueError("Deadline reserve reached; no new allocation requested.")
    duration = f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:00"
    command = history.allocation_command(plan, case, attempt, duration)
    command = ["--job-name=" + job_name(spec, case) if x.startswith("--job-name=") else
               "--mem=" + spec["memory"] if x.startswith("--mem=") else x for x in command]
    command[command.index(str(Path(history.__file__).resolve()))] = str(Path(__file__).resolve())
    return command + ["--spec", spec["spec_path"]]


def run_case(spec, plan, case):
    output = completed_case(plan, case, verify=True)
    if output:
        return {"case": case, "complete": True, "output_report": str(output), "reused": True}
    attempt = Path(spec["spec_path"]).parent / "cases" / f"{case['year']}_{case['model']}" / ("attempt_" + uuid.uuid4().hex)
    attempt.mkdir(parents=True)
    command = allocation(spec, plan, case, attempt)
    write_new(attempt / "launch.json", {"case": case, "command": command, "created_utc": now().isoformat()})
    log = attempt / "worker.log"
    env = {**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    with log.open("xb") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    output = completed_case(plan, case, verify=True)
    with log.open(errors="replace") as stream:
        tail = "".join(deque(stream, maxlen=80))
    value = {"case": case, "complete": output is not None, "returncode": result.returncode,
             "output_report": str(output) if output else None, "worker_log": str(log),
             "failure_kind": None if output else failure_kind(tail), "log_tail": tail if not output else "",
             "finished_utc": now().isoformat()}
    write_new(attempt / "client_result.json", value)
    return value


def journal(directory, value):
    temporary = directory / ("latest_" + uuid.uuid4().hex + ".tmp")
    write_new(temporary, value)
    os.replace(temporary, directory / "latest.json")
    with (directory / "journal.jsonl").open("a") as stream:
        stream.write(json.dumps(value) + "\n")
    print(json.dumps(value), flush=True)


def main_lock_free(plan):
    try:
        with submission_lock(ROOT / "_output/deadline_controller_locks" / (plan["semantic_key"] + ".lock")):
            return True
    except RuntimeError:
        return False


def controller(spec_path):
    spec, plan = validate_spec(spec_path)
    directory = Path(spec_path).parent
    locks = ROOT / "_output/neural_rescue_locks"
    locks.mkdir(parents=True, exist_ok=True)
    with submission_lock(locks / (spec["lock_key"] + ".lock")):
        completed, failed, inflight, retries, kinds = set(), set(), {}, Counter(), Counter()
        results, pilot_passed, stopped = [], False, False
        pilot_keys = {history.case_key(c) for c in spec["pilot_cases"]}
        with ThreadPoolExecutor(max_workers=spec["gpu_jobs"]) as pool:
            while True:
                validate_spec(spec_path)
                for future, case in list(inflight.items()):
                    if not future.done():
                        continue
                    del inflight[future]
                    try:
                        value = future.result()
                    except Exception as error:
                        value = {"case": case, "complete": False, "failure_kind": "other", "error": f"{type(error).__name__}: {error}"}
                    results.append(value)
                    key = history.case_key(case)
                    if value["complete"]:
                        completed.add(key)
                        pilot_passed = pilot_keys <= completed
                    elif value["failure_kind"] == "transient" and retries[key] < spec["max_checkpoint_retries"]:
                        retries[key] += 1
                    else:
                        failed.add(key)
                        kinds[value["failure_kind"]] += 1
                        if key in pilot_keys or kinds[value["failure_kind"]] >= spec["same_failure_stop"]:
                            stopped = True
                active = {history.case_key(c) for c in inflight.values()}
                ready = [c for c in spec["targets"] if history.case_key(c) not in completed | failed | active]
                before_cutoff = (datetime.fromisoformat(spec["deadline"]) - now()).total_seconds() > 1200
                capacity = spec["gpu_jobs"] if pilot_passed else spec["pilot_concurrency"]
                slots = gpu_slots(history.queued_jobs(), {job_name(spec, c) for c in inflight.values()}, capacity) - len(inflight)
                if not stopped and before_cutoff:
                    for case in ready[:max(0, slots)]:
                        inflight[pool.submit(run_case, spec, plan, case)] = case
                value = {"created_utc": now().isoformat(), "target_count": len(spec["targets"]), "completed": len(completed),
                         "failed": len(failed), "active": list(inflight.values()), "pilot_passed": pilot_passed,
                         "pilot_cases": spec["pilot_cases"], "pilot_completed": len(pilot_keys & completed),
                         "stopped_same_failure": stopped, "failure_kinds": dict(kinds), "recent_results": results[-2:]}
                journal(directory, value)
                if not inflight and (not ready or stopped or not before_cutoff):
                    break
                time.sleep(30)
        actual = actual_status(plan)
        final = {"finished_utc": now().isoformat(), "actual_coverage": actual, "results": results,
                 "ready_for_evaluation": actual["complete"], "main_controller_lock_free": main_lock_free(plan),
                 "evaluation_submitted": False, "note": "Main controller and its evaluation remain untouched."}
        if len(completed) == len(spec["targets"]):
            final["finalizer"] = start_finalizer(spec, plan)
        write_new(directory / "controller_end.json", final)
        journal(directory, final)


def finalizer_directory(plan):
    return ROOT / "_output/rescue_finalization" / plan["semantic_key"]


def verified_runs(plan):
    runs = {}
    for case in plan["cases"]:
        path = completed_case(plan, case, verify=True)
        if path is None:
            return None
        runs[history.case_key(case)] = Path(path)
    return runs


def verified_tables(plan, runs):
    """Existing tables qualify only for this exact complete forecast lineage."""
    expected = set(runs)
    for path in (ROOT / "_output/b_tables").glob("*/complete.json"):
        report = read_json(path)
        if (not report.get("complete") or report.get("panel_identity") != plan["panel_identity"]
                or report.get("protocol_sha256") != plan["protocol_sha256"]):
            continue
        lineage = report.get("annual_runs", [])
        if len(lineage) != len(expected) or {(r["year"], r["model"]) for r in lineage} != expected:
            continue
        if any(Path(r["completion_report"]).resolve() != runs[(r["year"], r["model"])].resolve()
               or r.get("report_sha256") != file_sha256(r["completion_report"]) for r in lineage):
            continue
        outputs = report.get("outputs_sha256", {})
        if not outputs or set(outputs) != {p.name for p in path.parent.glob("*.csv")}:
            raise ValueError("Matching table completion has an incomplete CSV manifest.")
        for name, sha in outputs.items():
            if Path(name).name != name or not name.endswith(".csv") or file_sha256(path.parent / name) != sha:
                raise ValueError("Matching completed table CSV changed: " + name)
        return path
    return None


def start_finalizer(spec, plan):
    directory = finalizer_directory(plan)
    directory.mkdir(parents=True, exist_ok=True)
    with submission_lock(directory / "launch.lock"):
        intent = directory / "launch_intent.json"
        if intent.exists():
            return {"status": "already_recorded", "intent": read_json(intent)}
        value = {"spec": spec["spec_path"], "session": "p12nnfinal_" + plan["semantic_key"][:16],
                 "host": socket.gethostname(), "created_utc": now().isoformat()}
        write_new(intent, value)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--finalize", "--spec", spec["spec_path"]]
        body = "set -e\nmodule load python\nexec " + shlex.join(command)
        shell = "exec /bin/bash -l -c " + shlex.quote(body) + " >> " + shlex.quote(str(directory / "finalizer.log")) + " 2>&1"
        subprocess.run(["tmux", "new-session", "-d", "-s", value["session"], "-c", str(ROOT), shell], check=True)
        return {"status": "launch_requested", **value}


def finalize(spec_path):
    spec, plan = validate_spec(spec_path)
    directory = finalizer_directory(plan)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory.parent / (plan["semantic_key"] + ".lock")
    with submission_lock(lock):
        while now() < datetime.fromisoformat(spec["deadline"]):
            try:
                validate_spec(spec_path)
                actual = actual_status(plan)
                if not actual["complete"]:
                    journal(directory, {"created_utc": now().isoformat(), "status": "waiting_for_forecasts", "coverage": actual})
                    time.sleep(120)
                    continue
                runs = verified_runs(plan)
                if runs is None:
                    raise ValueError("Complete coverage changed before final artifact verification.")
                existing = verified_tables(plan, runs)
                if existing is not None:
                    journal(directory, {"created_utc": now().isoformat(), "status": "complete", "table_report": str(existing), "reused": True})
                    return
                from gkx.neural_rescue_runs import RESCUE_SOLVER
                has_rescued = any(read_json(p)["identity"].get("solver") == RESCUE_SOLVER for p in runs.values())
                if not has_rescued and not main_lock_free(plan):
                    journal(directory, {"created_utc": now().isoformat(), "status": "waiting_for_main_evaluation"})
                    time.sleep(120)
                    continue
                intent = directory / "evaluation_intent.json"
                if intent.exists():
                    journal(directory, {"created_utc": now().isoformat(), "status": "evaluation_outcome_needs_review", "intent": str(intent)})
                    return
                command = ["srun", "--account=finm32800", "--partition=caslake", "--nodes=1", "--ntasks=1",
                           "--cpus-per-task=8", "--mem=64G", "--time=02:00:00", "--job-name=p12rescue-evaluate",
                           "--chdir=" + str(ROOT), plan["gpu_python"], "-u", str(ROOT / "scripts/evaluate_rescued_b.py"),
                           "--panel-job", str(plan["panel_job"])]
                write_new(intent, {"created_utc": now().isoformat(), "command": command, "new_solver_prevents_old_main_auto_evaluation": has_rescued})
                journal(directory, {"created_utc": now().isoformat(), "status": "evaluation_requested", "command": command})
                with (directory / "evaluation.log").open("xb") as stream:
                    result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                tables = verified_tables(plan, runs)
                if result.returncode or tables is None:
                    raise RuntimeError("Allocated evaluation failed or produced no verified complete tables; inspect evaluation.log.")
                journal(directory, {"created_utc": now().isoformat(), "status": "complete", "table_report": str(tables), "reused": False})
                return
            except Exception as error:
                journal(directory, {"created_utc": now().isoformat(), "status": "needs_review", "error": f"{type(error).__name__}: {error}"})
                if (directory / "evaluation_intent.json").exists():
                    return  # Never resubmit an uncertain evaluation automatically.
                time.sleep(120)
        journal(directory, {"created_utc": now().isoformat(), "status": "deadline_reached_without_complete_tables"})


def launch(spec):
    if spec["status"] != "ready":
        return spec
    directory = Path(spec["spec_path"]).parent
    directory.mkdir(parents=True, exist_ok=True)
    locks = ROOT / "_output/neural_rescue_locks"
    locks.mkdir(parents=True, exist_ok=True)
    with submission_lock(locks / (spec["lock_key"] + "_launch.lock")):
        intent = directory / "launch_intent.json"
        if intent.exists():
            return {"status": "already_recorded", "intent": read_json(intent)}
        with submission_lock(locks / (spec["lock_key"] + ".lock")):
            pass
        write_new(Path(spec["spec_path"]), spec)
        value = {"created_utc": now().isoformat(), "host": socket.gethostname(), "session": spec["session"], "spec": spec["spec_path"]}
        write_new(intent, value)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--controller", "--spec", spec["spec_path"]]
        body = "set -e\nmodule load python\nexec " + shlex.join(command)
        shell = "exec /bin/bash -l -c " + shlex.quote(body) + " >> " + shlex.quote(str(directory / "controller.log")) + " 2>&1"
        subprocess.run(["tmux", "new-session", "-d", "-s", spec["session"], "-c", str(ROOT), shell], check=True)
        return {"status": "launch_requested", **value, "target_count": len(spec["targets"])}


def worker(args, spec, plan):
    """The original case lock and input plan, with an explicit new NN solver."""
    case = {"year": args.year, "model": args.model}
    if (case not in spec["targets"] or args.plan.resolve() != Path(spec["main_plan"]).resolve()
            or args.attempt is None or not args.attempt.resolve().is_relative_to(Path(spec["spec_path"]).parent.resolve())):
        raise ValueError("Recovery worker is outside its exact parent/case/attempt scope.")
    job = os.environ.get("SLURM_JOB_ID")
    if (not job or "login" in socket.gethostname().lower() or sys.executable != plan["gpu_python"]
            or int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) != 4):
        raise RuntimeError("Recovery requires the frozen CUDA Python and an allocated four-CPU GPU task.")
    key = signature({"panel_report_sha256": plan["panel_report_sha256"],
                     "protocol_sha256": plan["protocol_sha256"], **case})
    locks = ROOT / "_output/model_case_locks"
    locks.mkdir(parents=True, exist_ok=True)
    with submission_lock(locks / (key + ".lock")):
        output = completed_case(plan, case, verify=True)
        if output is None:
            from gkx.neural_rescue_runs import run_annual_rescue
            stage = read_json(plan["input_receipt"])
            write_new(args.attempt / "worker_started.json", {"case": case, "slurm_job_id": job,
                       "spec": spec["spec_path"], "rescue_code": spec["rescue_code"], "created_utc": now().isoformat()})
            output = run_annual_rescue(stage["panel_report"], stage["inputs_report"], **case,
                protocol_path=plan["protocol_file"], output_root=ROOT / "_output/annual_models", threads=4,
                progress=lambda value: print(value, flush=True))
        accepted = completed_case(plan, case, verify=True)
        if accepted is None or Path(accepted).resolve() != Path(output).resolve():
            raise ValueError("Recovery output did not pass the composite forecast lineage checks.")
        write_new(args.attempt / "worker_result.json", {"complete": True, "case": case, "slurm_job_id": job,
                   "output_report": str(output), "output_report_sha256": file_sha256(output)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--gpu-jobs", type=int, choices=range(1, 13), default=4)
    parser.add_argument("--hours", type=int, choices=range(1, 25), default=8)
    parser.add_argument("--memory", choices=["48G", "64G", "96G"], default="64G")
    parser.add_argument("--year", type=int)
    parser.add_argument("--model", choices=[f"NN{i}" for i in range(1, 6)])
    parser.add_argument("--attempt", type=Path)
    mode = parser.add_mutually_exclusive_group()
    for option in ["start", "status", "controller", "worker", "finalize"]:
        mode.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    if args.worker:
        spec, plan = validate_spec(args.spec)
        worker(args, spec, plan)
    elif args.controller:
        controller(args.spec)
    elif args.finalize:
        finalize(args.spec)
    elif args.status:
        paths = [args.spec] if args.spec else sorted((ROOT / "_output/neural_rescue").glob("*/spec.json"))
        for path in paths:
            latest = path.parent / "latest.json"
            print(json.dumps({"spec": str(path), "state": read_json(latest) if latest.exists() else "not yet started"}, indent=2))
    else:
        spec = prepare(args)
        print(json.dumps(launch(spec) if args.start else spec, indent=2))


if __name__ == "__main__":
    main()
