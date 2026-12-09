"""Bounded, model-independent full-history scheduling without altering live code.

This is additive: existing controllers, estimators, protocols and receipts are
not edited. One failed case cannot stop unrelated models. Annual cases run
independently; an optional resource gate waits only for each model's own pilot.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone, timedelta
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
from gkx.deadline_lineage import SOLVERS, matching_forecasts, verify_forecast
from gkx.direct_runs import CPU_MODELS, GPU_MODELS, write_immutable
from gkx.slurm_submission import read_json, submission_lock, write_new
from gkx.training_inputs import PanelSnapshot
from start_direct_pilot import FROZEN_FILES, unique

ADDED = ["scripts/accelerate_history.py", "scripts/evaluate_accelerated_b.py",
         "src/gkx/deadline_lineage.py", "src/gkx/deadline_runs.py", "src/gkx/deadline_boosting.py",
         "src/gkx/deadline_neural.py"]
EXTRA = ["src/gkx/huber_irls.py", "src/gkx/fast_huber_runs.py", "src/gkx/huber_cached.py",
         "src/gkx/forecast_lineage.py", "src/gkx/numerical_protocols.py",
         "src/gkx/glm_lineage.py", "src/gkx/glm_checkpointing.py", "src/gkx/glm_checkpoint_runs.py"]


def now():
    return datetime.now(timezone.utc)


def kind(case):
    return "gpu" if case["model"] in GPU_MODELS else "cpu"


def case_key(case):
    return case["year"], case["model"]


def job_name(plan, case):
    return "p12fast-"+signature({"panel": plan["panel_identity"],
        "protocol": plan["protocol_sha256"], "case": case})[:12]


def ordered_cases(last_year):
    # Start expensive GLM cases early; waiting for a serial pilot would leave
    # no time to run the independent later-year fits before the deadline.
    cases = [{"year": y, "model": m} for y in range(1987, last_year+1)
             for m in [*CPU_MODELS, *GPU_MODELS]]
    return sorted(cases, key=lambda c: (c["model"] != "GLM+H", c["year"]))


def eligible_cases(cases, completed, active, failed, require_pilot=False):
    ready_models = {model for year, model in completed if year == 1987}
    return [c for c in cases if case_key(c) not in completed | active | failed
            and (not require_pilot or c["year"] == 1987 or c["model"] in ready_models)]


def queued_jobs():
    result = subprocess.run(["squeue", "--array", "-h", "-u", os.environ.get("USER") or getpass.getuser(),
        "-o", "%i|%j|%P|%T"], capture_output=True, text=True, timeout=30, check=True)
    jobs = []
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) != 4:
            raise ValueError("Unexpected scheduler output; refusing duplicate submissions.")
        jobs.append(dict(zip(["id", "name", "partition", "state"], fields)))
    return jobs


def clear_obsolete_arrays(plan, run=subprocess.run):
    """Release only the two verified dead-dependency arrays from the failed input run."""
    expected = {"64602122": "p12-annual-cpu", "64602124": "p12-annual-gpu"}
    result = run(["squeue", "--array", "-h", "-j", ",".join(expected),
                  "-o", "%i|%j|%u|%T|%r"], capture_output=True, text=True, timeout=30)
    if result.returncode and "invalid job id" not in result.stderr.lower():
        raise RuntimeError("Cannot inspect old dependency arrays; no job cancelled: "+result.stderr.strip())
    owner = os.environ.get("USER") or getpass.getuser()
    rows = {key: [] for key in expected}
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) != 5:
            raise ValueError("Unexpected dependency-array query; no job cancelled.")
        identifier, name, user, state, reason = fields
        base = identifier.split("_", 1)[0]
        if base not in expected or name != expected[base] or user != owner:
            raise ValueError("The old-array query returned another job/owner; no job cancelled.")
        rows[base].append((state, reason))
    cancelled = []
    for identifier, values in rows.items():
        if values and all(state == "PENDING" and reason == "DependencyNeverSatisfied" for state, reason in values):
            cancel = run(["scancel", identifier], capture_output=True, text=True, timeout=30)
            if cancel.returncode:
                raise RuntimeError("Failed to release obsolete pending array "+identifier+": "+cancel.stderr.strip())
            cancelled.append(identifier)
    write_new(Path(plan["plan_path"]).parent/f"obsolete_array_review_{uuid.uuid4().hex}.json",
              {"checked_utc": now().isoformat(), "cancelled_pending_arrays": cancelled,
               "running_jobs_cancelled": False, "query": result.stdout})
    print("OBSOLETE_PENDING_ARRAYS_RELEASED: "+json.dumps(cancelled), flush=True)
    return cancelled


def external_cases(plan, jobs):
    """Recognize both started recovery workers and queued legacy job names."""
    active = set()
    ids = {j["id"] for j in jobs}
    names = {j["name"] for j in jobs}
    for path in (ROOT/"_output/cpu_recovery").glob("*/stages/*/attempt_*/worker_started.json"):
        try:
            value = read_json(path)
        except json.JSONDecodeError:
            continue
        if value.get("panel_identity") == plan["panel_identity"] and str(value.get("slurm_job_id")) in ids:
            if "case" in value:
                active.add(case_key(value["case"]))
    protocols = {plan["protocol_sha256"]}
    for path in (ROOT/"_output/numerical_policies").glob("*/policy.json"):
        value = read_json(path)
        if value.get("base_protocol_sha256") == plan["protocol_sha256"]:
            protocols.add(value["derived_protocol_sha256"])
    for case in plan["cases"]:
        if job_name(plan, case) in names:
            active.add(case_key(case))
        for protocol in protocols:
            direct = "p12d-"+signature({"panel": plan["panel_identity"], "protocol": protocol,
                "kind": kind(case), "case": case})[:16]
            recovery = "p12c-"+signature({"panel": plan["panel_identity"], "protocol": protocol, "case": case})[:16]
            if direct in names or recovery in names:
                active.add(case_key(case))
    return active


def completed_case(plan, case, verify=False):
    slug = case["model"].replace("+", "p").replace("-", "_")
    if not any((ROOT/f"_output/annual_models/{slug}/{case['year']}").glob("*/complete_*.json")):
        return None
    matches = matching_forecasts(ROOT, plan["panel_identity"], plan["protocol_sha256"], **case)
    if not matches:
        return None
    if verify:
        verify_forecast(*matches[0])
    return matches[0][0]


def validate_plan(path):
    plan = read_json(path)
    if Path(plan["project_root"]).resolve() != ROOT:
        raise ValueError("This plan belongs to another checkout.")
    for name, sha in plan["frozen_code"].items():
        if file_sha256(ROOT/name) != sha:
            raise ValueError(f"Frozen source changed: {name}; keep existing workers' checkout intact.")
    for name in ["panel_report", "input_receipt", "protocol_file", "gpu_environment_report", "gpu_probe"]:
        if file_sha256(plan[name]) != plan[name+"_sha256"]:
            raise ValueError("Frozen input changed: "+name)
    return plan


def allocation_command(plan, case, attempt, hours=None):
    resource = plan["resources"][kind(case)]
    command = ["srun", "--account=finm32800", "--partition="+resource["partition"],
        "--nodes=1", "--ntasks=1", "--cpus-per-task="+str(resource["cpus"]),
        "--mem="+resource["memory"], "--time="+(hours or resource["time"]),
        "--job-name="+job_name(plan, case), "--chdir="+str(ROOT)]
    if kind(case) == "gpu":
        command.append("--gres=gpu:1")
    executable = plan["gpu_python"] if kind(case) == "gpu" else plan["cpu_python"]
    return command+[executable, "-u", str(Path(__file__).resolve()), "--worker", "--plan", plan["plan_path"],
                    "--year", str(case["year"]), "--model", case["model"], "--attempt", str(attempt)]


def run_case(plan, case):
    directory = Path(plan["plan_path"]).parent/"cases"/f"{case['year']}_{case['model']}"
    directory.mkdir(parents=True, exist_ok=True)
    attempt = directory/("attempt_"+uuid.uuid4().hex)
    attempt.mkdir()
    remaining = (datetime.fromisoformat(plan["deadline"])-now()).total_seconds()-plan["reserve_minutes"]*60
    if remaining < 300:
        return {"case": case, "complete": False, "deadline_reached": True}
    # Never ask a newly queued job to run for longer than the remaining window.
    seconds = min(plan["hours"]*3600, int(remaining))
    hours = f"{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}"
    command = allocation_command(plan, case, attempt, hours)
    write_new(attempt/"launch.json", {"case": case, "command": command, "created_utc": now().isoformat()})
    env = os.environ.copy()
    threads = str(plan["resources"][kind(case)]["cpus"])
    env.update({"OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads,
                "MKL_NUM_THREADS": threads, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    print(f"HISTORY_CASE_STARTED: {case}; log={attempt/'worker.log'}", flush=True)
    with (attempt/"worker.log").open("xb") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
    output = completed_case(plan, case, verify=True)
    value = {"case": case, "returncode": result.returncode, "complete": output is not None,
             "output_report": str(output) if output else None, "finished_utc": now().isoformat(),
             "worker_log": str(attempt/"worker.log")}
    if not output:
        from collections import deque
        with (attempt/"worker.log").open(errors="replace") as stream:
            value["log_tail"] = "".join(deque(stream, maxlen=15))
    write_new(attempt/"client_result.json", value)
    print(f"HISTORY_CASE_FINISHED: {case}; complete={value['complete']}", flush=True)
    return value


def status(plan):
    completed = {case_key(c) for c in plan["cases"] if completed_case(plan, c)}
    total = len(plan["cases"])
    report = {"complete": len(completed) == total, "completed": len(completed), "expected": total,
        "paper_completed": sum(y <= 2016 for y, _ in completed), "paper_expected": 13*min(30, plan["last_year"]-1986),
        "by_model": {m: {"completed_years": sorted(y for y, model in completed if model == m),
                         "pilot_ready": (1987, m) in completed} for m in [*CPU_MODELS, *GPU_MODELS]},
        "deadline": plan["deadline"], "controller_host": plan["controller_host"], "session": plan["session"]}
    return report


def print_compact_status(plan):
    from collections import deque
    report = status(plan)
    print(f"All model-years: {report['completed']}/{report['expected']}; paper period: "
          f"{report['paper_completed']}/{report['paper_expected']}; deadline={plan['deadline']}")
    for model, values in report["by_model"].items():
        print(f"{model}: {len(values['completed_years'])}/{plan['last_year']-1986} years")
    for job in queued_jobs():
        print("SLURM: "+json.dumps(job))
    logs = sorted(Path(plan["plan_path"]).parent.glob("cases/*NN*/attempt_*/worker.log"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for path in logs[:4]:
        with path.open(errors="replace") as stream:
            tail = deque(stream, maxlen=20)
        events = []
        for line in tail:
            try:
                value = json.loads(line)
            except (ValueError, TypeError):
                continue
            if value.get("phase", "").startswith("neural_"):
                events.append(value)
        print("NN_LOG: "+str(path))
        for value in events[-2:]:
            print(json.dumps(value))


def controller(args):
    plan = validate_plan(args.plan)
    lock = ROOT/"_output/deadline_controller_locks"
    lock.mkdir(parents=True, exist_ok=True)
    with submission_lock(lock/(plan["semantic_key"]+".lock")):
        completed = {case_key(c) for c in plan["cases"] if completed_case(plan, c, verify=True)}
        failed, inflight, errors, retries = set(), {}, [], {}
        if not args.resume:
            previous = list(Path(args.plan).parent.glob("cases/*/attempt_*/launch.json"))
            if previous:
                raise RuntimeError("A previous history attempt exists; use --resume to retain and resume its checkpoints.")
        capacities = plan["concurrency"]
        with ThreadPoolExecutor(max_workers=sum(capacities.values())) as pool:
            while len(completed) < len(plan["cases"]):
                validate_plan(args.plan)
                jobs = queued_jobs()
                for future, case in list(inflight.items()):
                    if not future.done():
                        continue
                    del inflight[future]
                    try:
                        result = future.result()
                    except Exception as error:
                        result = {"case": case, "complete": False, "error": f"{type(error).__name__}: {error}"}
                    key = case_key(case)
                    if result["complete"]:
                        completed.add(key)
                    elif (case["model"] in {"GLM+H", "GBRT+H"} and retries.get(key, 0) < 2
                          and "TIME LIMIT" in result.get("log_tail", "").upper()):
                        retries[key] = retries.get(key, 0)+1
                        print(f"HISTORY_CHECKPOINT_RETRY: {case}; attempt={retries[key]+1}", flush=True)
                    elif result.get("returncode") == 75:
                        # An older worker won the shared case lock; no fit was duplicated.
                        pass
                    else:
                        failed.add(key)
                        errors.append(result)
                active_external = external_cases(plan, jobs)
                # Discover pilot completions from the already running controllers.
                for model in [*CPU_MODELS, *GPU_MODELS]:
                    key = (1987, model)
                    if key not in completed and completed_case(plan, {"year": 1987, "model": model}, verify=True):
                        completed.add(key)
                        failed.discard(key)
                active = {case_key(c) for c in inflight.values()} | active_external
                ready = eligible_cases(plan["cases"], completed, active, failed, plan["require_model_pilot"])
                cutoff = datetime.fromisoformat(plan["deadline"])-timedelta(minutes=plan["reserve_minutes"])
                for lane, capacity in capacities.items():
                    owned_names = {job_name(plan, c) for c in inflight.values()}
                    external_count = sum(("gpu" in j["partition"]) == (lane == "gpu")
                                         for j in jobs if j["name"] not in owned_names)
                    own_count = sum(kind(c) == lane for c in inflight.values())
                    slots = max(0, capacity-own_count-external_count)
                    candidates = [c for c in ready if kind(c) == lane] if now() < cutoff else []
                    for case in candidates[:slots]:
                        future = pool.submit(run_case, plan, case)
                        inflight[future] = case
                snapshot = {"created_utc": now().isoformat(), "completed": len(completed),
                    "expected": len(plan["cases"]), "inflight": list(inflight.values()),
                    "failed_cases": [{"year": y, "model": m} for y, m in sorted(failed)],
                    "unfinished_pilots": [m for m in [*CPU_MODELS, *GPU_MODELS] if (1987, m) not in completed],
                    "external_cases": [{"year": y, "model": m} for y, m in sorted(active_external)]}
                write_new(Path(args.plan).parent/f"snapshot_{uuid.uuid4().hex}.json", snapshot)
                print("HISTORY_PROGRESS: "+json.dumps(snapshot), flush=True)
                if not inflight and (now() >= cutoff or (not ready and not active_external)):
                    break
                time.sleep(30)
        report = {**status(plan), "errors": errors, "finished_utc": now().isoformat()}
        write_new(Path(args.plan).parent/f"controller_end_{uuid.uuid4().hex}.json", report)
        if report["complete"] and not args.no_evaluate:
            # Final evaluation remains an allocated compute task and refuses
            # missing model-years or inconsistent forecast universes.
            command = ["srun", "--account=finm32800", "--partition=caslake", "--nodes=1", "--ntasks=1",
                "--cpus-per-task=8", "--mem=32G", "--time=02:00:00", "--job-name=p12fast-evaluate",
                plan["cpu_python"], "-u", str(ROOT/"scripts/evaluate_accelerated_b.py"), "--panel-job", plan["panel_job"]]
            subprocess.run(command, cwd=ROOT, check=True)
        print("HISTORY_CONTROLLER_FINISHED: "+json.dumps(report), flush=True)


def worker(args):
    plan = validate_plan(args.plan)
    case = {"year": args.year, "model": args.model}
    if case not in plan["cases"] or args.attempt is None:
        raise ValueError("The worker case is outside its immutable plan.")
    if not os.environ.get("SLURM_JOB_ID") or "login" in socket.gethostname().lower():
        raise RuntimeError("Numerical work requires an allocated compute node.")
    executable = plan["gpu_python"] if kind(case) == "gpu" else plan["cpu_python"]
    if sys.executable != executable:
        raise ValueError("The worker Python environment differs from its frozen plan.")
    locks = ROOT/"_output/model_case_locks"
    locks.mkdir(parents=True, exist_ok=True)
    protocols = {plan["protocol_sha256"]}
    if case == {"year": 1987, "model": "OLS+H"}:
        for path in (ROOT/"_output/numerical_policies").glob("*/policy.json"):
            value = read_json(path)
            if value.get("base_protocol_sha256") == plan["protocol_sha256"]:
                protocols.add(value["derived_protocol_sha256"])
    keys = sorted(signature({"panel_report_sha256": plan["panel_report_sha256"],
                            "protocol_sha256": p, **case}) for p in protocols)
    with ExitStack() as stack:
        try:
            for key in keys:
                stack.enter_context(submission_lock(locks/(key+".lock")))
        except RuntimeError:
            print("HISTORY_CASE_ALREADY_LOCKED: no duplicate fitted", flush=True)
            raise SystemExit(75)
        output = completed_case(plan, case, verify=True)
        if output is None:
            if (plan["require_model_pilot"] and case["year"] > 1987
                    and not completed_case(plan, {"year": 1987, "model": case["model"]}, verify=True)):
                raise ValueError("This model's own full-grid pilot has not completed.")
            stage = read_json(plan["input_receipt"])
            threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
            emit = lambda value: print(value, flush=True)
            if case["model"] in SOLVERS:
                from gkx.deadline_runs import run_annual_accelerated
                output = run_annual_accelerated(stage["panel_report"], stage["inputs_report"], **case,
                    protocol_path=plan["protocol_file"], output_root=ROOT/"_output/annual_models",
                    threads=threads, progress=emit)
            elif case["model"] == "ENet+H":
                from gkx.fast_huber_runs import run_huber_annual_fast
                output = run_huber_annual_fast(stage["panel_report"], stage["inputs_report"], **case,
                    protocol_path=plan["protocol_file"], output_root=ROOT/"_output/annual_models",
                    threads=threads, progress=emit)
            else:
                from gkx.model_runs import run_annual
                output = run_annual(stage["panel_report"], stage["inputs_report"], **case,
                    protocol_path=plan["protocol_file"], output_root=ROOT/"_output/annual_models",
                    threads=threads, device="cuda" if kind(case) == "gpu" else "cpu", progress=emit)
        write_new(args.attempt/"worker_result.json", {"complete": True, "case": case,
            "slurm_job_id": os.environ["SLURM_JOB_ID"], "output_report": str(output),
            "output_report_sha256": file_sha256(output)})


def make_plan(args):
    panel_path, _ = unique((ROOT/"_data/panel_prepared").glob("*/panel_complete_*.json"),
        lambda r: str(r.get("slurm_job_id")) == args.panel_job and r.get("ready_for_model_fitting"), "ready panel")
    panel = PanelSnapshot(panel_path)
    audit = read_json(panel.report["formation_audit_report"])
    if not audit.get("passed") or audit.get("panel_identity") != panel.cache.key:
        raise ValueError("The corrected panel's independent formation audit must pass.")
    input_path = ROOT/f"_output/training_inputs/job-{args.inputs_job}.json"
    stage = read_json(input_path)
    if not stage.get("complete") or Path(stage["panel_report"]).resolve() != panel_path.resolve():
        raise ValueError("The existing shared input stage must match this panel.")
    metadata = read_json(stage["inputs_report"])
    if not metadata.get("complete") or metadata["identity"]["panel_identity"] != panel.cache.key:
        raise ValueError("Shared input identity does not match the corrected panel.")
    requirements = {n: file_sha256(ROOT/n) for n in ["requirements-neural-core.txt", "requirements-neural-gpu.txt"]}
    environment_path, environment = unique((ROOT/"_data/environments").glob("gpu_*/complete.json"),
        lambda r: r.get("complete") and r.get("requirements_sha256") == requirements, "verified GPU environment")
    probes = [(p, read_json(p)) for p in (ROOT/"_output/neural_probe").glob("probe_*.json")]
    probes = [(p, r) for p, r in probes if r.get("cuda_verified") and r.get("portable_checkpoint_verified")
              and r.get("python_executable") == environment["python_executable"]]
    if not probes:
        raise ValueError("A real CUDA/portable-checkpoint probe must already have passed.")
    probe_path, probe = probes[-1]
    protocol_path = ROOT/"config/estimation_protocol.json"
    last_year = int(panel.report["last_target_month"][:4])
    if args.end_year is not None and args.end_year != last_year:
        raise ValueError(f"Full replication/update requires every year through {last_year}; no truncated sample accepted.")
    deadline = datetime.fromisoformat(args.deadline)
    if deadline.tzinfo is None or deadline <= now()+timedelta(minutes=30):
        raise ValueError("Use a future deadline with an explicit UTC offset.")
    plan = {"project_root": str(ROOT), "panel_job": args.panel_job, "panel_identity": panel.cache.key,
        "panel_report": str(panel_path), "input_receipt": str(input_path), "protocol_file": str(protocol_path),
        "protocol_sha256": file_sha256(protocol_path), "gpu_environment_report": str(environment_path),
        "gpu_probe": str(probe_path), "gpu_probe_job_id": probe["slurm_job_id"],
        "cpu_python": sys.executable, "gpu_python": environment["python_executable"],
        "concurrency": {"cpu": args.cpu_jobs, "gpu": args.gpu_jobs}, "hours": args.hours,
        "resources": {"cpu": {"partition": "caslake", "cpus": 8, "memory": "64G", "time": f"{args.hours:02d}:00:00"},
                      "gpu": {"partition": "gpu", "cpus": 4, "memory": "48G", "time": f"{args.hours:02d}:00:00"}},
        "deadline": deadline.isoformat(), "reserve_minutes": 20, "last_year": last_year,
        "cases": ordered_cases(last_year), "controller_host": socket.gethostname(),
        "statistical_protocol_unchanged": True, "require_model_pilot": args.require_model_pilot,
        "pilot_policy": ("each model unlocks its own later years" if args.require_model_pilot
                         else "independent years; unchanged experiment; per-case convergence/coverage checks"),
        "authorization": "User requested accelerated full reproduction before 2026-12-10 13:00 Central",
        "frozen_code": {n: file_sha256(ROOT/n) for n in sorted(set(FROZEN_FILES+ADDED+EXTRA))}}
    for name in ["panel_report", "input_receipt", "protocol_file", "gpu_environment_report", "gpu_probe"]:
        plan[name+"_sha256"] = file_sha256(plan[name])
    plan["semantic_key"] = signature({"panel": panel.cache.key, "protocol": plan["protocol_sha256"]})
    key = signature(plan)
    directory = ROOT/"_output/accelerated_history"/key[:24]
    directory.mkdir(parents=True, exist_ok=True)
    plan["session"] = "p12fast_"+key[:16]
    plan["plan_path"] = str(directory/"plan.json")
    write_immutable(directory/"plan.json", plan)
    return plan


def launch(args):
    if not all(shutil.which(x) for x in ["tmux", "srun", "squeue", "sbatch"]):
        raise RuntimeError("Run this launcher on the Midway login node.")
    if not 1 <= args.cpu_jobs <= 64 or not 1 <= args.gpu_jobs <= 12:
        raise ValueError("Use 1-64 CPU cases and 1-12 GPU cases; existing GPU array tasks count toward this limit.")
    plan = make_plan(args)
    print(json.dumps({"plan": plan["plan_path"], "model_year_cases": len(plan["cases"]),
                      "concurrency": plan["concurrency"], "initial_status": status(plan)}, indent=2), flush=True)
    for lane, resource in plan["resources"].items():
        cmd = ["sbatch", "--test-only", "--account=finm32800", "--partition="+resource["partition"],
            "--nodes=1", "--ntasks=1", "--cpus-per-task="+str(resource["cpus"]),
            "--mem="+resource["memory"], "--time="+resource["time"], "--wrap=true"]
        if lane == "gpu":
            cmd.append("--gres=gpu:1")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        print(f"RESOURCE_CHECK {lane}: "+(result.stdout+result.stderr).strip(), flush=True)
        if result.returncode:
            raise RuntimeError("Resource validation failed; no controller or training was started.")
    if args.dry_run:
        print("DRY_RUN_ONLY: no new training submitted", flush=True)
        return
    locks = ROOT/"_output/deadline_controller_locks"
    locks.mkdir(parents=True, exist_ok=True)
    with submission_lock(locks/(plan["semantic_key"]+"_launch.lock")):
        with submission_lock(locks/(plan["semantic_key"]+".lock")):
            pass
        clear_obsolete_arrays(plan)
        log = Path(plan["plan_path"]).parent/f"controller_{uuid.uuid4().hex}.log"
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--controller", "--plan", plan["plan_path"]]
        if args.resume:
            command.append("--resume")
        if args.no_evaluate:
            command.append("--no-evaluate")
        body = "module load python\nexec "+shlex.join(command)
        shell = "exec /bin/bash -l -c "+shlex.quote(body)+" >> "+shlex.quote(str(log))+" 2>&1"
        subprocess.run(["tmux", "new-session", "-d", "-s", plan["session"], "-c", str(ROOT), shell], check=True)
        receipt = {"created_utc": now().isoformat(), "plan": plan["plan_path"],
                   "session": plan["session"], "host": socket.gethostname(), "log": str(log)}
        write_new(Path(plan["plan_path"]).parent/f"launch_{uuid.uuid4().hex}.json", receipt)
        print("HISTORY_CONTROLLER_STARTED: "+json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--controller", action="store_true")
    mode.add_argument("--worker", action="store_true")
    mode.add_argument("--status", action="store_true")
    parser.add_argument("--compact", action="store_true", help="Short status with current neural epoch timing.")
    parser.add_argument("--panel-job", default="64604480")
    parser.add_argument("--inputs-job", default="64614830")
    parser.add_argument("--cpu-jobs", type=int, default=48)
    parser.add_argument("--gpu-jobs", type=int, default=12)
    parser.add_argument("--hours", type=int, choices=[12, 24, 36], default=36)
    parser.add_argument("--end-year", type=int)
    parser.add_argument("--deadline", default="2026-12-10T13:00:00-06:00")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--attempt", type=Path)
    parser.add_argument("--year", type=int)
    parser.add_argument("--model", choices=[*CPU_MODELS, *GPU_MODELS])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-evaluate", action="store_true")
    parser.add_argument("--require-model-pilot", action="store_true",
                        help="Optional slower resource gate; annual fits are statistically independent.")
    args = parser.parse_args()
    if args.worker:
        worker(args)
    elif args.controller:
        controller(args)
    elif args.status:
        plans = [args.plan] if args.plan else sorted((ROOT/"_output/accelerated_history").glob("*/plan.json"))
        for path in plans:
            plan = validate_plan(path)
            if args.compact:
                print_compact_status(plan)
            else:
                print(json.dumps({"plan": str(path), **status(plan)}, indent=2))
    else:
        launch(args)


if __name__ == "__main__":
    main()
