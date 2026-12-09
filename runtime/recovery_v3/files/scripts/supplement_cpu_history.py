"""Bounded additive CPU work alongside the frozen primary history controller.

The original workers, plans, estimators and checkpoints are reused. Accepted
forecasts are never overwritten, running jobs are never cancelled, and GLM
cases remain exclusively with their existing controllers.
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
CHEAP = {"OLS-3+H", "PCR", "PLS"}
HOURS = {"OLS-3+H": 2, "PCR": 2, "PLS": 2, "ENet+H": 12,
         "OLS+H": 12, "RF": 16, "GBRT+H": 18}
PRIORITY = {"GBRT+H": 0, "RF": 1, "ENet+H": 2, "OLS+H": 3,
            "OLS-3+H": 4, "PCR": 5, "PLS": 6}


def now():
    return datetime.now(timezone.utc)


def snapshot(plan):
    paths = sorted(Path(plan["plan_path"]).parent.glob("snapshot_*.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    for path in paths:
        try:
            return read_json(path)
        except json.JSONDecodeError:
            continue  # A newly-created journal may still be being written.
    raise ValueError("The primary controller has no readable snapshot.")


def eligible(plan, snap, jobs, active=(), failed=(), halted=(), verified=None):
    verified = set() if verified is None else verified
    blocked = ({history.case_key(c) for c in snap.get("inflight", []) + snap.get("failed_cases", [])}
               | set(active) | set(failed) | history.external_cases(plan, jobs))
    ready=[]
    for case in plan["cases"]:
        key=history.case_key(case)
        if case["model"] not in HOURS or key in blocked | verified or case["model"] in halted:
            continue
        if history.completed_case(plan,case,verify=True):
            verified.add(key)  # Outputs and source identities are immutable.
        else:
            ready.append(case)
    return sorted(ready,key=lambda c:(PRIORITY[c["model"]],-c["year"]))


def slots(jobs, inflight, capacity, maximum):
    names = {j["name"] for j in jobs if j["partition"] == "caslake"}
    invisible = sum(name not in names for name in inflight)
    total = sum(j["partition"] == "caslake" for j in jobs) + invisible
    return max(0, min(capacity - len(inflight), maximum - total))


def dispatch(cases, inflight, count, queued_cases=()):
    """Reserve short-fit slots and balance long fits across model families."""
    inflight = list(inflight)
    reserved = max(0, 4 - sum(c["model"] in CHEAP for c in inflight))
    cheap = sorted([c for c in cases if c["model"] in CHEAP], key=lambda c: (c["year"], PRIORITY[c["model"]]))
    selected = cheap[:min(count, reserved)]
    keys = {history.case_key(c) for c in selected}
    distinct = {history.case_key(c): c for c in list(queued_cases) + inflight + selected}
    counts = Counter(c["model"] for c in distinct.values())
    weights = {"GBRT+H": 3, "RF": 3, "ENet+H": 2, "OLS+H": 2}
    remaining = [c for c in cases if history.case_key(c) not in keys]
    while len(selected) < count and remaining:
        models = {c["model"] for c in remaining if c["model"] in weights}
        if models:
            model = min(models, key=lambda m: (counts[m] / weights[m], PRIORITY[m]))
            case = min((c for c in remaining if c["model"] == model), key=lambda c: -c["year"])
        else:
            case = remaining[0]
        selected.append(case)
        remaining.remove(case)
        counts[case["model"]] += 1
    return selected


def noop_backfill(plan, jobs, tuned, *, run=subprocess.run):
    """Only a verified complete forecast permits the primary's no-op shortcut."""
    cases = {history.job_name(plan, c): c for c in plan["cases"] if c["model"] in HOURS}
    changes = []
    for j in jobs:
        case = cases.get(j["name"])
        if (not case or j["state"] != "PENDING" or j["partition"] != "caslake"
                or (j["id"] not in tuned and not history.completed_case(plan, case, verify=True))):
            continue
        r = run(["scontrol", "-o", "show", "job", j["id"]], cwd=ROOT,
                capture_output=True, text=True, timeout=30)
        fields = dict(re.findall(r"(?:^|\s)(\w+)=(\S+)", r.stdout))
        owner = re.fullmatch(r"[^()]+\((\d+)\)", fields.get("UserId", ""))
        if (r.returncode or fields.get("JobId") != j["id"] or fields.get("JobName") != j["name"]
                or fields.get("JobState") != "PENDING" or fields.get("Partition") != "caslake"
                or fields.get("Account") != "finm32800" or fields.get("WorkDir") != str(ROOT)
                or not owner or int(owner[1]) != os.getuid()):
            continue
        if fields.get("TimeMin") == "00:10:00":
            tuned.add(j["id"])
            continue
        r = run(["scontrol", "update", "JobId="+j["id"], "TimeMin=10"], cwd=ROOT,
                capture_output=True, text=True, timeout=30)
        if r.returncode:
            changes.append({"job": j["id"], "error": r.stderr.strip()})
        else:
            tuned.add(j["id"])
            changes.append({"job": j["id"], "case": case, "complete_forecast_verified": True, "time_min_minutes": 10})
    return changes


def allocation(spec, plan, case, attempt):
    remaining = int((datetime.fromisoformat(plan["deadline"]) - now()).total_seconds()) - 1200
    seconds = min(HOURS[case["model"]] * 3600, remaining) // 60 * 60
    if seconds < 300:
        raise ValueError("Deadline reserve reached; no new CPU work requested.")
    duration = f"{seconds//3600:02d}:{seconds//60%60:02d}:00"
    return history.allocation_command(plan, case, attempt, duration)


def failure_kind(text):
    upper = text.upper()
    if "TIME LIMIT" in upper:
        return "timeout"
    if "OUT OF MEMORY" in upper or "OUT_OF_MEMORY" in upper or "OOM" in upper:
        return "memory"
    if "CONVERGE" in upper or "STATIONARITY" in upper and "RUNTIMEERROR" in upper:
        return "convergence"
    if "FROZEN" in upper or "IDENTITY" in upper:
        return "identity"
    return "other"


def run_case(spec, plan, case):
    output = history.completed_case(plan, case, verify=True)
    if output:
        return {"case": case, "complete": True, "reused": True, "output_report": str(output)}
    attempt = Path(spec["spec_path"]).parent / "cases" / f"{case['year']}_{case['model']}" / ("attempt_"+uuid.uuid4().hex)
    attempt.mkdir(parents=True)
    command = allocation(spec, plan, case, attempt)
    write_new(attempt/"launch.json", {"case": case, "command": command, "created_utc": now().isoformat()})
    log = attempt/"worker.log"
    env = {**os.environ, "OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
    with log.open("xb") as stream:
        r = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    output = history.completed_case(plan, case, verify=True)
    with log.open(errors="replace") as stream:
        tail = "".join(deque(stream, maxlen=60))
    value = {"case": case, "complete": output is not None, "returncode": r.returncode,
             "output_report": str(output) if output else None, "worker_log": str(log),
             "failure_kind": None if output else failure_kind(tail), "log_tail": tail if not output else ""}
    write_new(attempt/"client_result.json", value)
    return value


def save(directory, value):
    value = {"created_utc": now().isoformat(), **value}
    temporary = directory/("latest_"+uuid.uuid4().hex+".tmp")
    write_new(temporary, value)
    os.replace(temporary, directory/"latest.json")
    with (directory/"journal.jsonl").open("a") as stream:
        stream.write(json.dumps(value)+"\n")
    print(json.dumps(value), flush=True)


def validate_spec(path):
    spec = read_json(path)
    if spec["script_sha256"] != file_sha256(__file__) or spec["main_plan_sha256"] != file_sha256(spec["main_plan"]):
        raise ValueError("Supplement source/parent plan changed; do not edit a live checkout.")
    return spec, history.validate_plan(Path(spec["main_plan"]))


def main_active(plan):
    try:
        with submission_lock(ROOT/"_output/deadline_controller_locks"/(plan["semantic_key"]+".lock")):
            return False
    except RuntimeError:
        return True


def controller(path):
    spec, plan = validate_spec(path)
    directory = Path(path).parent
    locks = ROOT/"_output/cpu_supplement_locks"
    locks.mkdir(parents=True, exist_ok=True)
    with submission_lock(locks/(plan["semantic_key"]+".lock")):
        inflight, failed, halted, retries, kinds, results, tuned = {}, set(), set(), Counter(), Counter(), [], set()
        verified=set()
        with ThreadPoolExecutor(max_workers=spec["cpu_jobs"]) as pool:
            while True:
                validate_spec(path)
                for future, case in list(inflight.items()):
                    if not future.done():
                        continue
                    del inflight[future]
                    try:
                        result = future.result()
                    except Exception as error:
                        result = {"case": case, "complete": False, "failure_kind": "other", "error": f"{type(error).__name__}: {error}"}
                    results.append(result)
                    key = history.case_key(case)
                    if result["complete"] or result.get("returncode") == 75:
                        if result["complete"]:
                            verified.add(key)
                        continue
                    if case["model"] == "GBRT+H" and result["failure_kind"] == "timeout" and retries[key] < 1:
                        retries[key] += 1
                        continue
                    failed.add(key)
                    if result["failure_kind"] != "timeout":
                        kinds[(case["model"], result["failure_kind"])] += 1
                        if kinds[(case["model"], result["failure_kind"])] >= 2:
                            halted.add(case["model"])
                jobs = history.queued_jobs()
                changes = noop_backfill(plan, jobs, tuned)
                ready = eligible(plan, snapshot(plan), jobs, {history.case_key(c) for c in inflight.values()}, failed, halted, verified)
                count = slots(jobs, [history.job_name(plan, c) for c in inflight.values()], spec["cpu_jobs"], spec["global_cpu_jobs"])
                before_cutoff = (datetime.fromisoformat(plan["deadline"])-now()).total_seconds() > 1200
                if before_cutoff:
                    names = {history.job_name(plan,c): c for c in plan["cases"]}
                    queued = [names[j["name"]] for j in jobs if j["name"] in names]
                    for case in dispatch(ready, inflight.values(), count, queued):
                        inflight[pool.submit(run_case, spec, plan, case)] = case
                save(directory, {"active": list(inflight.values()), "failed_cases": [{"year": y, "model": m} for y,m in sorted(failed)],
                    "halted_models": sorted(halted), "eligible_remaining": len(ready), "recent_results": results[-2:], "noop_updates": changes,
                    "caslake_queued_running": sum(j["partition"]=="caslake" for j in jobs), "cpu_jobs": spec["cpu_jobs"]})
                if not inflight and (not before_cutoff or (not ready and not main_active(plan))):
                    break
                time.sleep(30)
        final = {"finished_utc": now().isoformat(), "results": results, "failed_cases": [{"year": y,"model": m} for y,m in sorted(failed)],
                 "accepted_cpu_counts": {m: sum(bool(history.completed_case(plan,c)) for c in plan["cases"] if c["model"]==m) for m in HOURS}}
        write_new(directory/"controller_end.json", final)
        save(directory, final)


def prepare(args):
    plan = history.validate_plan(args.plan)
    resource = plan["resources"]["cpu"]
    if resource["partition"] != "caslake" or resource["cpus"] != 8 or resource["memory"] != "64G":
        raise ValueError("Require original eight-CPU/64G worker resources and identity.")
    spec = {"main_plan": str(args.plan.resolve()), "main_plan_sha256": file_sha256(args.plan),
            "script_sha256": file_sha256(__file__), "cpu_jobs": args.cpu_jobs, "global_cpu_jobs": args.global_cpu_jobs,
            "deadline": plan["deadline"], "semantic_key": plan["semantic_key"], "same_original_worker": True}
    key = signature(spec)[:24]
    directory = ROOT/"_output/cpu_supplement"/key
    spec.update({"spec_path": str(directory/"spec.json"), "session": "p12cpuextra_"+key[:16], "status": "ready"})
    return spec


def launch(spec):
    directory = Path(spec["spec_path"]).parent
    directory.mkdir(parents=True, exist_ok=True)
    locks = ROOT/"_output/cpu_supplement_locks"
    locks.mkdir(parents=True, exist_ok=True)
    with submission_lock(locks/(spec["semantic_key"]+"_launch.lock")):
        intent = directory/"launch_intent.json"
        if intent.exists():
            return {"status": "already_recorded", "intent": read_json(intent)}
        with submission_lock(locks/(spec["semantic_key"]+".lock")):
            pass
        write_new(Path(spec["spec_path"]), spec)
        value = {"created_utc": now().isoformat(), "host": socket.gethostname(), "session": spec["session"], "spec": spec["spec_path"]}
        write_new(intent, value)
        command = [sys.executable,"-u",str(Path(__file__).resolve()),"--controller","--spec",spec["spec_path"]]
        shell = "exec /bin/bash -l -c "+shlex.quote("set -e\nmodule load python\nexec "+shlex.join(command))
        shell += " >> "+shlex.quote(str(directory/"controller.log"))+" 2>&1"
        subprocess.run(["tmux","new-session","-d","-s",spec["session"],"-c",str(ROOT),shell],check=True)
        return {"status":"launch_requested",**value,"additional_cpu_jobs":spec["cpu_jobs"],"global_cpu_job_cap":spec["global_cpu_jobs"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,default=DEFAULT_PLAN)
    parser.add_argument("--spec",type=Path)
    parser.add_argument("--cpu-jobs",type=int,choices=range(1,33),default=32)
    parser.add_argument("--global-cpu-jobs",type=int,choices=range(48,81),default=80)
    mode=parser.add_mutually_exclusive_group()
    for option in ["start","status","controller"]:
        mode.add_argument("--"+option,action="store_true")
    args=parser.parse_args()
    if args.controller:
        controller(args.spec)
    elif args.status:
        for path in ([args.spec] if args.spec else sorted((ROOT/"_output/cpu_supplement").glob("*/spec.json"))):
            latest=path.parent/"latest.json"
            print(json.dumps({"spec":str(path),"state":read_json(latest) if latest.exists() else "not yet started"},indent=2))
    else:
        spec=prepare(args)
        print(json.dumps(launch(spec) if args.start else spec,indent=2))


if __name__=="__main__":
    main()
