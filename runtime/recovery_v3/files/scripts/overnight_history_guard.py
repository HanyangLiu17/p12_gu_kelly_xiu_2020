"""Conservative overnight pending-job tuning; no training source is changed."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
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
from gkx.artifacts import file_sha256
from gkx.deadline_lineage import SOLVERS
from gkx.slurm_submission import read_json, submission_lock, write_new
from queue_original_glm_backup import queue_backup

DEFAULT_PLAN = ROOT / "_output/accelerated_history/e782906c10903b3d9437b3b3/plan.json"


def execute(run, command, root=ROOT):
    result = run(command, cwd=root, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError(shlex.join(command) + ": " + result.stderr.strip())
    return result.stdout


def minutes(value):
    if value in {"N/A", "NONE", "UNLIMITED", "Unknown", ""}:
        return None
    days, _, clock = value.rpartition("-")
    parts = [int(x) for x in clock.split(":")]
    if len(parts) == 1:
        return int(days or 0) * 1440 + parts[0]
    if len(parts) == 2:
        return int(days or 0) * 1440 + parts[0] + parts[1] / 60
    return int(days or 0) * 1440 + parts[0] * 60 + parts[1] + parts[2] / 60


def budget(case, samples):
    model, year = case["model"], case["year"]
    if model in {"OLS-3+H", "PCR", "PLS"}:
        return 60
    if year <= 1990 and model in {"ENet+H", "OLS+H", "RF"}:
        return 480
    if not model.startswith("NN"):
        return None
    measured = [r for r in samples.values() if r["model"] == model]
    if measured and year <= max(r["year"] for r in measured) + 2:
        return max(60, math.ceil(8 * max(r["seconds"] for r in measured) / 60))
    if year <= 1990:
        return 60 if model == "NN1" else 360
    return None


def learn(plan, state, run, root=ROOT):
    """Verify each new complete NN report once; resumed timings are excluded."""
    candidates = []
    for path in (root / "_output/annual_models").glob("NN*/*/*/complete_*.json"):
        if str(path) in state["seen_reports"]:
            continue
        report = read_json(path)
        identity = report.get("identity", {})
        model, year = identity.get("model", ""), identity.get("year")
        if (not model.startswith("NN") or identity.get("solver") != SOLVERS.get(model)
                or not report.get("formal_run") or not report.get("complete")):
            state["seen_reports"].add(str(path))
            continue
        match = history.completed_case(plan, {"model": model, "year": year}, verify=True)
        if match is None or Path(match).resolve() != path.resolve():
            state["seen_reports"].add(str(path))
            continue
        attempts = list((root / "_output/accelerated_history").glob(f"*/cases/{year}_{model}/attempt_*/launch.json"))
        if len(attempts) != 1:
            state["seen_reports"].add(str(path))
            continue
        attempt = attempts[0].parent
        result_path = attempt / "worker_result.json"
        if not result_path.exists():
            continue  # The report may precede the final worker receipt by milliseconds.
        result = read_json(result_path)
        job = str(report.get("slurm_job_id", ""))
        if (not result.get("complete") or str(result.get("slurm_job_id")) != job or not job.isdigit()
                or Path(result.get("output_report", "")).resolve() != path.resolve()
                or result.get("output_report_sha256") != file_sha256(path)):
            raise ValueError("Completed neural report/worker identity mismatch: " + str(path))
        reused = False
        with (attempt / "worker.log").open(errors="replace") as stream:
            for line in stream:
                try:
                    reused |= json.loads(line).get("phase") == "neural_candidate_reused"
                except (ValueError, AttributeError):
                    pass
        if reused:
            state["seen_reports"].add(str(path))
            continue
        candidates.append((path, model, year, job))
    if not candidates:
        return
    output = execute(run, ["sacct", "-X", "-n", "-P", "-j", ",".join(x[3] for x in candidates),
                           "-o", "JobID,State,ElapsedRaw"], root)
    elapsed = {}
    for line in output.splitlines():
        fields = line.strip().split("|")
        if len(fields) >= 3 and fields[1] == "COMPLETED" and fields[2].isdigit():
            elapsed[fields[0]] = int(fields[2])
    for path, model, year, job in candidates:
        if elapsed.get(job, 0) > 0:
            state["samples"][str(path)] = {"model": model, "year": year, "seconds": elapsed[job], "job": job}
            state["seen_reports"].add(str(path))


def observe(plan, state, *, apply=False, run=subprocess.run, root=ROOT):
    learn(plan, state, run, root)
    text = execute(run, ["squeue", "--array", "-h", "-u", str(os.getuid()),
                         "-o", "%i|%j|%U|%a|%P|%T"], root)
    names = {history.job_name(plan, case): case for case in plan["cases"]}
    jobs, changes = [], []
    for line in text.splitlines():
        fields = line.strip().split("|")
        if len(fields) != 6:
            raise ValueError("Unrecognized queue record; no further updates performed.")
        job, name, uid, account, partition, status = fields
        jobs.append({"id": job, "name": name, "partition": partition, "state": status})
        if (status != "PENDING" or name not in names or uid != str(os.getuid()) or account != "finm32800"
                or partition != plan["resources"][history.kind(names[name])]["partition"]):
            continue
        target = budget(names[name], state["samples"])
        if target is None or state["tuned"].get(job) == target:
            continue
        if not apply:
            changes.append({"job": job, "case": names[name], "proposed_time_min_minutes": target})
            continue
        control = execute(run, ["scontrol", "-o", "show", "job", job], root)
        item = dict(re.findall(r"(?:^|\s)(\w+)=(\S+)", control))
        owner = re.fullmatch(r"[^()]+\((\d+)\)", item.get("UserId", ""))
        if (item.get("JobState") != "PENDING" or item.get("JobId") != job or item.get("JobName") != name
                or not owner or int(owner[1]) != os.getuid() or item.get("Account") != "finm32800"
                or item.get("Partition") != partition or item.get("WorkDir") != str(root)):
            continue
        maximum, current = minutes(item.get("TimeLimit", "")), minutes(item.get("TimeMin", ""))
        if maximum is None or target > maximum or current == target:
            state["tuned"][job] = target
            continue
        execute(run, ["scontrol", "update", "JobId=" + job, "TimeMin=" + str(target)], root)
        state["tuned"][job] = target
        changes.append({"job": job, "case": names[name], "time_min_minutes": target})
    snapshots = [p for p in Path(plan["plan_path"]).parent.glob("snapshot_*.json") if str(p) not in state["snapshot_seen"]]
    if snapshots:
        latest = max(snapshots, key=lambda p: p.stat().st_mtime)
        state["snapshot"] = read_json(latest)
        state["snapshot_path"] = str(latest)
        state["snapshot_seen"].update(str(p) for p in snapshots)
    snap = state.get("snapshot", {})
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "completed": snap.get("completed"),
            "expected": snap.get("expected", len(plan["cases"])), "failed_cases": snap.get("failed_cases", []),
            "snapshot": state.get("snapshot_path"), "snapshot_utc": snap.get("created_utc"),
            "slurm_states": dict(Counter(j["state"] for j in jobs)), "jobs": jobs,
            "changes": changes, "cold_samples": list(state["samples"].values())}


def fresh_state():
    return {"seen_reports": set(), "samples": {}, "tuned": {}, "snapshot_seen": set()}


def save(directory, value):
    temporary = directory / ("latest_" + uuid.uuid4().hex + ".tmp")
    write_new(temporary, value)
    os.replace(temporary, directory / "latest.json")
    with (directory / "journal.jsonl").open("a") as stream:
        stream.write(json.dumps(value) + "\n")


def summarize(value, directory):
    return {key: value.get(key) for key in ["created_utc", "snapshot_utc", "completed", "expected", "failed_cases", "error"]} | {
        "slurm_by_partition_state": dict(Counter(j["partition"] + "/" + j["state"] for j in value.get("jobs", []))),
        "guard_log": str(directory / "guard.log")}


def start(plan, directory, *, run=subprocess.run):
    directory.mkdir(parents=True, exist_ok=True)
    with submission_lock(directory / "launch.lock"):
        intent = directory / "launch_intent.json"
        if intent.exists():
            return {"status": "already_recorded", "intent": read_json(intent)}
        with submission_lock(directory / "watch.lock"):
            pass
        try:
            backup = queue_backup(apply=True)
        except Exception as error:
            backup = {"status": "needs_review", "error": f"{type(error).__name__}: {error}"}
        main_check = run(["tmux", "has-session", "-t", "=" + plan["session"]], cwd=ROOT,
                         capture_output=True, text=True, timeout=30)
        value = {"created_utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
                 "session": "p12overnight_" + directory.name, "plan": plan["plan_path"], "backup": backup,
                 "main_controller_local_session_present": main_check.returncode == 0,
                 "main_controller_host": plan.get("controller_host")}
        write_new(intent, value)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--watch", "--plan", plan["plan_path"]]
        body = "set -e\nmodule load python\nexec " + shlex.join(command)
        shell = "exec /bin/bash -l -c " + shlex.quote(body) + " >> " + shlex.quote(str(directory / "guard.log")) + " 2>&1"
        execute(run, ["tmux", "new-session", "-d", "-s", value["session"], "-c", str(ROOT), shell])
        return {"status": "launch_requested", **value, "latest": str(directory / "latest.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--once", action="store_true", help="Read-only diagnostic; no scheduling updates.")
    mode.add_argument("--summary", action="store_true", help="Short saved overnight status; no Slurm queries.")
    args = parser.parse_args()
    directory = ROOT / "_output/overnight_history" / args.plan.parent.name
    if args.summary:
        path = directory / "latest.json"
        value = read_json(path) if path.exists() else {"error": "No overnight status has been saved yet."}
        print(json.dumps(summarize(value, directory), indent=2))
        return
    plan = history.validate_plan(args.plan)
    if args.start:
        print(json.dumps(start(plan, directory), indent=2), flush=True)
    elif args.watch:
        directory.mkdir(parents=True, exist_ok=True)
        with submission_lock(directory / "watch.lock"):
            state = fresh_state()
            while datetime.now(timezone.utc) < datetime.fromisoformat(plan["deadline"]):
                try:
                    history.validate_plan(args.plan)
                    value = observe(plan, state, apply=True)
                except Exception as error:
                    value = {"created_utc": datetime.now(timezone.utc).isoformat(),
                             "completed": state.get("snapshot", {}).get("completed"),
                             "failed_cases": state.get("snapshot", {}).get("failed_cases", []),
                             "error": f"{type(error).__name__}: {error}"}
                save(directory, value)
                print(json.dumps(value), flush=True)
                time.sleep(120)
    else:
        print(json.dumps(observe(plan, fresh_state()), indent=2))


if __name__ == "__main__":
    main()
