"""Queue one dependent original-GLM checkpoint worker; dry run unless --apply.

The shared submission intent prevents duplicate launches, including uncertain
tmux outcomes on another login host. No original source, plan or attempt is
rewritten. This utility submits work only on a Midway login host when requested.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from gkx.artifacts import file_sha256
from gkx.cpu_recovery import cpu_job_name
from gkx.slurm_submission import read_json, submission_lock, write_new
from start_glm_checkpoint_retry import CASE, completed, validate_retry


def scoped(path, root):
    path = Path(path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Source artifact is outside this checkout.")
    return path


def checked_run(run, command, root):
    result = run(command, cwd=root, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError("Command failed: " + shlex.join(command) + ": " + result.stderr.strip())
    return result


def prepare(source_job, source_attempt=None, *, deadline, root=ROOT, run=subprocess.run,
            clock=lambda: datetime.now(timezone.utc)):
    if not str(source_job).isdigit():
        raise ValueError("Require a numeric source job ID.")
    witnesses = ([scoped(source_attempt, root) / "worker_started.json"] if source_attempt else
                 list((root / "_output/cpu_recovery").glob("*/stages/*/attempt_*/worker_started.json")))
    witnesses = [p for p in witnesses if p.is_file() and
                 str(read_json(p).get("slurm_job_id")) == str(source_job) and read_json(p).get("case") == CASE]
    if len(witnesses) != 1:
        raise ValueError("Require exactly one original 1987 GLM worker witness for this source job.")
    witness = scoped(witnesses[0], root)
    attempt = witness.parent
    plan_path = scoped(attempt.parents[2] / "plan.json", root)
    plan = validate_retry(plan_path)
    started = read_json(witness)
    if plan["cases"] != [CASE] or started.get("panel_identity") != plan["panel_identity"]:
        raise ValueError("Source worker/plan identity does not match the original GLM case.")
    launch_path = scoped(attempt / "launch.json", root)
    command = read_json(launch_path).get("command")
    name = cpu_job_name(plan, CASE)
    expected = ["srun", "--account=finm32800", "--partition=caslake", "--nodes=1", "--ntasks=1",
                "--cpus-per-task=8", "--mem=64G", "--time=" + plan["resources"]["time"],
                "--job-name=" + name, "--chdir=" + str(root), plan["python"], "-u",
                str(root / "scripts/start_glm_checkpoint_retry.py"), "--worker", "--plan", str(plan_path),
                "--attempt", str(attempt)]
    if command != expected:
        raise ValueError("Original launch command differs from the exact approved worker command.")
    formal = completed(plan)
    if formal is not None:
        return {"status": "already_completed", "formal_receipt": str(formal), "source_job": str(source_job)}
    control = checked_run(run, ["scontrol", "-o", "show", "job", str(source_job)], root)
    fields = dict(re.findall(r"(?:^|\s)(\w+)=(\S+)", control.stdout))
    user = re.fullmatch(r"[^()]+\((\d+)\)", fields.get("UserId", ""))
    if (fields.get("JobId") != str(source_job) or not user or int(user[1]) != os.getuid()
            or fields.get("Account") != "finm32800" or fields.get("JobName") != name
            or fields.get("Partition") != "caslake" or fields.get("WorkDir") != str(root)):
        raise ValueError("Source Slurm job owner/account/name/partition/workdir does not match.")
    if fields.get("JobState") == "COMPLETED":
        return {"status": "source_job_completed", "source_job": str(source_job),
                "formal_receipt": None, "note": "No backup submitted; formal receipt is not yet verified."}
    if fields.get("JobState") not in {"RUNNING", "COMPLETING"}:
        raise ValueError("Source job must still be RUNNING or COMPLETING.")
    queue = checked_run(run, ["squeue", "--array", "-h", "-u", str(os.getuid()),
                             "--name", name, "-o", "%i|%j|%U|%a|%T"], root)
    for line in queue.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) != 5 or parts[0] != str(source_job) or parts[1] != name or parts[2] != str(os.getuid()) or parts[3] != "finm32800":
            raise ValueError("Another or unrecognized original-GLM allocation exists; no duplicate submitted.")
    end = datetime.fromisoformat(deadline)
    if end.tzinfo is None:
        raise ValueError("Deadline must include an explicit timezone offset.")
    seconds = min(12 * 3600, int((end - clock()).total_seconds()) - 20 * 60)
    seconds = seconds // 60 * 60
    if seconds < 300:
        raise ValueError("Insufficient remaining runtime before the project deadline reserve.")
    backup = attempt.parent / ("attempt_backup_" + uuid.uuid4().hex)
    new = command.copy()
    new[7] = f"--time={seconds // 3600:02d}:{seconds // 60 % 60:02d}:00"
    new[-1] = str(backup)
    new.insert(1, "--dependency=afterany:" + str(source_job))
    return {"status": "ready", "source_job": str(source_job), "source_attempt": str(attempt),
            "source_plan": str(plan_path), "original_job_name": name, "command": new,
            "attempt": str(backup), "session": "p12glm_backup_" + str(source_job),
            "source_hashes": {str(p): file_sha256(p) for p in [witness, launch_path, plan_path]},
            "source_slurm": control.stdout, "deadline": deadline,
            "runtime_cap_seconds": seconds, "checkpoint_namespace": "_data/glm_checkpoints"}


def queue_backup(source_job="64790217", source_attempt=None, *, apply=False,
                 deadline="2026-12-10T13:00:00-06:00", root=ROOT, run=subprocess.run,
                 clock=lambda: datetime.now(timezone.utc)):
    if not str(source_job).isdigit():
        raise ValueError("Require a numeric source job ID.")
    directory = root / "_output/original_glm_backup" / ("job-" + str(source_job))
    intent = directory / "intent.json"
    if intent.exists():
        return {"status": "already_recorded", "intent": str(intent), "previous": read_json(intent)}
    if not apply:
        return prepare(source_job, source_attempt, deadline=deadline, root=root, run=run, clock=clock)
    directory.mkdir(parents=True, exist_ok=True)
    with submission_lock(directory / "submission.lock"):
        if intent.exists():
            return {"status": "already_recorded", "intent": str(intent), "previous": read_json(intent)}
        value = prepare(source_job, source_attempt, deadline=deadline, root=root, run=run, clock=clock)
        if value["status"] != "ready":
            return value
        probe = run(["tmux", "has-session", "-t", "=" + value["session"]], cwd=root,
                    capture_output=True, text=True, timeout=30)
        if probe.returncode == 0:
            raise RuntimeError("A local backup tmux session already exists; no second launch attempted.")
        backup = Path(value["attempt"])
        backup.mkdir()
        write_new(backup / "launch.json", {"case": CASE, "command": value["command"],
                                         "created_utc": clock().isoformat(), "source_job": str(source_job)})
        log = backup / "worker.log"
        value.update({"host": socket.gethostname(), "log": str(log), "created_utc": clock().isoformat(),
                      "status": "submission_intended"})
        write_new(intent, value)  # Never launch before a shared durable intent exists.
        body = "set -e\nmodule load python\nexport OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8\nexec " + shlex.join(value["command"])
        shell = "exec /bin/bash -l -c " + shlex.quote(body) + " >> " + shlex.quote(str(log)) + " 2>&1"
        try:
            checked_run(run, ["tmux", "new-session", "-d", "-s", value["session"], "-c", str(root), shell], root)
        except Exception as error:
            write_new(directory / "submission_uncertain.json", {"error": str(error), "intent": str(intent)})
            raise RuntimeError("Backup launch outcome is uncertain; intent retained. Inspect before any retry.") from error
        receipt = {**value, "status": "launch_requested", "intent": str(intent)}
        write_new(directory / "submitted.json", receipt)
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-job", default="64790217")
    parser.add_argument("--source-attempt", type=Path)
    parser.add_argument("--deadline", default="2026-12-10T13:00:00-06:00")
    parser.add_argument("--apply", action="store_true", help="Queue the one dependent backup; default is read-only.")
    args = parser.parse_args()
    print(json.dumps(queue_backup(args.source_job, args.source_attempt, apply=args.apply, deadline=args.deadline), indent=2))
