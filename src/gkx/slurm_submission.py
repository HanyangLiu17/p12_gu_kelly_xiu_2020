"""Preserved submission journals and conservative recovery without deleting files."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import getpass
import json
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace
import uuid


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


@contextmanager
def submission_lock(path):
    """The OS releases this lock; its file remains for subsequent attempts."""
    with Path(path).open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another process holds this submission lock; no duplicate submitted.") from error
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError("Another process holds this submission lock; no duplicate submitted.") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def parsable_job_id(stdout):
    matches = [line.split(";", 1)[0] for line in stdout.splitlines()
               if re.fullmatch(r"\d+(?:;[^\s;]+)?", line.strip())]
    return matches[0].strip() if len(matches) == 1 else None


def _command_output(command):
    values = [arg.split("=", 1)[1] for arg in command if arg.startswith("--output=")]
    if len(values) != 1 or any(character.isspace() for character in values[0]):
        raise ValueError("Recovery requires one unambiguous absolute output pattern.")
    return values[0]


def _output_matches(value, expected):
    value, expected = str(Path(value).resolve()), str(Path(expected).resolve())
    pattern = re.escape(expected)
    for token in ["%j", "%A", "%a"]:
        pattern = pattern.replace(re.escape(token), r"\d+")
    return value == expected or re.fullmatch(pattern, value) is not None


def _known_job_ids(cwd):
    result = set()
    for path in (Path(cwd)/"_output/model_scheduling").glob("*/*_submitted.json"):
        value = read_json(path).get("job_id")
        if str(value).isdigit():
            result.add(str(value))
    return result


def audit_recovery(directory, stage, command, started, cwd, job_name, anchor_job, run=subprocess.run):
    """Use old-Midway-compatible fields; a missing optional field is not proof.

    Controller output paths distinguish live jobs. Accounting covers finished
    jobs too; known receipts identify earlier run-sets. An unrecorded job with
    this name/workdir that the controller can no longer identify blocks retry.
    """
    expected = _command_output(command)
    created = datetime.fromisoformat(started["created_utc"])
    if created.tzinfo is None:
        raise ValueError("Submission timestamp must include its timezone.")
    start = (created.astimezone()-timedelta(days=1)).strftime("%Y-%m-%d")
    user = os.environ.get("USER") or getpass.getuser()
    queries, issues, matches = [], [], {}

    def query(args):
        try:
            result = run(args, cwd=cwd, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as error:
            result = SimpleNamespace(returncode=-1, stdout="", stderr=f"{type(error).__name__}: {error}")
        queries.append({"command": args, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
        return result

    def add_match(job, state):
        matches.setdefault(job, set()).add(state)

    live = query(["squeue", "--array", "-h", "-u", user, "--name", job_name, "-o", "%i|%T|%j"])
    if live.returncode:
        issues.append("Current queue query failed.")
    live_jobs = {}
    for line in live.stdout.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 3 or not re.match(r"^\d+", parts[0]):
            issues.append("Unrecognized current queue record.")
            continue
        job = re.match(r"^\d+", parts[0]).group()
        live_jobs.setdefault(job, set()).add(parts[1])
    checked = {}

    def identify(job):
        if job not in checked:
            control = query(["scontrol", "-o", "show", "job", job])
            field = re.search(r"(?:^|\s)StdOut=(\S+)", control.stdout)
            value = field.group(1) if control.returncode == 0 and field else None
            checked[job] = value if value and Path(value).is_absolute() else None
        return checked[job]

    for job, states in live_jobs.items():
        output = identify(job)
        if output is None:
            issues.append(f"Cannot identify output path of live job {job}.")
        elif _output_matches(output, expected):
            for state in states:
                add_match(job, state)
    # These fields work on the user's Midway, where sacct's StdOut is unavailable.
    accounting = query(["sacct", "-X", "-n", "-P", "-u", user, "-S", start, "--name", job_name,
                        "-o", "JobID%64,JobName%100,State%100,Submit,WorkDir%2048"])
    if accounting.returncode:
        issues.append("Accounting query failed.")
    known = _known_job_ids(cwd)
    for line in accounting.stdout.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 5 or not re.match(r"^\d+", parts[0]):
            issues.append("Unrecognized accounting record.")
            continue
        job = re.match(r"^\d+", parts[0]).group()
        if job in matches:
            add_match(job, parts[2])
        elif job not in known:
            if parts[1] != job_name:
                issues.append(f"Accounting name for job {job} is not fully identifiable.")
                continue
            if parts[4].endswith("+"):
                issues.append(f"Accounting work directory was truncated for job {job}.")
                continue
            if parts[4] not in {"", "Unknown", "(null)", "None"}:
                if Path(parts[4]).resolve() != Path(cwd).resolve():
                    continue
            output = identify(job)
            if output is None:
                issues.append(f"Unrecorded historical job {job} requires review before retrying.")
            elif _output_matches(output, expected):
                add_match(job, parts[2])
    anchor = query(["sacct", "-X", "-n", "-P", "-j", str(anchor_job), "-o", "JobID,State"])
    if anchor.returncode or not any(line.split("|", 1)[0].strip() == str(anchor_job) for line in anchor.stdout.splitlines()):
        issues.append("Accounting could not verify the known completed panel job.")
    # A log file also establishes possible acceptance, even if metadata is late.
    for path in Path(directory).glob(f"{stage}-*.log"):
        numeric = re.match(rf"{re.escape(stage)}-(\d+)", path.name)
        if numeric and numeric.group(1) not in matches:
            issues.append(f"Existing output log {path.name} needs reconciliation.")
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "stage": stage,
            "expected_output": expected, "queries": queries, "issues": issues,
            "matching_jobs": [{"job_id": job, "states": sorted(states)} for job, states in matches.items()],
            "clear_to_retry": not issues and not matches}


def submit_stage(directory, stage, command, *, cwd, job_name, anchor_job, recover=False, progress=print, run=subprocess.run):
    """Capture every scheduler response; a legacy marker is retained on recovery."""
    directory = Path(directory)
    receipt = directory/f"{stage}_submitted.json"
    legacy = directory/f"{stage}_started.json"
    with submission_lock(directory/f"{stage}_submission.lock"):
        if receipt.exists():
            job = str(read_json(receipt)["job_id"])
            if not job.isdigit():
                raise ValueError("Invalid saved submission receipt.")
            return job
        accepted = []
        for path in directory.glob(f"{stage}_attempt_*.result.json"):
            value = read_json(path)
            if value.get("command") == command and value.get("returncode") == 0:
                job = parsable_job_id(value.get("stdout", ""))
                if job:
                    accepted.append((job, path))
        if len({job for job, _ in accepted}) > 1:
            raise RuntimeError("More than one accepted job needs reconciliation; no duplicate submitted.")
        if accepted:
            job, path = accepted[0]
            write_new(receipt, {"job_id": job, "stage": stage, "recovered_from_result": str(path)})
            progress(f"Recovered accepted {stage} job {job}; no new job submitted.")
            return job
        if legacy.exists():
            if not recover:
                raise RuntimeError(f"An earlier {stage} attempt needs review. Use --recover-submission to check controller/accounting before retrying; retain the original records.")
            previous = read_json(legacy)
            if previous["command"] != command:
                raise ValueError("The interrupted submission's command changed; review before recovery.")
            evidence = audit_recovery(directory, stage, command, previous, cwd, job_name, anchor_job, run)
            path = directory/f"{stage}_recovery_{uuid.uuid4().hex}.json"
            write_new(path, evidence)
            if evidence["matching_jobs"] and not evidence["issues"]:
                matches = evidence["matching_jobs"]
                allowed = {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "COMPLETED", "REQUEUED", "RESIZING"}
                if len(matches) == 1 and set(matches[0]["states"]).issubset(allowed):
                    job = matches[0]["job_id"]
                    write_new(receipt, {"job_id": job, "stage": stage, "recovered_from_audit": str(path)})
                    progress(f"Reconciled existing {stage} job {job}; no new job submitted.")
                    return job
            if not evidence["clear_to_retry"]:
                progress(json.dumps({key: evidence[key] for key in ["clear_to_retry", "matching_jobs", "issues"]}, indent=2))
                for query in evidence["queries"]:
                    if query["returncode"]:
                        progress("SLURM_QUERY_ERROR:\n"+(query["stdout"]+query["stderr"]).strip())
                raise RuntimeError(f"Submission recovery requires review; no task retried. Diagnostic: {path}")
            progress(f"Controller/accounting checks found no accepted {stage} task for this run-set. Original marker retained.")
        preflight = run([command[0], "--test-only", *command[1:]], cwd=cwd, capture_output=True, text=True, timeout=30)
        path = directory/f"{stage}_preflight_{uuid.uuid4().hex}.json"
        write_new(path, {"command": command, "returncode": preflight.returncode, "stdout": preflight.stdout, "stderr": preflight.stderr})
        if preflight.stdout.strip() or preflight.stderr.strip():
            progress((preflight.stdout+preflight.stderr).strip())
        if preflight.returncode:
            raise RuntimeError(f"Slurm preflight failed; actual submission was not attempted. Diagnostic: {path}")
        token = uuid.uuid4().hex
        started = {"command": command, "stage": stage, "created_utc": datetime.now(timezone.utc).isoformat()}
        if not legacy.exists():
            write_new(legacy, started)
        write_new(directory/f"{stage}_attempt_{token}.started.json", started)
        result_path = directory/f"{stage}_attempt_{token}.result.json"
        try:
            result = run(command, cwd=cwd, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as error:
            def captured(field):
                value = getattr(error, field, "") or ""
                return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
            write_new(result_path, {"command": command, "exception": type(error).__name__, "error": str(error),
                                    "stdout": captured("stdout"), "stderr": captured("stderr")})
            progress("SLURM_SUBMISSION_UNCONFIRMED:\n"+str(error)+"\n"+captured("stdout")+captured("stderr"))
            raise RuntimeError(f"Submission outcome is unconfirmed; no automatic retry. Diagnostic: {result_path}") from error
        write_new(result_path, {"command": command, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
                                "finished_utc": datetime.now(timezone.utc).isoformat()})
        job = parsable_job_id(result.stdout)
        if result.returncode or not job:
            progress("SLURM_SUBMISSION_ERROR:\n"+(result.stdout+result.stderr).strip())
            raise RuntimeError(f"Slurm returned {result.returncode} without a confirmed successful submission. Full response: {result_path}")
        write_new(receipt, {"job_id": job, "stage": stage, "submission_result": str(result_path)})
        progress(f"Submitted {stage}: {job}")
        return job
