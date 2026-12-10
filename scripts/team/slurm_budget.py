"""Recover from an explicit RCC allocation rejection without losing Slurm intents."""

import re
import subprocess
import time
from datetime import datetime

from campaign import atomic, read

RECHECK_SECONDS = 900
JOB_ID = re.compile(r"^\s*(?:Submitted batch job )?(\d+)(?:;[^\s]+)?\s*$", re.M)
SU_REASON = "no sufficient su allocations for a shared partition"


def su_denied(rec):
    response = rec.get("response", "")
    return (
        not rec.get("job")
        and rec.get("status") != "unconfirmed"
        and not JOB_ID.search(response)
        and SU_REASON in response.lower()
        and "verification: ***rejected***" in response.lower()
        and "batch job submission failed" in response.lower()
        and rec.get("returncode", 1) != 0
    )


def same_route(rec, account, partition):
    response = rec.get("response", "")
    for key, want in [("account", account), ("partition", partition)]:
        value = rec.get(key)
        if not value:
            match = re.search(rf"(?:^|\s){key}:\s*([\w.-]+)\s*$", response, re.I | re.M)
            value = match.group(1) if match else None
        if value != want:
            return False
    return True


def allow_request(output, account, partition, args, *, check_now=False):
    """Call under submit.lock. A test-only check is never an accepted job."""
    records = [read(p) for p in (output / "submissions").glob("*.json")]
    report = output / "report-submission.json"
    if report.is_file():
        records.append({"created": report.stat().st_mtime, **read(report)})
    times = [
        r.get("created", 0)
        for r in records
        if su_denied(r) and same_route(r, account, partition)
    ]
    if not times:
        return True
    last_denial = max(times)
    if any(
        r.get("job")
        and same_route(r, account, partition)
        and r.get("created", 0) > last_denial
        for r in records
    ):
        return True
    if not all(
        re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", x) for x in (account, partition)
    ):
        raise ValueError("Expected a single Slurm account and partition")
    marker = output / "su-checks" / account / (partition + ".json")
    previous = read(marker).get("checked", 0) if marker.is_file() else 0
    now = time.time()
    due = max(last_denial, previous) + RECHECK_SECONDS
    if now < due and not check_now:
        when = datetime.fromtimestamp(due).astimezone().isoformat(timespec="minutes")
        print(
            f"Waiting for SU allocation on {account}/{partition}; next check {when}",
            flush=True,
        )
        return False
    check_args = ["sbatch", "--test-only", *[s for s in args[1:] if s != "--parsable"]]
    try:
        test = subprocess.run(check_args, text=True, capture_output=True, timeout=45)
        ok = test.returncode == 0
        message = (test.stdout + test.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        message, ok = str(exc), False
    if not ok:
        # Rate-limit allocation-wide denials. Another model may fit after a shape-specific error.
        if SU_REASON in message.lower():
            atomic(marker, {"checked": now, "response": message[-2000:]})
        print(
            f"Slurm test-only declined on {account}/{partition}: {message[-1200:]}",
            flush=True,
        )
    return ok
