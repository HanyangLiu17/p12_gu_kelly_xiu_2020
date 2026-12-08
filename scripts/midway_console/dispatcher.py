"""tmux single-writer loop for console trials. The existing campaign has a separate ledger."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from catalog import read
from filelock import FileLock, Timeout
from trials import ACTIVE, request_paths
from workspace import HERE, OPS, Project, atomic


def run(spool, *, once=False):
    os.environ["GKX_RUN"] = str(spool)
    sys.path.insert(0, str(OPS))
    import controller as scheduler

    cfg = read(spool / "connection.json")
    atomic(spool / "owner.json", {"host": socket.getfqdn(), "pid": os.getpid()})
    from allocation import policy as initial_policy

    with FileLock(str(spool / "policy.lock")):
        if not (spool / "policy.json").exists():
            atomic(spool / "policy.json", initial_policy(Project(cfg)))
    ledger = (
        read(spool / "ledger.json")
        if (spool / "ledger.json").exists()
        else scheduler.initial()
    )
    tests, parts, last_resources = {}, {}, 0

    def folder(key):
        return spool / "requests" / key.split("/")[0]

    def done(key):
        f = folder(key) / "finished.json"
        if not f.is_file():
            return False
        try:
            artifact = read(f)
            model = key.split("/")[1]
            final = Path(artifact["path"])
            from engine import marked

            return (
                model in marked(final.parent)
                and read(final.parent / "complete.json")["signature"]
                == artifact["signature"]
            )
        except (ValueError, KeyError, TypeError, OSError):
            return False

    def checkpoint(key):
        return ",".join(
            f"{f.name}:{f.stat().st_mtime_ns}"
            for f in sorted((folder(key) / "work").glob("*.pkl"))
        )

    def terminal(key, item, state, code, policy):
        if code.split(":")[0] == "75" and state in {"FAILED", "COMPLETED"}:
            item["attempts"][-1].update(terminal=state, exit=code)
            item.update(state="WAIT", reason="Paused at a durable checkpoint")
        else:
            scheduler.terminal(
                key, item, state, code, policy, done=done, checkpoint=checkpoint
            )

    def command(policy, part, cpu, mem, minutes, token, key):
        return [
            "-A",
            policy["account"],
            "-p",
            part,
            "-N",
            "1",
            "-n",
            "1",
            "-c",
            str(cpu),
            "--mem",
            f"{mem}G",
            "-t",
            str(minutes),
            "--job-name",
            token,
            "--chdir",
            str(spool),
            "--output",
            str(spool / "logs/%x-%j.log"),
            str(HERE / "worker.sh"),
            cfg["python"],
            str(HERE / "worker.py"),
            str(folder(key)),
        ]

    while True:
        try:
            p = scheduler.policy()
            rows = scheduler.queue()
            tasks = ledger["tasks"]
            for f in request_paths(spool):
                spec = read(f)
                key = spec["id"] + "/" + spec["model"]
                tasks.setdefault(key, scheduler.entry())
            scheduler.reconcile(ledger, rows, p, done=done, on_terminal=terminal)
            # A completed worker may be visible before sacct is updated.
            for key, item in tasks.items():
                root = folder(key)
                if (
                    item["state"] != "DONE"
                    and (root / "finished.json").exists()
                    and done(key)
                ):
                    item["state"] = "DONE"
                if item["state"] == "SUBMITTED":
                    attempt = item["attempts"][-1]
                    if attempt.get("observed") == "PENDING" and attempt.get("job"):
                        paused = (root / "pause").exists()
                        if (
                            paused
                            and not attempt.get("hold_requested")
                            and attempt.get("reason") != "JobHeldUser"
                        ):
                            attempt["hold_requested"] = True
                            scheduler.put(ledger)
                            result = scheduler.invoke(
                                "scontrol", "hold", attempt["job"]
                            )
                            attempt["hold_requested"] = result.returncode == 0
                        elif not paused and attempt.get("hold_requested"):
                            result = scheduler.invoke(
                                "scontrol", "release", attempt["job"]
                            )
                            if result.returncode == 0:
                                attempt["hold_requested"] = False
                if (root / "retry").exists() and item["state"] == "BLOCKED":
                    item.update(state="WAIT", stalls=0, reason="Manual retry")
                    scheduler.put(ledger)
                    (root / "retry").unlink(missing_ok=True)
            if not parts or time.monotonic() - last_resources > 300:
                parts = scheduler.resources(p)
                last_resources = time.monotonic()
            submitted = 0
            active = sum(t["state"] in ACTIVE for t in tasks.values())
            for key, item in tasks.items():
                if submitted >= p["submit_per_poll"] or (
                    p["inflight"] and active >= p["inflight"]
                ):
                    break
                if item["state"] == "WAIT" and not (folder(key) / "pause").exists():
                    if scheduler.dispatch(
                        key,
                        item,
                        p,
                        parts,
                        rows,
                        ledger,
                        tests,
                        job_args=command,
                        checkpoint=checkpoint,
                    ):
                        submitted += 1
                        active += 1
            ledger.update(updated=time.time(), status="MONITORING")
            scheduler.put(ledger)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"Poll interrupted: {exc}", flush=True)
            if (spool / "ledger.json").is_file():
                ledger = read(spool / "ledger.json")
        if once:
            return ledger
        time.sleep(p["poll_seconds"] if "p" in locals() else 60)


if __name__ == "__main__":
    os.umask(0o077)
    root = Path(sys.argv[1])
    try:
        with FileLock(str(root / "controller.lock"), timeout=0):
            run(root)
    except Timeout:
        print("The dispatcher is already running.", flush=True)
