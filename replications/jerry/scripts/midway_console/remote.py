"""Finite JSON operations invoked over an authenticated SSH channel on a login node."""

import csv
import datetime as dt
import getpass
import json
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from catalog import describe, manifest, read
from filelock import FileLock, Timeout
from trials import control, ensure_dispatcher, request_dir, request_paths, submit
from workspace import OPS, RELEASE, Project, existing_json, tail


def command(*args, timeout=22):
    return subprocess.run(
        list(map(str, args)),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    ).stdout.strip()


def observed(errors, label, fn, fallback):
    try:
        return fn()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        errors.append(f"{label}: {detail.strip()[:350]}")
        return fallback


def fields(text, keys):
    return [
        dict(zip(keys, row[: len(keys)]))
        for line in text.splitlines()
        if len(row := line.split("|")) >= len(keys)
    ]


def limits(project):
    import controller

    errors = []
    policy = existing_json(
        project.spool / "policy.json",
        existing_json(project.run / "policy.json", controller.POLICY),
    )
    policy = dict(policy, account=project.cfg["account"])
    details = observed(
        errors, "Visible limits", lambda: controller.resources(policy), {}
    )
    totals = observed(
        errors,
        "Partition capacity",
        lambda: command("sinfo", "-h", "-o", "%P|%F|%C|%l"),
        "",
    )
    parts = []
    for row in fields(totals, ["name", "nodes", "cpus", "time"]):
        name = row["name"].rstrip("*")
        if name not in policy["partitions"]:
            continue
        cap = details.get(name, {})
        cpu_counts = row["cpus"].split("/")
        parts.append(
            dict(
                name=name,
                idle=int(cpu_counts[1]),
                total=int(cpu_counts[-1]),
                node_gib=sorted({round(m / 1024) for _, m in cap.get("nodes", [])}),
                nodes=row["nodes"],
                wall=row["time"],
                hours=cap.get("hours"),
                maxjobs=cap.get("maxjobs"),
                maxsubmit=cap.get("maxsubmit"),
                cpulimit=cap.get("cpu"),
                memlimit=cap.get("mem"),
                account_submit=cap.get(
                    "account_partition_submit", cap.get("account_submit")
                ),
            )
        )
    user = getpass.getuser()
    assoc = observed(
        errors,
        "Association limits",
        lambda: command(
            "sacctmgr",
            "-nP",
            "show",
            "assoc",
            "where",
            "user=" + user,
            "account=" + policy["account"],
            "format=Account,User,Partition,MaxJobs,MaxSubmit,MaxWall,GrpTRES",
        ),
        "",
    )
    quota = observed(
        errors, "Storage quota", lambda: command("quota", "-u", user, timeout=12), ""
    )
    for row in parts:
        for k, v in row.items():
            if isinstance(v, float) and not math.isfinite(v):
                row[k] = None
    return dict(
        partitions=parts,
        associations=assoc,
        quota=quota,
        account=policy["account"],
        warnings=errors,
        timestamp=time.time(),
    )


def overview(project):
    errors, campaigns, trial_rows, labels = [], [], [], {}
    sessions = observed(
        errors,
        "tmux on this login node",
        lambda: command("tmux", "list-sessions", "-F", "#{session_name}"),
        "",
    )
    for folder in project.campaigns():
        ledger = existing_json(folder / "ledger.json", {})
        cfg = existing_json(folder / "run.json", {})
        counts = {}
        for key, task in ledger.get("tasks", {}).items():
            state = task["state"]
            counts[state] = counts.get(state, 0) + 1
            for a in task["attempts"][-1:]:
                labels[a["token"]] = (key, folder / "logs", folder.name)
        campaigns.append(
            dict(
                name=folder.name,
                path=str(folder),
                asof=cfg.get("asof"),
                state=ledger.get(
                    "status", "Acquiring / preparing" if cfg else "Not initialized"
                ),
                counts=counts,
                owner=existing_json(folder / "owner.json", {}).get("host"),
                ready=(folder / "ready.json").is_file(),
                coverage=existing_json(folder / "coverage.json", {}),
                log=tail(folder / "logs/controller.log", 1600),
                error=existing_json(folder / "stage-error.json"),
            )
        )
    spool = project.spool
    ledger = existing_json(spool / "ledger.json", {}).get("tasks", {})
    for file in request_paths(spool):
        spec, root = read(file), file.parent
        task = ledger.get(spec["id"] + "/" + spec["model"], {})
        a = (task.get("attempts") or [{}])[-1]
        if a.get("token"):
            labels[a["token"]] = (
                f"{spec['year']}/{spec['model']}",
                spool / "logs",
                "Console",
            )
        end = existing_json(root / "finished.json", {})
        prog = existing_json(root / "progress.json", {})
        paused = (root / "pause").exists()
        state = "DONE" if end else task.get("state", "WAIT")
        if paused and state != "DONE":
            state = (
                "PAUSING"
                if a.get("observed") == "RUNNING" and task.get("state") == "SUBMITTED"
                else "PAUSED"
            )
        trial_rows.append(
            dict(
                id=spec["id"],
                year=spec["year"],
                model=spec["model"],
                candidates=len(spec["candidates"]),
                mode=spec["mode"],
                profile=spec["profile"],
                state=state,
                job=a.get("job"),
                progress=prog.get("message") or task.get("reason"),
                paused=paused,
                result=end,
                tries=len(task.get("attempts", [])),
                created=spec["created"],
            )
        )
    q = observed(
        errors,
        "Slurm queue",
        lambda: command(
            "squeue",
            "-h",
            "-r",
            "-u",
            getpass.getuser(),
            "-o",
            "%i|%A|%K|%j|%T|%P|%C|%m|%M|%l|%R|%Z",
        ),
        "",
    )
    jobs = fields(
        q,
        [
            "id",
            "raw",
            "index",
            "name",
            "state",
            "partition",
            "cpus",
            "memory",
            "elapsed",
            "limit",
            "reason",
            "directory",
        ],
    )
    for job in jobs:
        label = labels.get(job["name"])
        if label:
            key, logs, origin = label
            job.update(task=key, origin=origin)
            file = logs / f"{job['name']}-{job['raw']}.log"
        elif job["name"] in ("gkx-fit", "gkx-report", "gkx-prepare") and job[
            "directory"
        ] == str(project.base / "repo"):
            idx = job["index"]
            job.update(
                task=f"{1987 + int(idx)} / all models"
                if job["id"].startswith("64310264_") and idx.isdigit()
                else job["name"],
                origin="Legacy",
            )
            file = project.base / "slurm" / f"{job['name']}-{job['raw']}.log"
        else:
            continue
        if job["state"] in ("RUNNING", "COMPLETING"):
            job["progress"] = next(
                iter(reversed(tail(file, 1200).strip().splitlines())), ""
            )
    active = {j["id"]: j for j in jobs}
    for row in trial_rows:
        live = active.get(str(row["job"]), {})
        row["elapsed"] = live.get("elapsed")
        if live and row["state"] == "SUBMITTED":
            row["state"] = live["state"]
    sources, issues = project.sources()
    repos = []
    for p in project.repositories():
        rev = observed(
            errors,
            "Git revision",
            lambda: command("git", "-C", p, "rev-parse", "--short", "HEAD"),
            "",
        )
        repos.append(dict(path=str(p), commit=rev))
    return dict(
        host=socket.getfqdn(),
        user=getpass.getuser(),
        timestamp=time.time(),
        jobs=jobs,
        campaigns=campaigns,
        trials=trial_rows,
        sources=sources,
        repos=repos,
        sessions=sessions.splitlines(),
        dispatcher=tail(spool / "logs/controller.log", 1100),
        raw=[
            str(p)
            for p in (
                project.data / "inputs",
                project.data / "transfers",
                project.run / "_data/inputs",
                project.run / "_data/transfers",
            )
            if p.is_dir()
        ],
        warnings=errors + issues,
    )


def recent(project):
    since = (dt.date.today() - dt.timedelta(days=7)).isoformat()
    text = command(
        "sacct",
        "-X",
        "-nP",
        "-u",
        getpass.getuser(),
        "-S",
        since,
        "-o",
        "JobID%40,JobName%48,State%30,Partition,Start,Elapsed,Timelimit,ExitCode",
    )
    return fields(
        text, ["id", "name", "state", "partition", "start", "elapsed", "limit", "exit"]
    )[-300:][::-1]


def fresh(project, label):
    if not isinstance(label, str) or not re.fullmatch(
        "[A-Za-z0-9][A-Za-z0-9_-]{0,55}", label
    ):
        raise ValueError(
            "Use a campaign name of 1–56 letters, digits, underscores or hyphens."
        )
    folder = project.campaign_root / label
    if folder.resolve() == project.run.resolve():
        raise ValueError("The observed campaign is read-only here.")
    if folder.is_symlink() or any(
        folder.resolve() == p.resolve() or folder.resolve() in p.resolve().parents
        for p in (
            project.base,
            project.data,
            project.run,
            project.space / "releases",
            project.space / "experiments",
        )
    ):
        raise ValueError("Choose a dedicated new campaign directory.")
    if (
        folder.exists()
        and any(folder.iterdir())
        and not (folder / "run.json").is_file()
    ):
        raise ValueError("The campaign directory is occupied by another project.")
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        GKX_ROOT=str(project.base),
        GKX_RUN=str(folder),
        GKX_PYTHON=project.cfg["python"],
        WRDS_USER=project.cfg["wrds_user"],
    )
    env["GKX_REPO"] = str(
        next(
            p
            for p in project.repositories()
            if (p / "src/gkx/pipeline/model_tasks.py").is_file()
        )
    )
    with FileLock(str(folder.parent / (label + ".start.lock")), timeout=30):
        busy = False
        if (folder / "run.json").exists():
            try:
                with FileLock(str(folder / "controller.lock"), timeout=0):
                    pass
            except Timeout:
                busy = True
        if not busy:
            subprocess.run(
                ["bash", OPS / "gkx.sh", "start"],
                env=env,
                check=True,
                capture_output=True,
                text=True,
                timeout=150,
            )
    info = existing_json(folder / "owner.json", {}) if busy else {}
    host = info.get("host") or socket.getfqdn()
    if "." not in host:
        host += ".rcc.uchicago.edu"
    attach = shlex.join(
        [
            "env",
            "GKX_ROOT=" + str(project.base),
            "GKX_RUN=" + str(folder),
            "bash",
            str(folder / "ops/gkx.sh"),
            "attach",
        ]
    )
    return dict(path=str(folder), host=host, command=attach)


def finish_import(project, params):
    ident, upload = params["id"], params["upload"]
    if not re.fullmatch("[a-f0-9]{64}", ident) or not re.fullmatch(
        "[a-f0-9]{32}", upload
    ):
        raise ValueError("Invalid transfer identifier")
    stage = project.space / "incoming" / upload
    target = project.space / "imports" / ident
    if describe(stage)["id"] != ident:
        raise ValueError("Transferred manifest mismatch")
    expected = manifest(stage / "manifest.json")["sha256"]
    if set(params["sizes"]) != set(expected):
        raise ValueError("Transferred file list differs from the manifest.")
    for n, size in params["sizes"].items():
        if (stage / n).stat().st_size != size:
            raise ValueError("Transferred file size mismatch")
    target.parent.mkdir(exist_ok=True, parents=True)
    with FileLock(str(target) + ".lock"):
        if target.exists():
            if describe(target)["id"] != ident:
                raise ValueError("Conflicting published import")
            shutil.rmtree(stage)
        else:
            stage.rename(target)
    return str(target)


def main(message):
    project = Project(message["config"])
    # Each SSH call has its own process. Imports below target this release and spool.
    os.environ.update(
        GKX_ROOT=str(project.base),
        GKX_RUN=str(project.spool),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    sys.path[:0] = [str(RELEASE / "src"), str(OPS)]
    action, p = message["action"], message.get("params", {})
    if action == "overview":
        return overview(project)
    if action == "limits":
        return limits(project)
    if action == "recent":
        return recent(project)
    if action in ("submit", "grid") and p.get("source"):
        src = project.source_tree(project.source(p["source"]))
        sys.path.insert(0, str(src))
    if action in ("performance", "lineage", "inspect_source"):
        from evidence import forecasts, inspect_snapshot, lineage

        if action == "performance":
            return forecasts(project, p)
        if action == "lineage":
            return lineage(project)
        return inspect_snapshot(project, p["id"])
    if action in ("policy", "set_policy"):
        from allocation import policy, update

        return policy(project) if action == "policy" else update(project, p)
    if action == "grid":
        from gkx.models import model_grid

        return model_grid(p["model"], p["profile"], bool(p.get("debug")))
    if action == "submit":
        return submit(project, p)
    if action in ("pause", "resume", "retry"):
        return control(project, p["id"], action)
    if action == "reconnect":
        if request_paths(project.spool):
            ensure_dispatcher(project)
        return {"connected": True}
    if action == "fresh":
        return fresh(project, p["name"])
    if action == "finish_import":
        return finish_import(project, p)
    if action == "source":
        return project.source(p["id"])
    if action == "detail":
        folder = request_dir(project, p["id"])
        spec = read(folder / "spec.json")
        task = (
            existing_json(project.spool / "ledger.json", {})
            .get("tasks", {})
            .get(spec["id"] + "/" + spec["model"], {})
        )
        attempts = task.get("attempts", [])
        log = ""
        if attempts and attempts[-1].get("job"):
            a = attempts[-1]
            log = tail(project.spool / "logs" / f"{a['token']}-{a['job']}.log", 6500)
        result = existing_json(folder / "finished.json")
        preview = []
        if result:
            from itertools import islice

            with (Path(result["path"]) / "predictions.csv").open() as f:
                preview = list(islice(csv.DictReader(f), 3))
        return dict(
            spec=spec, attempts=attempts, log=log, result=result, predictions=preview
        )
    raise ValueError("Unknown operation")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        value = main(json.load(sys.stdin))
        print(json.dumps({"value": value}, allow_nan=False, default=str))
    except Exception as exc:
        print(json.dumps({"error": (getattr(exc, "stderr", "") or str(exc))[-2200:]}))
        sys.exit(1)
