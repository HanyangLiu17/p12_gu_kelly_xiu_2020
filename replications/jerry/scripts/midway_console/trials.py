"""Durable one-year, one-model parameter-grid requests and their user controls."""

import datetime as dt
import re
import shlex
import subprocess
import sys

from catalog import read
from filelock import FileLock, Timeout
from workspace import HERE, atomic, existing_json, identity

ACTIVE = {"SUBMITTED", "INTENT", "UNKNOWN"}


def session_name(spool):
    return "gkx-console-" + identity(str(spool))[:12]


def ensure_dispatcher(project):
    spool = project.spool
    spool.mkdir(parents=True, exist_ok=True)
    with FileLock(str(spool / "launch.lock"), timeout=15):
        try:
            with FileLock(str(spool / "controller.lock"), timeout=0):
                pass
        except Timeout:
            return
        name = session_name(spool)
        if (
            subprocess.run(
                ["tmux", "has-session", "-t", "=" + name], capture_output=True
            ).returncode
            == 0
        ):
            return
        (spool / "logs").mkdir(exist_ok=True)
        command = shlex.join(
            [sys.executable, "-u", str(HERE / "dispatcher.py"), str(spool)]
        )
        log_path = shlex.quote(str(spool / "logs/controller.log"))
        subprocess.run(
            [
                "tmux",
                "new-session",
                "-d",
                "-s",
                name,
                "-c",
                str(spool),
                f"exec {command} >> {log_path} 2>&1",
            ],
            check=True,
        )


def submit(project, payload):
    from gkx.models import MODEL_NAMES, check_candidates, model_grid

    source = project.source(payload["source"])
    years = payload["years"]
    model = payload["model"]
    mode = payload.get("mode", "independent")
    if mode not in ("independent", "joint", "defaults"):
        raise ValueError("Choose a supported scheduling mode.")
    if (
        not isinstance(years, list)
        or not years
        or any(
            type(y) is not int or not source["first"] <= y <= source["last"]
            for y in years
        )
    ):
        raise ValueError("Select forecast years within the snapshot's eligible period.")
    if model not in MODEL_NAMES or payload["profile"] not in ("midway", "strict"):
        raise ValueError("Unknown model or profile.")
    candidates = (
        model_grid(model, payload["profile"], source["debug"])
        if mode == "defaults"
        else payload["candidates"]
    )
    check_candidates(model, candidates)
    if len(candidates) > 4000:
        raise ValueError("A joint grid supports up to 4,000 distinct candidates.")
    candidates = list({identity(p): p for p in candidates}.values())
    groups = [[p] for p in candidates] if mode == "independent" else [candidates]
    if len(set(years)) * len(groups) > 512:
        raise ValueError("Select at most 512 year/candidate combinations per batch.")
    src, src_hash = project.science(source)
    spool = project.spool
    spool.mkdir(parents=True, exist_ok=True)
    with FileLock(str(spool / "requests.lock"), timeout=30):
        atomic(spool / "connection.json", project.cfg)
        created, reused = [], []
        for year in sorted(set(years)):
            for group in groups:
                spec = dict(
                    snapshot=source["id"],
                    science=src_hash,
                    year=year,
                    model=model,
                    candidates=group,
                    profile=payload["profile"],
                    seed=32800,
                    release=project.cfg["commit"],
                )
                ident = identity(spec)[:24]
                file = spool / "requests" / ident / "spec.json"
                if file.is_file():
                    reused.append(ident)
                else:
                    spec.update(
                        id=ident,
                        mode=mode,
                        data=source["path"],
                        src=str(src),
                        debug=source["debug"],
                        created=dt.datetime.now()
                        .astimezone()
                        .isoformat(timespec="seconds"),
                    )
                    atomic(file, spec)
                    created.append(ident)
    ensure_dispatcher(project)
    return {"created": len(created), "existing": len(reused), "ids": created + reused}


def request_dir(project, ident):
    if not isinstance(ident, str) or not re.fullmatch("[a-f0-9]{24}", ident):
        raise ValueError("Choose a console trial.")
    folder = project.spool / "requests" / ident
    if not (folder / "spec.json").is_file():
        raise ValueError("No such console trial in this workspace.")
    return folder


def control(project, ident, action):
    folder = request_dir(project, ident)
    if action not in ("pause", "resume", "retry"):
        raise ValueError("Unknown trial action.")
    if (folder / "finished.json").is_file():
        raise ValueError("This trial already published its result.")
    if action == "pause":
        (folder / "pause").touch()
    elif action == "resume":
        (folder / "pause").unlink(missing_ok=True)
    else:
        current = existing_json(project.spool / "ledger.json", {}).get("tasks", {})
        key = ident + "/" + read(folder / "spec.json")["model"]
        if current.get(key, {}).get("state") != "BLOCKED":
            raise ValueError("Only a definitively failed trial can be retried.")
        (folder / "retry").touch()
    ensure_dispatcher(project)
    return {"action": action, "id": ident}


def request_paths(spool):
    return sorted(
        (spool / "requests").glob("*/spec.json"), key=lambda p: p.stat().st_mtime_ns
    )
