"""Inspect a frozen Jerry campaign and create a targeted, restartable repair plan."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

FILES = ("fit.json", "predictions.csv", "importance.csv", "checkpoint.pkl")
PENALIZED = {"ENet", "GLM"}
ACTIVE = {"SUBMITTED", "INTENT", "UNKNOWN"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, allow_nan=False, indent=2)
    os.replace(f.name, path)


def check_fit(folder, year, model, profile, *, historical=True):
    for n in FILES:
        p = folder / n
        if not p.is_file() or not p.stat().st_size:
            raise ValueError(f"missing or empty {n}")
    f = read(folder / "fit.json")
    if (f["year"], f["model"], f["profile"], f["debug"]) != (
        year,
        model,
        profile,
        not historical,
    ):
        raise ValueError("year/model/profile/sample mismatch")
    dates = [f[k] for k in ("train_months", "validation_months", "test_months")]
    if not (
        dates[0][0]
        <= dates[0][1]
        < dates[1][0]
        <= dates[1][1]
        < dates[2][0]
        <= dates[2][1]
        and int(dates[2][0][:4]) == int(dates[2][1][:4]) == year
    ):
        raise ValueError("invalid training, validation or forecast dates")
    if min(f[k] for k in ("train_rows", "validation_rows", "test_rows")) <= 0:
        raise ValueError("empty time split")
    trials = f["validation_scores"]
    if (
        not trials
        or not all(
            math.isfinite(s["validation_mse"]) and s["validation_mse"] >= 0
            for s in trials
        )
        or min(trials, key=lambda s: s["validation_mse"])["params"] != f["selected"]
    ):
        raise ValueError("winner differs from the validation search")
    return f


def size_time(folder):
    identity = {}
    for name in FILES:
        stat = (folder / name).stat()
        identity[name] = [stat.st_size, stat.st_mtime_ns]
    return identity


def certified_candidate(entry):
    opt = entry.get("optimizer") or {}
    tolerance = opt.get("kkt_tolerance", 0)
    residual = opt.get("kkt_residual", float("inf"))
    return (
        opt.get("converged") is True
        and 0 <= residual <= tolerance <= 1e-7
        and tolerance > 0
    )


def catalog(run, repair=None):
    run = run.resolve()
    repair = repair.resolve() if repair is not None else None
    info, cfg, led = (read(run / f"{n}.json") for n in ("ready", "run", "ledger"))
    quality = {}
    if repair is not None and (repair / "quality.json").is_file():
        snapshot = read(repair / "quality.json")
        if snapshot["signature"] != info["signature"]:
            raise ValueError("Quality audit belongs to a different campaign")
        quality = snapshot["items"]
    rows = []
    for year in range(info["first_year"], info["last_year"] + 1):
        for model, source in info["models"].items():
            task = led["tasks"].get(f"{year}/{model}", {})
            att = (task.get("attempts") or [{}])[-1]
            state = task.get("state", "UNLISTED")
            row = dict(
                year=year,
                model=model,
                state=state,
                job=att.get("job"),
                last_slurm=att.get("terminal", att.get("observed", "")),
                attempts=len(task.get("attempts", [])),
                decision="",
                detail="",
                path="",
                iterations=None,
                converged=None,
                source="campaign",
                signature=source["signature"],
                replay_status="unchecked",
                solver_evidence="",
            )
            locations = [
                (Path(source["path"]) / "years" / str(year), source["signature"]),
                (Path(info["experiment"]) / "years" / str(year), info["signature"]),
            ]
            issues = []
            for d, sig in locations:
                if not (d / "complete.json").is_file():
                    continue
                try:
                    mark = read(d / "complete.json")
                    if (mark["signature"], mark["year"]) != (
                        sig,
                        year,
                    ) or model not in mark["models"]:
                        raise ValueError("marker mismatch")
                    f = check_fit(d / model, year, model, cfg["profile"])
                except (OSError, KeyError, TypeError, ValueError) as e:
                    issues.append(str(e))
                    continue
                opt = f.get("optimizer", {})
                row.update(
                    path=str(d / model),
                    iterations=opt.get("iterations"),
                    converged=opt.get("converged"),
                    decision="accept",
                )
                if model in PENALIZED:
                    row["solver_evidence"] = (
                        "selected fit"
                        if any("optimizer" not in s for s in f["validation_scores"])
                        else "validation grid"
                    )
                if model in PENALIZED and (
                    opt.get("converged") is not True
                    or any(
                        s.get("optimizer", {}).get("converged") is False
                        for s in f["validation_scores"]
                    )
                ):
                    row.update(
                        decision="refit", detail="optimizer did not certify convergence"
                    )
                break
            if not row["decision"]:
                row.update(
                    decision="refit" if state in {"BLOCKED", "DONE"} else "controller",
                    detail="; ".join(issues)
                    or task.get("reason")
                    or "no matching complete model",
                )
            if state in ACTIVE and row["decision"] != "accept":
                row["decision"] = "in_flight"
            if repair is not None:
                d = repair / "accepted" / str(year) / model
                if (d / "recovery.json").exists():
                    try:
                        rec = read(d / "recovery.json")
                        if (rec["source_signature"], rec["campaign_signature"]) != (
                            source["signature"],
                            info["signature"],
                        ):
                            raise ValueError(
                                "Repair belongs to another campaign or model"
                            )
                        f = check_fit(d, year, model, cfg["profile"])
                        if any(
                            rec["bytes"][n] != (d / n).stat().st_size for n in FILES
                        ):
                            raise ValueError(
                                "Repair file size differs from acceptance receipt"
                            )
                        if model in PENALIZED and not all(
                            certified_candidate(entry)
                            for entry in [f, *f["validation_scores"]]
                        ):
                            raise ValueError(
                                "Missing or failed candidate KKT certificate"
                            )
                    except (KeyError, TypeError, OSError, ValueError) as exc:
                        row.update(
                            decision="inspect",
                            source="repair",
                            path="",
                            detail=f"{d}: {exc}",
                        )
                    else:
                        opt = f.get("optimizer", {})
                        row.update(
                            decision="accept",
                            source="repair",
                            path=str(d),
                            detail="",
                            iterations=opt.get("iterations"),
                            converged=opt.get("converged"),
                            solver_evidence="full-grid KKT"
                            if model in PENALIZED
                            else "",
                            replay_status="at repair acceptance",
                        )
                elif d.exists():
                    row.update(
                        decision="inspect",
                        source="repair",
                        path="",
                        detail=f"Missing recovery receipt at {d}",
                    )
            q = quality.get(f"{year}/{model}", {})
            if row["path"] and q.get("path") == row["path"]:
                try:
                    current = q.get("identity") == size_time(Path(row["path"]))
                except OSError:
                    current = False
                if current:
                    row["replay_status"] = "verified" if q["ok"] else "failed"
                    if not q["ok"]:
                        decision = (
                            "inspect"
                            if row["source"] == "repair"
                            else ("in_flight" if state in ACTIVE else "refit")
                        )
                        row.update(
                            decision=decision,
                            detail="replay: " + q.get("issue", "failed"),
                        )
            rows.append(row)
    return rows


def scheduler(run):
    try:
        r = subprocess.run(
            ["squeue", "-u", os.environ["USER"], "-h", "-o", "%i|%j|%T|%M|%l|%R"],
            text=True,
            capture_output=True,
            timeout=12,
            check=True,
        )
    except (OSError, KeyError, subprocess.SubprocessError) as e:
        print(f"Slurm queue unavailable: {e}", flush=True)
        return {"available": False, "error": str(e)}
    print("job | name | state | elapsed | limit | node/reason")
    rows = []
    columns = ("job", "name", "state", "elapsed", "limit", "reason")
    for line in r.stdout.splitlines():
        print(line)
        fields = line.strip().split("|", 5)
        if len(fields) == len(columns):
            rows.append(dict(zip(columns, fields)))
    return {"available": True, "jobs": rows}


PROGRESS = re.compile(
    r"^(?P<time>\d{4}-\d{2}-\d{2}T\S+) (?P<stage>GBRT path \d+/\d+|\S+ importance): "
    r"(?P<value>\d+)/(?P<total>\d+) (?P<unit>rows|trees)$"
)


def tail(path, limit=220):
    try:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 32768))
            lines = f.read().decode(errors="replace").splitlines()
    except FileNotFoundError:
        return ""
    last = next((line[-limit:] for line in reversed(lines) if line.strip()), "")
    solver_pattern = r"penalty=(\S+) steps=(\d+)/(\d+) active=\S+ preceding_full_KKT=\S+ elapsed_s=(\d+)"
    now = re.search(solver_pattern, last)
    if now:
        for line in reversed(lines[:-1]):
            old = re.search(solver_pattern, line)
            if not old:
                if " candidate " in line:
                    break
                continue
            if old[1] != now[1] or old[3] != now[3]:
                break
            steps, seconds = int(now[2]) - int(old[2]), int(now[4]) - int(old[4])
            if min(steps, seconds) > 0:
                return f"{last} | {60 * steps / seconds:.1f} solver steps/min"
            break
        return last
    latest = PROGRESS.match(last)
    if latest is None:
        return last
    for line in reversed(lines[:-1]):
        prior = PROGRESS.match(line)
        if prior is None:
            continue
        if (prior["stage"], prior["total"]) != (latest["stage"], latest["total"]):
            break
        seconds = (
            datetime.fromisoformat(latest["time"])
            - datetime.fromisoformat(prior["time"])
        ).total_seconds()
        units = int(latest["value"]) - int(prior["value"])
        if seconds > 0 and units > 0:
            rate = units / seconds
            remaining = (int(latest["total"]) - int(latest["value"])) / rate
            return f"{last} | {rate * 3600:.0f} {latest['unit']}/h | stage ETA {remaining / 60:.1f} min"
    return last


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", newline="", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--repair", type=Path)
    p.add_argument("--csv", type=Path)
    p.add_argument(
        "--json",
        type=Path,
        help="Atomically replace a portable model-year status snapshot",
    )
    p.add_argument("--watch", type=int, metavar="SECONDS")
    p.add_argument("--slurm", action="store_true")
    a = p.parse_args()
    run = a.run.resolve()
    previous = None
    if a.watch is not None and a.watch < 5:
        p.error("watch interval must be at least five seconds")
    while True:
        rows = catalog(run, a.repair)
        now = time.time()
        counts = Counter(r["decision"] for r in rows)
        ok = counts["accept"]
        total = len(rows)
        print(
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            f"{ok}/{total} accepted after metadata checks",
            dict(counts),
        )
        replay_counts = Counter(r["replay_status"] for r in rows)
        print("Checkpoint replay:", dict(replay_counts))
        if previous is None:
            previous = (now, ok)
        elif now > previous[0]:
            rate = 3600 * (ok - previous[1]) / (now - previous[0])
            print(
                f"Observed net accepted fits per hour since monitor start: {rate:.2f}"
            )
        if a.csv:
            write_csv(a.csv, rows)
        queue = scheduler(run) if a.slurm else None
        stages = {}
        ledger = read(run / "ledger.json")["tasks"]
        for r in rows:
            if r["decision"] in ("refit", "inspect"):
                print(
                    f"  {r['decision']} {r['year']}/{r['model']}: {r['detail']} (iterations={r['iterations']}, last Slurm={r['last_slurm']})"
                )
            if r["decision"] == "in_flight" and r["job"]:
                att = ledger[f"{r['year']}/{r['model']}"]["attempts"][-1]
                path = run / "logs" / f"{att['token']}-{att['job']}.log"
                line = tail(path)
                if line:
                    stages[str(r["job"])] = line
                    print(
                        f"  {r['year']}/{r['model']} job={r['job']} log_age_min={(now - path.stat().st_mtime) / 60:.1f} {line}"
                    )
        if a.repair and (a.repair / "logs").is_dir():
            for log in sorted(
                (a.repair / "logs").glob("*.log"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:8]:
                stages[log.name] = tail(log)
                print("  repair", log.name, stages[log.name])
        if a.json:
            atomic(
                a.json,
                dict(
                    observed_utc=datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                    campaign_signature=read(run / "ready.json")["signature"],
                    decisions=dict(counts),
                    replay=dict(replay_counts),
                    slurm=queue,
                    stages=stages,
                    model_years=rows,
                ),
            )
        sys.stdout.flush()
        if not a.watch:
            return
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
