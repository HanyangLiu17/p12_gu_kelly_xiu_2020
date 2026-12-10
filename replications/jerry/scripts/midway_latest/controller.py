"""Single-writer Slurm dispatcher. The scheduler enforces all association and QoS limits."""

import collections
import datetime as dt
import hashlib
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

from common import NAMES, RUN, USER, events, read, save
from filelock import FileLock, Timeout

POLICY = {
    "account": "finm32800",
    "poll_seconds": 60,
    "submit_per_poll": 12,
    "inflight": 0,
    "unknown_submit_window": 64,
    "partitions": {
        "caslake": {"ceiling_hours": 48},
        "beagle3-bigmem": {"ceiling_hours": 48},
        "beagle3-long": {"ceiling_hours": 96, "after_timeout": True},
    },
    "classes": {
        "prepare": [8, 120, 24],
        "report": [4, 110, 16],
        "light": [4, 64, 12],
        "ENet": [6, 80, 24],
        "GLM": [8, 120, 36],
        "RF": [12, 112, 24],
        "GBRT": [2, 112, 48],
        "NN": [8, 96, 30],
    },
    "no_progress_retries": 3,
    "accounting_grace_seconds": 600,
}
TERMINAL = {
    "COMPLETED",
    "CANCELLED",
    "FAILED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "BOOT_FAIL",
    "PREEMPTED",
    "DEADLINE",
    "REVOKED",
    "SPECIAL_EXIT",
}
RETRYABLE = {"OUT_OF_MEMORY", "TIMEOUT", "NODE_FAIL", "BOOT_FAIL", "PREEMPTED"}
MODELS_ORDER = (
    "GBRT",
    "OLS-3",
    "GLM",
    "PLS",
    "NN3",
    "RF",
    "OLS",
    "ENet",
    "NN1",
    "PCR",
    "NN2",
    "NN4",
    "NN5",
)


def invoke(*args):
    return subprocess.run(
        list(map(str, args)), text=True, capture_output=True, timeout=75, check=False
    )


def checked(*args):
    p = invoke(*args)
    if p.returncode:
        raise RuntimeError(
            " ".join(str(x) for x in args[:2]) + ": " + p.stderr.strip()[-700:]
        )
    return p.stdout


def wall_hours(s):
    if not s or s.lower() in (
        "infinite",
        "unlimited",
        "notset",
        "partition_limit",
        "n/a",
    ):
        return math.inf
    days, sep, tail = s.partition("-")
    days, tail = (int(days), tail) if sep else (0, days)
    v = [int(n) for n in tail.split(":")]
    if len(v) == 3:
        h, m, se = v
    elif len(v) == 2:
        h, m, se = (v[0], v[1], 0) if sep else (0, *v)
    else:
        h, m, se = (v[0], 0, 0) if sep else (0, v[0], 0)
    return days * 24 + h + m / 60 + se / 3600


def num(s):
    return int(s) if str(s).isdigit() else None


def mem_mib(v):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)", v.upper())
    return (
        float(m[1]) * {"": 1, "K": 1 / 1024, "M": 1, "G": 1024, "T": 1024**2}[m[2]]
        if m
        else math.inf
    )


def policy():
    p = RUN / "policy.json"
    if not p.exists():
        save(p, POLICY)
    x = read(p)
    if (
        x["poll_seconds"] < 15
        or x["submit_per_poll"] < 1
        or x["inflight"] < 0
        or x["unknown_submit_window"] < 1
        or not x["partitions"]
    ):
        raise ValueError("Invalid policy.json")
    return x


def resources(p):
    parts = p["partitions"]
    names = ",".join(parts)
    rows = checked("sinfo", "-h", "-N", "-o", "%P|%N|%c|%m|%l|%C|%t")
    out = {}
    for line in rows.splitlines():
        f = line.split("|")
        if len(f) != 7:
            continue
        name, node, c, m, w, nums, state = f
        name = name.rstrip("*")
        if name not in parts:
            continue
        item = out.setdefault(
            name,
            {
                "nodes": [],
                "hours": min(parts[name]["ceiling_hours"], wall_hours(w)),
                "maxjobs": None,
                "maxsubmit": None,
                "cpu": None,
                "mem": None,
                "idle_cpus": 0,
            },
        )
        item["nodes"].append((int(c.rstrip("+")), int(m.rstrip("+"))))
        if state.rstrip("*~#") in {"idle", "mix", "alloc"}:
            item["idle_cpus"] += int(nums.split("/")[1])
    if not out:
        raise RuntimeError(f"No configured partitions visible: {names}")
    qos_text = ""
    if shutil.which("sacctmgr"):
        q = invoke(
            "sacctmgr",
            "-nP",
            "show",
            "qos",
            "format=Name,MaxWall,MaxJobsPU,MaxSubmitPU,MaxTRESPU",
        )
        if q.returncode == 0:
            qos_text = q.stdout
    for line in qos_text.splitlines():
        fields = line.rstrip().split("|")
        if len(fields) < 5:
            continue
        name, w, j, s, t = fields[:5]
        if name not in out:
            continue
        item = out[name]
        item["hours"] = min(item["hours"], wall_hours(w))
        item["maxjobs"] = num(j)
        item["maxsubmit"] = num(s)
        tres = dict(k.split("=", 1) for k in t.split(",") if "=" in k)
        item["cpu"] = num(tres.get("cpu", ""))
        item["mem"] = mem_mib(tres["mem"]) if "mem" in tres else None
    if shutil.which("sacctmgr"):
        assoc = invoke(
            "sacctmgr",
            "-nP",
            "show",
            "assoc",
            "where",
            "user=" + USER,
            "account=" + p["account"],
            "format=Account,User,Partition,MaxSubmit,MaxWall",
        )
        if assoc.returncode == 0:
            for line in assoc.stdout.splitlines():
                values = line.split("|")
                if len(values) < 5:
                    continue
                account, user, partition, limit, wall = values[:5]
                if account != p["account"] or user != USER:
                    continue
                for name, item in out.items():
                    if partition and name != partition:
                        continue
                    item["hours"] = min(item["hours"], wall_hours(wall))
                    if num(limit) is not None:
                        field = (
                            "account_partition_submit"
                            if partition
                            else "account_submit"
                        )
                        item[field] = min(item.get(field, math.inf), num(limit))
    return out


def queue():
    data = checked("squeue", "-h", "-r", "-u", USER, "-o", "%i|%j|%T|%P|%a|%C|%R")
    return [line.split("|", 6) for line in data.splitlines() if line.count("|") >= 6]


def acct(ids, names, since):
    fields = [
        "-nP",
        "-X",
        "-u",
        USER,
        "-o",
        "JobIDRaw,JobName%48,State%40,ExitCode",
    ]
    lines = []
    for flag, terms in (("-j", sorted(set(ids))), ("--name", sorted(set(names)))):
        for i in range(0, len(terms), 80):
            lines += checked(
                "sacct", *fields, "-S", since, flag, ",".join(terms[i : i + 80])
            ).splitlines()
    records = {}
    for line in lines:
        f = line.split("|")
        if len(f) >= 4 and f[0].isdigit():
            records[f[1]] = (f[0], f[2].split()[0].rstrip("+"), f[3])
    return records


def initial():
    return {
        "since": dt.date.today().isoformat(),
        "tasks": {},
        "status": "STARTING",
        "start": time.time(),
    }


def entry():
    return {"state": "WAIT", "attempts": [], "oom": 0, "timeout_count": 0, "stalls": 0}


def key_args(key):
    if key in ("prepare", "report"):
        return [key]
    y, n = key.split("/")
    return ["fit", y, n]


def shape(key, item, p):
    model = key.split("/")[-1]
    category = (
        model if model in p["classes"] else "NN" if model.startswith("NN") else "light"
    )
    c, m, h = p["classes"][category]
    return (
        int(c),
        math.ceil(m * 1.45 ** item["oom"]),
        min(h * (1.5 ** min(item["timeout_count"], 8)), 24 * 365),
    )


def marker(key):
    try:
        return _marker(key)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return False


def _marker(key):
    if key == "prepare":
        ready = read(RUN / "ready.json")
        snap = Path(ready["snapshot"])
        return set(ready["models"]) == set(NAMES) and all(
            (snap / k).is_file()
            for k in (
                "manifest.json",
                "panel.parquet",
                "monthly.parquet",
                "coverage.parquet",
            )
        )
    if key == "report":
        ready = read(RUN / "ready.json")
        final = read(RUN / "finished.json")
        out = Path(final["exhibits"])
        return (
            final["train_end"] == ready["train_end"]
            and final["report_end"] == ready["report_end"]
            and read(out / "manifest.json")["signature"] == ready["signature"]
            and all(
                p.is_file() and p.stat().st_size
                for p in (
                    RUN / "scores-all.csv",
                    RUN / "scores-monthly.csv",
                    out / "model_summary.csv",
                    out / "validation.csv",
                )
            )
        )
    y, n = key.split("/")
    info = read(RUN / "ready.json")
    src = info["models"][n]
    from engine import marked

    for path, sig in (
        (Path(src["path"]), src["signature"]),
        (Path(info["experiment"]), info["signature"]),
    ):
        folder = path / "years" / y
        if not (folder / "complete.json").exists():
            continue
        if read(folder / "complete.json")["signature"] == sig and n in marked(folder):
            return True
    return False


def progress(key):
    if key == "prepare":
        years = sorted((RUN / "work").glob("prepare-*/*.json"))
        return str(years[-1].name) if years else ""
    if "/" not in key:
        return ""
    y, n = key.split("/")
    state = read(RUN / "ready.json")["models"][n]["signature"]
    folder = RUN / "work" / f"{y}-{n}-{state}"
    if not folder.exists():
        return ""
    return ",".join(
        f"{f.name}-{f.stat().st_mtime_ns}" for f in sorted(folder.glob("*.pkl"))
    )


def terminal(key, item, st, code, p, *, done=None, checkpoint=None):
    if (done or marker)(key):
        item["state"] = "DONE"
        return
    att = item["attempts"][-1]
    att["terminal"] = st
    att["exit"] = code
    if st == "FAILED" and att.get("job"):
        log = RUN / "logs" / f"{att['token']}-{att['job']}.log"
        if log.exists():
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 32768))
                tail = f.read().decode(errors="replace")
            if re.search(
                r"oom[_-]kill|out of memory|MemoryError:|std::bad_alloc", tail, re.I
            ):
                st = "OUT_OF_MEMORY"
                att["retry_classification"] = st
    if st not in RETRYABLE:
        item.update(
            state="BLOCKED",
            reason=f"{st} exit={code}; see logs/{att['token']}-{att.get('job', '?')}.log",
        )
        return
    current = (checkpoint or progress)(key)
    made_progress = bool(current and current != att.get("progress", ""))
    if st == "OUT_OF_MEMORY":
        item["oom"] += 1
    if st == "TIMEOUT":
        item["timeout_count"] += 1
    item["stalls"] = 0 if made_progress else item["stalls"] + 1
    if st != "OUT_OF_MEMORY" and item["stalls"] > p["no_progress_retries"]:
        item.update(
            state="BLOCKED",
            reason=f"{st} repeated without a durable advance; check the log, resource class and policy",
        )
    else:
        item.update(state="WAIT", reason=f"{st}; retry planned")


def reconcile(ledger, q, p, *, done=None, on_terminal=None):
    is_done = done or marker
    active = {r[1]: (r[0], r[2], r[6]) for r in q}
    todo = [
        (k, v, v["attempts"][-1])
        for k, v in ledger["tasks"].items()
        if v["state"] in ("SUBMITTED", "INTENT", "UNKNOWN")
    ]
    absent = [a for k, v, a in todo if a["token"] not in active]
    records = (
        acct(
            [a["job"] for a in absent if a.get("job")],
            [a["token"] for a in absent if not a.get("job")],
            ledger["since"],
        )
        if absent
        else {}
    )
    now = time.time()
    for key, item, a in todo:
        token = a["token"]
        if token in active:
            job, state, reason = active[token]
            a["job"] = job
            a["observed"] = state
            a["reason"] = reason
            item["state"] = "SUBMITTED"
            a.pop("missing_since", None)
        elif token in records:
            job, state, code = records[token]
            a["job"] = job
            a["observed"] = state
            if state in TERMINAL:
                if (
                    state == "COMPLETED"
                    and not is_done(key)
                    and now - a.setdefault("missing_since", now)
                    < min(120, p["accounting_grace_seconds"])
                ):
                    continue
                (on_terminal or terminal)(key, item, state, code, p)
            else:
                item["state"] = "SUBMITTED"
        elif is_done(key):
            item["state"] = "DONE"
        elif now - a.setdefault("missing_since", now) >= p["accounting_grace_seconds"]:
            item.update(
                state="UNKNOWN",
                reason=f"No definitive Slurm receipt for {token}; reconcile before resubmitting",
            )


def options(key, item, p, parts, q):
    c, m, h = shape(key, item, p)
    choices = []
    used_memory = max(
        (
            a.get("GiB", 0)
            for a in item["attempts"]
            if a.get("retry_classification", a.get("terminal")) == "OUT_OF_MEMORY"
        ),
        default=0,
    )
    for name, s in parts.items():
        if (
            p["partitions"].get(name, {}).get("after_timeout")
            and not item["timeout_count"]
        ):
            continue
        if s["maxjobs"] == 0:
            continue
        active = [r for r in q if name in r[3].split(",")]
        limit = s["maxsubmit"]
        if limit is None:
            limit = max(p["unknown_submit_window"], s["maxjobs"] or 0)
        own_account = [r for r in q if r[4] == p["account"]]
        if len(own_account) >= s.get("account_submit", math.inf) or sum(
            name in r[3].split(",") for r in own_account
        ) >= s.get("account_partition_submit", math.inf):
            continue
        if len(active) >= limit:
            continue
        if s["cpu"] is not None and c > s["cpu"]:
            continue
        capacities = [mem for cpu, mem in s["nodes"] if cpu >= c]
        if not capacities:
            continue
        ceiling = (
            min(max(capacities), s["mem"] if s["mem"] is not None else math.inf) // 1024
        )
        requested = m
        if m > ceiling:
            if not used_memory or ceiling <= used_memory:
                continue
            requested = int(ceiling)
        if used_memory and requested <= used_memory:
            continue
        hours = min(h, s["hours"])
        if hours < 1 / 60:
            continue
        # Favor sustained throughput. The small bigmem partition remains available for retries.
        backlog = sum(r[2] == "PENDING" for r in active)
        capacity = max(
            1,
            min(
                s["maxjobs"] or sum(x[0] for x in s["nodes"]) // c,
                (s["cpu"] or sum(x[0] for x in s["nodes"])) // c,
            ),
        )
        preference = 0 if name == "caslake" else (0.12 if h > 36 or m > 150 else 2)
        priority = (
            0.6 * (h - hours) / max(h, 1)
            + backlog / capacity
            + preference
            - min(s["idle_cpus"] / max(1, c), 1) * 0.12
        )
        if requested < m:
            priority += 10
        choices.append((priority, name, c, requested, max(1, math.floor(hours * 60))))
        # A partition may publish infinite walltime while an association enforces 36h/24h.
        for short in (36, 24, 12):
            if short < hours:
                choices.append(
                    (
                        priority + 20 + (hours - short) / 24,
                        name,
                        c,
                        requested,
                        short * 60,
                    )
                )
    return sorted(choices)


def submit_args(p, name, c, m, minutes, token, key):
    return [
        "-A",
        p["account"],
        "-p",
        name,
        "-N",
        "1",
        "-n",
        "1",
        "-c",
        str(c),
        "--mem",
        f"{m}G",
        "-t",
        str(minutes),
        "--job-name",
        token,
        "--chdir",
        str(RUN),
        "--output",
        str(RUN / "logs/%x-%j.log"),
        str(RUN / "ops/worker.sh"),
        str(RUN),
        *key_args(key),
    ]


def classify(err):
    t = err.lower()
    if any(
        x in t
        for x in ("socket", "temporarily", "controller", "timed out", "connection")
    ):
        return "unknown"
    if any(
        x in t
        for x in (
            "submitjoblimit",
            "qosmaxsubmit",
            "queue full",
            "try again",
            "accounting/qos policy",
            "associationjoblimit",
            "job violates accounting",
        )
    ):
        return "capacity"
    if any(
        x in t
        for x in (
            "invalid account",
            "invalid qos",
            "invalid partition",
            "requested node configuration",
            "time limit",
            "partition configuration",
            "not available",
            "memory specification",
            "permission denied",
            "not permitted",
            "invalid generic resource",
        )
    ):
        return "ineligible"
    return "error"


def put(ledger):
    save(RUN / "ledger.json", ledger)


def dispatch(key, item, p, parts, q, ledger, tests, *, job_args=None, checkpoint=None):
    choices = options(key, item, p, parts, q)
    if not choices:
        if not options(key, item, p, parts, []):
            item.update(
                state="BLOCKED",
                reason=f"No allowed node/limits for {shape(key, item, p)} (cpus,GiB,h). Inspect policy.json and gkx.sh limits.",
            )
        return False
    token = (
        "gx" + hashlib.sha256(str(RUN).encode()).hexdigest()[:5] + uuid.uuid4().hex[:12]
    )
    explanations = []
    temporary = False
    for _, name, c, m, minutes in choices:
        opts = (job_args or submit_args)(p, name, c, m, minutes, token, key)
        label = (p["account"], name, c, m, minutes)
        if label not in tests or tests[label][0] < time.time() - 1800:
            t = invoke("sbatch", "--test-only", *opts)
            message = (t.stderr + " " + t.stdout).strip()
            result = "ok" if t.returncode == 0 else classify(message)
            if result != "unknown":
                tests[label] = (
                    time.time() if result not in ("capacity",) else time.time() - 1700,
                    result,
                    message[-400:],
                )
            else:
                raise RuntimeError(
                    "Slurm test-only temporarily unavailable: " + message[-400:]
                )
        _, result, msg = tests[label]
        if result != "ok":
            explanations.append(name + " " + msg)
            temporary |= result == "capacity"
            continue
        attempt = {
            "token": token,
            "job": None,
            "partition": name,
            "cpus": c,
            "GiB": m,
            "minutes": minutes,
            "submitted": time.time(),
            "progress": (checkpoint or progress)(key),
        }
        item["state"] = "INTENT"
        item["attempts"].append(attempt)
        put(ledger)
        res = invoke("sbatch", "--parsable", *opts)
        output = res.stdout + "\n" + res.stderr
        matches = re.findall(
            r"(?m)^\s*(?:Submitted batch job )?(\d+)(?:;[\w.-]+)?\s*$", output
        )
        if matches and res.returncode == 0:
            attempt["job"] = matches[-1]
            item["state"] = "SUBMITTED"
            item.pop("reason", None)
            put(ledger)
            q.append(
                [matches[-1], token, "PENDING", name, p["account"], str(c), "submitted"]
            )
            events(f"{key} -> {matches[-1]} {name} {c} CPU {m} GiB {minutes} min")
            return True
        kind = classify(output)
        if res.returncode == 0 or kind == "unknown":
            item["reason"] = "Submit acknowledgement uncertain"
            put(ledger)
            return True
        item["attempts"].pop()
        item["state"] = "WAIT"
        put(ledger)
        explanations.append(name + " " + output.strip()[-400:])
        temporary |= kind == "capacity"
        tests.pop(label, None)
    item["reason"] = " | ".join(explanations)[-850:]
    if not temporary and len(choices) == len(options(key, item, p, parts, [])):
        item["state"] = "BLOCKED"
    return False


def tick(ledger, tests, parts_cache):
    p = policy()
    q = queue()
    tasks = ledger["tasks"]
    tasks.setdefault("prepare", entry())
    reconcile(ledger, q, p)
    if marker("prepare"):
        tasks["prepare"]["state"] = "DONE"
    if tasks["prepare"]["state"] == "DONE":
        info = read(RUN / "ready.json")
        # Interleave early publications and expensive late samples.
        years = collections.deque(range(info["first_year"], info["last_year"] + 1))
        order = []
        while years:
            order.append(years.popleft())
            if years:
                order.append(years.pop())
        for y in order:
            for n in MODELS_ORDER:
                key = f"{y}/{n}"
                if key not in tasks:
                    tasks[key] = entry()
                    if marker(key):
                        tasks[key]["state"] = "DONE"
        if all(v["state"] == "DONE" for k, v in tasks.items() if "/" in k):
            tasks.setdefault("report", entry())
            if marker("report"):
                tasks["report"]["state"] = "DONE"
    if tasks.get("report", {}).get("state") == "DONE":
        ledger.update(
            status="DONE",
            updated=time.time(),
            counts=dict(collections.Counter(v["state"] for v in tasks.values())),
        )
        put(ledger)
        return "DONE"
    if not parts_cache or time.time() - parts_cache["stamp"] > 300:
        parts_cache.update(stamp=time.time(), data=resources(p))
    part = parts_cache["data"]
    submitted = 0
    active_items = sum(
        v["state"] in ("SUBMITTED", "INTENT", "UNKNOWN") for v in tasks.values()
    )
    wait_items = [(k, v) for k, v in tasks.items() if v["state"] == "WAIT"]
    for k, v in wait_items:
        if (
            submitted >= p["submit_per_poll"]
            or p["inflight"]
            and active_items >= p["inflight"]
        ):
            break
        if dispatch(k, v, p, part, q, ledger, tests):
            submitted += 1
            active_items += 1
    counts = collections.Counter(v["state"] for v in tasks.values())
    ledger.update(
        status="ACTIVE"
        if counts["WAIT"] + counts["SUBMITTED"] + counts["INTENT"]
        else "BLOCKED",
        updated=time.time(),
        counts=dict(counts),
    )
    put(ledger)
    return ledger["status"]


def reset(key):
    # A second process cannot edit the ledger while the live controller owns the lock.
    with FileLock(str(RUN / "controller.lock"), timeout=0):
        ledger = read(RUN / "ledger.json")
        tasks = ledger["tasks"]
        selected = [
            (k, v)
            for k, v in tasks.items()
            if v["state"] in ("BLOCKED", "UNKNOWN") and key in (k, "all")
        ]
        if not selected:
            raise ValueError("No matching blocked job")
        q = queue()
        reconcile(ledger, q, policy())
        for k, v in selected:
            if v["state"] == "UNKNOWN":
                a = v["attempts"][-1]
                if a.get("job"):
                    raise ValueError(
                        f"{k}: known ID {a['job']} still lacks a terminal Slurm record. Wait for sacct or ask RCC."
                    )
                if key == "all":
                    continue
                # Explicit reset of a single ambiguous token after squeue and sacct both return empty.
            elif v["state"] != "BLOCKED":
                continue
            v.update(state="WAIT", reason="manual retry", stalls=0)
        ledger["status"] = "READY"
        put(ledger)


def log_path(key):
    """Resolve the latest submission to the same %x-%j filename used by sbatch."""
    ledger = RUN / "ledger.json"
    if not ledger.is_file():
        raise ValueError("No task ledger yet. Check logs/controller.log or run status.")
    task = read(ledger)["tasks"].get(key)
    if task is None:
        raise ValueError(
            f"No task {key} in this run yet. Use status to see scheduled work."
        )
    attempts = task["attempts"]
    if not attempts or not attempts[-1].get("job"):
        raise ValueError(
            f"{key} ({task['state']}) has no assigned Slurm ID. Check status."
        )
    attempt = attempts[-1]
    return RUN / "logs" / f"{attempt['token']}-{attempt['job']}.log"


def status():
    if (RUN / "coverage.json").exists():
        x = read(RUN / "coverage.json")
        print(
            f"As of {x['asof']} | train through {x['train_end']} | exhibits through {x['report_end']}"
        )
    if (RUN / "owner.json").exists():
        print("Controller host:", read(RUN / "owner.json")["host"])
    if (RUN / "stage-error.json").is_file():
        print("Last interruption:", read(RUN / "stage-error.json"))
    if not (RUN / "ledger.json").exists():
        received = sum(
            1
            for f in (RUN / "_data/transfers").glob("*.json")
            if f.name not in {"public.json", "inventory.json"}
        )
        print(
            f"Stage: acquisition or not started | {received} completed WRDS transfers | logs/controller.log"
        )
        return
    ledger = read(RUN / "ledger.json")
    tasks = ledger["tasks"]
    print(
        "State:",
        ledger["status"],
        "|",
        dict(collections.Counter(v["state"] for v in tasks.values())),
    )
    if ledger.get("updated"):
        print(
            "Last poll:",
            dt.datetime.fromtimestamp(ledger["updated"])
            .astimezone()
            .isoformat(timespec="seconds"),
        )
    for y in sorted({k.split("/")[0] for k in tasks if "/" in k}):
        done = [n for n in NAMES if tasks[f"{y}/{n}"]["state"] == "DONE"]
        print(f"  {y}: {len(done):2}/{len(NAMES)}  " + ", ".join(done))
    for k, v in tasks.items():
        if v["state"] in ("BLOCKED", "UNKNOWN") or (
            v["state"] == "WAIT" and v.get("reason")
        ):
            print(k, v["state"], v.get("reason", ""))
        if v["state"] in ("INTENT", "SUBMITTED"):
            a = v["attempts"][-1]
            print(
                k,
                a.get("job"),
                a["partition"],
                a.get("observed", "submitted"),
                a.get("reason", ""),
            )
    if (RUN / "finished.json").exists():
        print(read(RUN / "finished.json"))


def loop():
    from sources import download

    with FileLock(str(RUN / "controller.lock"), timeout=0):
        save(
            RUN / "owner.json",
            {"host": socket.getfqdn(), "pid": os.getpid(), "time": time.time()},
        )
        policy()
        if not (RUN / "_data/transfers/inventory.json").is_file():
            events("Acquiring data; completed COPY partitions resume on restart")
            try:
                download()
            except Exception as exc:
                save(
                    RUN / "stage-error.json",
                    {
                        "stage": "fetch",
                        "type": type(exc).__name__,
                        "action": "Check logs/controller.log; resume and authenticate if requested.",
                    },
                )
                raise
        (RUN / "stage-error.json").unlink(missing_ok=True)
        # Batch nodes require only offline inputs.
        for k in ("PGPASSWORD", "PGPASSFILE"):
            os.environ.pop(k, None)
        ledger = (
            read(RUN / "ledger.json") if (RUN / "ledger.json").exists() else initial()
        )
        for key, item in ledger["tasks"].items():
            if item["state"] == "DONE" and not marker(key):
                item.update(
                    state="WAIT",
                    reason="Revalidating missing or invalid published files",
                )
        put(ledger)
        tests = {}
        resources_cache = {}
        last = None
        while True:
            try:
                state = tick(ledger, tests, resources_cache)
                if (state, ledger.get("counts")) != last:
                    events(f"{state} {ledger.get('counts', {})}")
                    last = (state, ledger.get("counts"))
                if state in ("DONE", "BLOCKED"):
                    return 0 if state == "DONE" else 3
            except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
                # A submission may have reached slurmctld. Its durable intent is reconciled next poll.
                if (RUN / "ledger.json").exists():
                    ledger = read(RUN / "ledger.json")
                events("Scheduler/filesystem query interrupted: " + str(exc))
            time.sleep(policy()["poll_seconds"])


if __name__ == "__main__":
    try:
        action = sys.argv[1]
        if action == "loop":
            sys.exit(loop())
        elif action == "status":
            status()
        elif action == "log-path":
            print(log_path(sys.argv[2]))
        elif action == "retry":
            reset(sys.argv[2])
        elif action == "limits":
            import pprint

            pprint.pp(resources(policy()))
            if shutil.which("sacctmgr"):
                print(
                    invoke(
                        "sacctmgr",
                        "-nP",
                        "show",
                        "assoc",
                        "where",
                        "user=" + USER,
                        "account=" + policy()["account"],
                        "format=Cluster,Account,Partition,MaxJobs,MaxSubmit,GrpTRES",
                    ).stdout
                )
        else:
            raise ValueError("Unknown command")
    except Timeout:
        sys.exit("A controller already holds the run lock. Use status or attach.")
    except ValueError as exc:
        sys.exit(str(exc))
