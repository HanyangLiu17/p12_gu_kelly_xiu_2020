"""Watch the old campaign, submit eligible repairs, and render when all forecasts pass."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

from campaign import atomic, catalog, read, size_time, tail, write_csv
from filelock import FileLock
from slurm_budget import JOB_ID, allow_request, su_denied
from submit import RETRYABLE

HERE = Path(__file__).resolve().parent
PILOT_YEARS = {"ENet": 1995, "GLM": 2025}


def filters(rows, cpp_trees, external=()):
    groups = {}
    for row in rows:
        if row["decision"] == "refit" and (row["year"], row["model"]) not in external:
            groups.setdefault(row["model"], []).append(row["year"])
    for model, years in groups.items():
        pilot = PILOT_YEARS.get(model)
        if pilot and not any(
            r["model"] == model
            and r["source"] == "repair"
            and r["decision"] == "accept"
            for r in rows
        ):
            years = [pilot if pilot in years else min(years)]
        # Each operator may leave other original arrays running; eligibility is checked again at submission.
        flags = ["--models", model, "--years", *map(str, years)]
        yield flags + (["--cpp-trees"] if cpp_trees and model == "GBRT" else [])


def finish(run, repair, generation=None):
    receipt = repair / "report-submission.json"
    prior = read(receipt) if receipt.is_file() else None
    if prior and not su_denied(prior):
        print(
            "Report request",
            prior.get("job", f"unconfirmed {prior['name']}"),
            flush=True,
        )
        return bool(prior.get("job"))
    policy = read(run / "policy.json") if (run / "policy.json").is_file() else {}
    account, partition = policy.get("account", "finm32800"), "caslake"
    name = "gkr-report-" + uuid.uuid4().hex[:8]
    destination = repair / "reports" / name
    args = [
        "sbatch",
        "--parsable",
        "--account",
        account,
        "--partition",
        partition,
        "--job-name",
        name,
        "--output",
        str(repair / "report-%j.log"),
        str(HERE / "study.sbatch"),
        str(run),
        str(repair),
        str(destination / "final"),
        str(destination / "team-final"),
    ]
    if not allow_request(repair, account, partition, args):
        return False
    if prior:
        atomic(repair / "report-attempts" / (prior["name"] + ".json"), prior)
    record = {
        "name": name,
        "run": str(run),
        "output": str(destination / "final"),
        "team_output": str(destination / "team-final"),
        "generation": generation,
        "account": account,
        "partition": partition,
        "created": time.time(),
    }
    atomic(receipt, record)
    result = subprocess.run(args, cwd=HERE.parents[1], text=True, capture_output=True)
    ids = JOB_ID.findall(result.stdout)
    if result.returncode or len(ids) != 1:
        record.update(
            response=(result.stdout + result.stderr)[-2000:],
            returncode=result.returncode,
        )
        if not ids and su_denied(record):
            record["status"] = "allocation_rejected"
            atomic(receipt, record)
            print(
                "RCC declined the final report for insufficient SUs; waiting for allocation",
                flush=True,
            )
            return False
        record["status"] = "unconfirmed"
        atomic(receipt, record)
        print(f"Reconcile report token {name} in Slurm and {receipt}", flush=True)
        return False
    atomic(receipt, {**record, "job": ids[0]})
    print(
        "Submitted final checkpoint replay and both Jerry reports", ids[0], flush=True
    )
    return True


def verify_reports(run, repair, record, generation, count):
    final = Path(record["output"])
    team = Path(record.get("team_output", repair / "team-final"))
    if not all((p / "manifest.json").is_file() for p in (final, team)):
        return False
    result, collection = (read(p / "manifest.json") for p in (final, team))
    ready = read(run / "ready.json")
    if (
        result.get("signature") != generation
        or result.get("source_signature") != ready["signature"]
        or result.get("model_years") != count
        or result.get("report_end") != ready["report_end"]
        or collection.get("jerry", {}).get("signature") != generation
        or collection.get("ivonne", {}).get("sample") != "Historical sample"
    ):
        return False
    for owner in (final, team / "jerry", team / "ivonne"):
        for period in ("original", "update"):
            for num in (1, 3, 4, 5, 7, 8):
                table = owner / period / f"table_{num:02}.csv"
                if not table.is_file() or not table.stat().st_size:
                    return False
            media = [(f"figure_{n:02}.png", b"\x89PNG\r\n\x1a\n") for n in (4, 5, 9)]
            if owner != team / "ivonne":
                media.append(("report.pdf", b"%PDF-"))
            for name, header in media:
                path = owner / period / name
                if not path.is_file():
                    return False
                with path.open("rb") as stream:
                    if stream.read(len(header)) != header:
                        return False
    if not all(
        (team / p).is_file()
        for p in ("index.html", "chartbook.toml", "comparison/table_01_comparison.csv")
    ):
        return False
    atomic(
        repair / "report-verified.json",
        {
            **record,
            "signature": generation,
            "model_years": count,
            "verified_utc": datetime.now().astimezone().isoformat(),
        },
    )
    for alias, path in ((repair / "final", final), (repair / "team-final", team)):
        if alias == path or (alias.exists() and not alias.is_symlink()):
            continue
        tmp = alias.with_name(f".{alias.name}-{uuid.uuid4().hex}")
        tmp.symlink_to(path, target_is_directory=True)
        os.replace(tmp, alias)
    return True


def report_phase(run, repair, rows):
    """Keep watching through the Slurm job, forecast replay and publication."""
    grid = [
        [r["year"], r["model"], r["source"], size_time(Path(r["path"]))] for r in rows
    ]
    generation = hashlib.sha256(json.dumps(grid, sort_keys=True).encode()).hexdigest()
    receipt = repair / "report-submission.json"
    record = read(receipt) if receipt.is_file() else {}
    if not record.get("job"):
        finish(run, repair, generation)
        return False
    if verify_reports(run, repair, record, generation, len(grid)):
        print(
            f"Verified {len(grid)} model-years and collected reports in {record['output']}",
            flush=True,
        )
        return True
    job = record["job"]
    result = subprocess.run(
        ["sacct", "-X", "-nP", "-j", job, "-o", "JobID,State"],
        text=True,
        capture_output=True,
        timeout=30,
    )
    state = ""
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) >= 2 and fields[0].strip() == job and fields[1].strip():
            state = fields[1].split()[0].rstrip("+")
    print(
        f"Final report job={job} state={state or 'awaiting accounting'}; checking exhibits",
        flush=True,
    )
    terminal = RETRYABLE | {"FAILED", "CANCELLED", "COMPLETED", "DEADLINE"}
    if result.returncode or state not in terminal:
        return False
    attempts = [read(p) for p in (repair / "report-attempts").glob("*.json")]
    retries = sum(
        r.get("terminal") in RETRYABLE and r.get("generation") == generation
        for r in attempts
    )
    changed = (
        record.get("generation") is not None and record["generation"] != generation
    )
    if not (changed or state in RETRYABLE and retries < 2):
        print(
            f"Inspect {repair / ('report-' + job + '.log')}; verified reports are still missing",
            flush=True,
        )
        return False
    atomic(
        repair / "report-attempts" / (record["name"] + ".json"),
        {**record, "terminal": state},
    )
    receipt.unlink()
    finish(run, repair, generation)
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("repair", type=Path)
    p.add_argument("--interval", type=int, default=180)
    p.add_argument("--parallel", type=int, default=3)
    p.add_argument("--cpp-trees", action="store_true")
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    run, repair = a.run.resolve(), a.repair.resolve()
    if repair == run or repair.is_relative_to(run) or a.interval < 30 or a.parallel < 1:
        p.error(
            "Choose a separate repair directory, a positive array limit and an interval of at least 30 seconds"
        )
    repair.mkdir(parents=True, exist_ok=True)
    with FileLock(str(repair / "supervisor.lock"), timeout=1):
        while True:
            rows = catalog(run, repair)
            counts = Counter(r["decision"] for r in rows)
            print(
                datetime.now().astimezone().isoformat(timespec="seconds"),
                dict(counts),
                flush=True,
            )
            write_csv(repair / "status.csv", rows)
            end_year = int(read(run / "ready.json")["report_end"][:4])
            required = [r for r in rows if r["year"] <= end_year]
            if required and all(r["decision"] == "accept" for r in required):
                with FileLock(str(repair / "submit.lock"), timeout=10):
                    try:
                        complete = report_phase(run, repair, required)
                    except (
                        OSError,
                        ValueError,
                        KeyError,
                        subprocess.TimeoutExpired,
                    ) as exc:
                        print(f"Final report check: {exc}", flush=True)
                        complete = False
                    if complete or a.once:
                        return
                time.sleep(a.interval)
                continue
            external = {
                tuple(pair)
                for p in (repair / "submissions").glob("external-*.json")
                for pair in read(p)["pairs"]
            }
            for flags in filters(rows, a.cpp_trees, external):
                try:
                    subprocess.run(
                        [
                            sys.executable,
                            str(HERE / "submit.py"),
                            str(run),
                            str(repair),
                            "--parallel",
                            str(a.parallel),
                            "--submit",
                            *flags,
                        ],
                        check=True,
                    )
                except subprocess.CalledProcessError as e:
                    print(
                        f"Submit status {e.returncode} for {flags[1]}; see acknowledgement and receipt",
                        flush=True,
                    )
            logs = (repair / "logs").glob("*.log")
            for log in sorted(logs, key=os.path.getmtime, reverse=True)[:8]:
                print(log.name, tail(log), flush=True)
            if a.once:
                return
            time.sleep(a.interval)


if __name__ == "__main__":
    main()
