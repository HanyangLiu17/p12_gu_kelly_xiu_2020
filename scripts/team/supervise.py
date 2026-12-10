"""Watch the old campaign, submit eligible repairs, and render when all forecasts pass."""

import argparse
import os
import subprocess
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

from campaign import atomic, catalog, read, tail, write_csv
from filelock import FileLock
from slurm_budget import JOB_ID, allow_request, su_denied

HERE = Path(__file__).resolve().parent
PILOT_YEARS = {"ENet": 1995, "GLM": 2025}


def filters(rows, cpp_trees):
    groups = {}
    for row in rows:
        if row["decision"] == "refit":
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


def finish(run, repair):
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
        str(repair / "final"),
    ]
    if not allow_request(repair, account, partition, args):
        return False
    if prior:
        atomic(repair / "report-attempts" / (prior["name"] + ".json"), prior)
    record = {
        "name": name,
        "run": str(run),
        "output": str(repair / "final"),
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
            if counts["accept"] == len(rows) and rows:
                with FileLock(str(repair / "submit.lock"), timeout=10):
                    if finish(run, repair) or a.once:
                        return
                time.sleep(a.interval)
                continue
            for flags in filters(rows, a.cpp_trees):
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
