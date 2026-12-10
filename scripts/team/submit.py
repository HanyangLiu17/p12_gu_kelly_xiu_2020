"""Plan or submit Slurm arrays only for model-years with outstanding quality failures."""

import argparse
import re
import subprocess
import time
import uuid
from collections import defaultdict
from pathlib import Path

from campaign import atomic, catalog, read
from filelock import FileLock, Timeout
from slurm_budget import JOB_ID, allow_request, su_denied

ROOT = Path(__file__).resolve().parents[2]
RETRYABLE = {"TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"}


def pending_receipts(output):
    held = set()
    no_progress = defaultdict(int)
    for receipt in sorted((output / "submissions").glob("*.json")):
        rec = read(receipt)
        if su_denied(rec):
            continue
        indices = set(range(len(rec["pairs"])))
        if rec.get("job"):
            args = [
                "sacct",
                "-X",
                "-nP",
                "-j",
                rec["job"],
                "-o",
                "JobIDRaw,JobID%60,State",
            ]
            result = subprocess.run(args, text=True, capture_output=True, check=True)
            for line in result.stdout.splitlines():
                fields = line.split("|")
                if len(fields) < 3:
                    continue
                m = re.fullmatch(re.escape(rec["job"]) + r"_(\d+)", fields[1])
                if m and fields[2].split()[0].rstrip("+") in RETRYABLE:
                    i = int(m.group(1))
                    indices.discard(i)
                    y, model = rec["pairs"][i]
                    progress = output / "work" / f"{y}-{model}"
                    saved = any(
                        p.stat().st_mtime > rec["created"]
                        for pattern in ("*.state", "*.pkl")
                        for p in progress.rglob(pattern)
                    )
                    if not saved:
                        no_progress[(y, model)] += 1
        # A successful, failed or uncertain previous submission requires inspection.
        # Timeout/OOM/eviction may resume from its persisted candidate/solver state.
        held.update(tuple(rec["pairs"][i]) for i in indices)
    return held | {pair for pair, attempts in no_progress.items() if attempts >= 3}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models", nargs="+")
    p.add_argument("--years", type=int, nargs="+")
    p.add_argument("--submit", action="store_true")
    p.add_argument(
        "--check-allocation-now",
        action="store_true",
        help="Run the allocation preflight now after an explicit quota rejection",
    )
    p.add_argument("--include-waiting", action="store_true")
    p.add_argument("--cpp-trees", action="store_true")
    p.add_argument(
        "--gpu-enet",
        action="store_true",
        help="Request one GPU for ENet and benchmark FP64 against CPU on the training fold",
    )
    p.add_argument("--parallel", type=int, default=3)
    p.add_argument("--max-iter", type=int, default=6000)
    p.add_argument("--cache-mib", type=int, default=2048)
    p.add_argument("--presort-gib", type=int, default=24)
    p.add_argument("--partition", default="caslake")
    p.add_argument("--hours", type=int)
    p.add_argument("--memory-gib", type=int)
    p.add_argument("--cpus", type=int)
    a = p.parse_args()
    run = a.run.resolve()
    output = a.output.resolve()
    if (
        min(a.parallel, a.max_iter) < 1
        or min(a.cache_mib, a.presort_gib) < 0
        or any(x is not None and x < 1 for x in [a.cpus, a.memory_gib, a.hours])
    ):
        p.error("Invalid resource or iteration limit")
    if output == run or output.is_relative_to(run):
        p.error("Use a repair destination outside the frozen campaign")
    info = read(run / "ready.json")
    known = set(info["models"])
    if a.models and set(a.models) - known:
        p.error("Unknown model in filter")
    if a.gpu_enet and (a.models != ["ENet"] or a.partition == "caslake"):
        p.error("--gpu-enet requires --models ENet and a GPU-capable --partition")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "submit.lock"), timeout=10):
        if a.include_waiting:
            try:
                with FileLock(str(run / "controller.lock"), timeout=0):
                    pass
            except Timeout:
                p.error(
                    "Waiting jobs are managed by the active controller; omit --include-waiting"
                )
        rows = catalog(run, output)
        groups = defaultdict(list)
        held = pending_receipts(output) if (output / "submissions").is_dir() else set()
        for row in rows:
            y, m = row["year"], row["model"]
            if (
                (a.models and m not in a.models)
                or (a.years and y not in a.years)
                or (y, m) in held
            ):
                continue
            if row["decision"] == "refit" or (
                a.include_waiting
                and row["decision"] == "controller"
                and row["state"] == "WAIT"
            ):
                groups[m].append((y, m))
        settings = dict(
            max_iter=a.max_iter,
            tolerance=1e-7,
            cache_bytes=a.cache_mib * 2**20,
            presort_bytes=a.presort_gib * 2**30,
            cpp_trees=a.cpp_trees,
        )
        if a.gpu_enet:
            settings["try_gpu_enet"] = True
        for m, pairs in groups.items():
            print(m, len(pairs), ",".join(str(y) for y, _ in pairs), flush=True)
            if not a.submit:
                continue
            logdir = output / "logs"
            logdir.mkdir(exist_ok=True)
            tag = "gkr" + uuid.uuid4().hex[:12]
            rec = dict(
                signature=info["signature"],
                pairs=pairs,
                settings=settings,
                token=tag,
                include_waiting=a.include_waiting,
                created=time.time(),
            )
            receipt = output / "submissions" / f"{tag}.json"
            policy = (
                read(run / "policy.json") if (run / "policy.json").is_file() else {}
            )
            account = policy.get("account", "finm32800")
            classes = policy.get("classes", {})
            default = {
                "ENet": [6, 80, 24],
                "GLM": [8, 120, 36],
                "GBRT": [2, 112, 48],
                "NN": [8, 96, 24],
            }
            category = "NN" if m.startswith("NN") else m
            resources = classes.get(
                category, default.get(category, classes.get("light", [8, 120, 24]))
            )
            ceiling = (
                policy.get("partitions", {})
                .get(a.partition, {})
                .get("ceiling_hours", 48)
            )
            hours = a.hours or min(resources[2], ceiling)
            args = [
                "sbatch",
                "--parsable",
                *(["--gpus=1"] if a.gpu_enet else []),
                "--account",
                account,
                "--partition",
                a.partition,
                "--job-name",
                tag,
                "--array",
                f"0-{len(pairs) - 1}%{a.parallel}",
                "--cpus-per-task",
                str(a.cpus or resources[0]),
                "--mem",
                f"{a.memory_gib or resources[1]}G",
                "--time",
                f"{int(hours)}:00:00",
                "--output",
                str(logdir / (tag + "-%A_%a.log")),
                "--chdir",
                str(ROOT),
                str(ROOT / "scripts/team/worker.sh"),
                str(run),
                str(output),
                str(receipt),
                str(ROOT),
            ]
            if not allow_request(
                output, account, a.partition, args, check_now=a.check_allocation_now
            ):
                continue
            rec.update(account=account, partition=a.partition)
            atomic(receipt, rec)
            result = subprocess.run(args, capture_output=True, text=True)
            ids = JOB_ID.findall(result.stdout)
            if result.returncode or len(ids) != 1:
                rec.update(
                    response=(result.stdout + result.stderr)[-2000:],
                    returncode=result.returncode,
                )
                if not ids and su_denied(rec):
                    rec["status"] = "allocation_rejected"
                    atomic(receipt, rec)
                    print(
                        f"RCC declined {m} on {account}/{a.partition} for insufficient SUs; no job ID issued.",
                        flush=True,
                    )
                    continue
                rec["status"] = "unconfirmed"
                atomic(receipt, rec)
                raise RuntimeError(
                    f"Submission acknowledgement requires inspection. Check squeue -n {tag} and {receipt}: {rec['response']}"
                )
            rec["job"] = ids[0]
            atomic(receipt, rec)
            print("Submitted", ids[0], m, flush=True)
        if not groups:
            print("No additional eligible pairs for these filters.")


if __name__ == "__main__":
    main()
