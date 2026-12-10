"""Display progress for an active two-author run without reading the stock panel."""

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

from filelock import FileLock, Timeout


def read(path):
    return json.loads(path.read_bytes())


def status(output):
    plan = read(Path(read(output / "active_plan.json")["plan"]))
    root = Path(plan["run"])
    total = (
        int(plan["meta"]["committed_end_return"][:4]) - plan["meta"]["first_test"] + 1
    ) * 13
    print(datetime.now().astimezone().isoformat(timespec="seconds"), flush=True)
    for author in ("jerry", "ivonne"):
        base = root / author
        times, details = [], []
        counts = Counter()
        for file in base.glob("*/*/receipt.json"):
            receipt = read(file)
            counts["produced"] += 1
            if "fit_seconds" in receipt:
                times.append(receipt["fit_seconds"])
        counts["errors"] = sum(1 for _ in base.glob("*/*.error.json"))
        for file in sorted(base.glob("*/*.running.json")):
            model = file.name.removesuffix(".running.json")
            try:
                with FileLock(str(file.parent / model) + ".lock", timeout=0):
                    counts["interrupted"] += 1
            except Timeout:
                try:
                    elapsed = (time.time() - read(file)["started_utc"]) / 60
                except FileNotFoundError:
                    continue
                details.append(f"{file.parent.name}/{model} {elapsed:.1f} min")
        timing = f", median finished {median(times):.1f}s" if times else ""
        print(
            f"{author}: {counts['produced']}/{total} produced, {len(details)} active, "
            f"{counts['errors']} errors, {counts['interrupted']} interrupted{timing}",
            flush=True,
        )
        if details:
            print("  " + ", ".join(details), flush=True)
    current = output / "latest_attempt.json"
    if current.is_file():
        print("Last publication attempt:", read(current), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--watch", type=int, default=0, metavar="SECONDS")
    args = parser.parse_args()
    if args.watch < 0:
        parser.error("watch must be nonnegative")
    while True:
        status(args.output)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
