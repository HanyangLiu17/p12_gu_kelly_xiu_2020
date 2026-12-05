"""Download original sources in yearly batches, without calculating characteristics.

Run network staging on an Internet-connected Midway node. Run subsequent data
construction and training as Slurm jobs, never on the login node.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.raw_extract import extract_partition
from gkx.wrds_access import connect, inspect_source
from gkx.wrds_sources import SOURCES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=sorted(SOURCES), default=list(SOURCES))
    parser.add_argument("--start-year", type=int, default=1950)
    parser.add_argument("--end-year", type=int, default=2016)
    parser.add_argument("--fetch-size", type=int, default=20_000)
    parser.add_argument("--full-accounting-history", action="store_true",
                        help="Start annual statements at their first source year for age/orgcap initialization.")
    parser.add_argument("--output", type=Path, default=ROOT / "_data/wrds_raw")
    args = parser.parse_args()
    if not 1900 <= args.start_year <= args.end_year <= 2100:
        parser.error("Require 1900 <= start-year <= end-year <= 2100.")
    connection = connect()
    try:
        # Validate ALL selected sources before starting bulk transfer.
        inventory = {name: inspect_source(connection, SOURCES[name]) for name in args.sources}
        failed = {name: value for name, value in inventory.items() if not value["ok"]}
        if failed:
            raise RuntimeError(f"Source checks failed: {failed}")
        for name in args.sources:
            source = SOURCES[name]
            latest = inventory[name].get("latest_date")
            # Reject accidentally requesting an updated sample beyond SIZ coverage.
            if source.date_column and (not latest or latest[:7] < f"{args.end_year}-12"):
                raise ValueError(f"{name} ends at {latest}; cannot cover requested December {args.end_year}.")
        for name in dict.fromkeys(args.sources):
            source = SOURCES[name]
            first_year = args.start_year
            if name == "annual" and args.full_accounting_history:
                earliest = inventory[name].get("earliest_date")
                if not earliest:
                    raise ValueError("Annual source start date must be known for full history extraction.")
                first_year = min(first_year, int(earliest[:4]))
            years = range(first_year, args.end_year + 1) if source.date_column else [None]
            for year in years:
                started = time.monotonic()
                label = f"year={year}" if year is not None else "snapshot"
                result = extract_partition(connection, source, args.output / name / label,
                                           year, args.fetch_size, inventory[name])
                print(json.dumps({"source": name, "partition": label, "rows": result["rows"],
                                  "bytes": result["file_bytes"], "resumed": result["resumed"],
                                  "seconds": round(time.monotonic() - started, 2)}), flush=True)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
