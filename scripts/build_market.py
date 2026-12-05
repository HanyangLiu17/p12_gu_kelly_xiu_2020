"""Offline yearly CRSP feature build; does not choose currencies or train models."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.market_stage import build_market
from gkx.raw_store import RawStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-year", type=int, default=1957)
    parser.add_argument("--last-year", type=int, default=2024)
    args = parser.parse_args()
    cache = build_market(RawStore(ROOT / "_data/wrds_raw"), ROOT / "_data/market_prepared",
                         args.first_year, args.last_year, lambda message: print(message, flush=True))
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "stage": "market_only",
              "market_complete": True, "characteristic_panel_complete": False,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "identity": cache.identity,
              "identity_sha256": cache.key, "directory": str(cache.directory),
              "yearly": [{"year": year, **cache.completed(f"characteristics/{year}")}
                         for year in range(args.first_year, args.last_year+1)]}
    path = cache.directory / f"market_complete_{uuid.uuid4().hex}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"MARKET_COMPLETED: {path}", flush=True)


if __name__ == "__main__":
    main()
