"""Print a compact aggregate summary from an already completed accounting job."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args()
    matches = []
    for path in (ROOT / "_data/accounting_prepared").glob("*/complete.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        if str(report.get("slurm_job_id")) == args.job_id and report.get("normalization_complete"):
            matches.append((path, report))
    if len(matches) != 1:
        raise ValueError(f"Expected one completed report for job {args.job_id}; found {len(matches)}.")
    path, report = matches[0]
    sic = report["effective_universe"]["sic2_stock_month_counts"]
    summary = {"report": str(path), "normalization_complete": report["normalization_complete"],
               "annual": report["annual"], "quarterly": report["quarterly"],
               "effective_us_currency_coverage": report["effective_universe"]["totals"],
               "actual_sic2_summary": {label: {"categories": len(counts), "stock_months": sum(counts.values()),
                    "codes": ",".join(sorted(counts, key=lambda value: int(value) if value != "MISSING" else -1))}
                    for label, counts in sic.items()}}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
