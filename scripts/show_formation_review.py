"""Print aggregate diagnostics for an existing failed formation audit; never fit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.formation_review import date_and_name_context
from gkx.raw_store import RawStore
from gkx.training_inputs import PanelSnapshot


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-job", required=True)
    args = parser.parse_args()
    if not args.inputs_job.isdigit():
        parser.error("Pass the numeric failed shared-input job ID.")
    directories = [path.parent for path in (ROOT/"_output/model_scheduling").glob("*/inputs_submitted.json")
                   if str(read_json(path).get("job_id")) == args.inputs_job]
    if len(directories) != 1:
        raise ValueError("Require one exact run-set for the specified shared-input job.")
    directory = directories[0]
    submission = read_json(directory/"submitted.json")
    spec = read_json(submission["run_sets"]["cpu"])
    panel = PanelSnapshot(spec["panel_report"])
    log = (directory/f"inputs-{args.inputs_job}.log").read_text(encoding="utf-8", errors="replace")
    paths = re.findall(r"FORMATION_AUDIT: passed=\w+; needs_review=\d+; report=(.+)", log)
    if len(paths) != 1:
        raise ValueError("Require one saved formation audit identified by this job's log.")
    audit_path = Path(paths[0].strip())
    if audit_path.parent.resolve() != (ROOT/"_output/data_audit").resolve():
        raise ValueError("Formation audit path is outside the recorded audit directory.")
    audit = read_json(audit_path)
    if audit["panel_identity"] != panel.cache.key:
        raise ValueError("Formation audit and run-set identify different panels.")
    if audit.get("passed") or not audit["needs_review_stock_months"]:
        print("This saved formation audit has no flagged records to review.")
        return
    token = audit_path.stem.removeprefix("formation_audit_")
    cases = pd.read_parquet(audit_path.with_name(f"formation_cases_{token}.parquet"))
    if len(cases) != audit["needs_review_stock_months"]:
        raise ValueError("Saved case excerpts are incomplete; do not use them to choose a sample policy.")
    store = RawStore(ROOT/"_data/wrds_raw")
    calendar = store.read("market_daily", 1957, int(panel.report["last_target_month"][:4]), columns=["date"])
    calendar["date"] = pd.to_datetime(calendar.date)
    dates = calendar.groupby(calendar.date.dt.to_period("M").astype(str)).date.max()
    summary = date_and_name_context(cases, dates, store.read("names"))
    case_keys = pd.MultiIndex.from_arrays([cases.permno, pd.PeriodIndex(cases.asof_month, freq="M").astype(str)])
    matched, labels = 0, 0
    before, after = set(), set()
    for frame in panel.shards(columns=["permno", "asof_month", "target_month", "sic2", "y_true"]):
        keys = pd.MultiIndex.from_arrays([frame.permno, pd.PeriodIndex(frame.asof_month, freq="M").astype(str)])
        flagged = keys.isin(case_keys)
        matched += int(flagged.sum())
        labels += int(frame.loc[flagged, "y_true"].notna().sum())
        train = frame.target_month.between("1957-03", "1974-12")
        sic = pd.to_numeric(frame.sic2, errors="raise")
        valid = sic.notna() & sic.between(1, 99) & sic.mod(1).eq(0)
        before.update(int(value) for value in sic.loc[train & valid].unique())
        after.update(int(value) for value in sic.loc[train & valid & ~flagged].unique())
    if matched != len(cases):
        raise ValueError("Saved flagged cases do not map one-to-one to the prepared panel.")
    summary.update({"inputs_job_id": args.inputs_job, "panel_identity": panel.cache.key,
                    "audit_report": str(audit_path), "fraction_of_formation_panel_percent": 100*len(cases)/panel.report["total_stock_months"],
                    "flagged_with_observed_next_return": labels, "flagged_with_missing_next_return": len(cases)-labels,
                    "hypothetical_exclusion_initial_industry_count": len(after),
                    "hypothetical_exclusion_initial_industry_codes_lost": sorted(before-after),
                    "panel_changed": False, "raw_files_changed": False, "jobs_submitted_or_cancelled": False})
    print(json.dumps(summary, indent=2), flush=True)
    print("READ_ONLY_REVIEW_COMPLETED: no sample policy has been applied.")


if __name__ == "__main__":
    main()
