"""Export aggregate A coverage tables/figures from a completed checked panel."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import uuid

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.artifacts import file_sha256
from gkx.characteristic_schema import CHARACTERISTICS
from gkx.coverage_report import coverage_tables, plot_coverage
from gkx.training_inputs import PanelSnapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--panel-job")
    source.add_argument("--panel-report", type=Path)
    args = parser.parse_args()
    if args.panel_job:
        matches = [path for path in (ROOT/"_data/panel_prepared").glob("*/panel_complete_*.json")
                   if str(json.loads(path.read_text(encoding="utf-8")).get("slurm_job_id")) == args.panel_job]
        if len(matches) != 1:
            raise ValueError("Require one completed panel report for the specified job.")
        args.panel_report = matches[0]
    panel = PanelSnapshot(args.panel_report)
    audit_path = Path(panel.report["formation_audit_report"])
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if (not audit.get("passed") or not audit.get("actual_formation_keys_verified")
            or audit.get("panel_identity") != panel.cache.key):
        raise ValueError("Final formation audit for this exact panel has not passed.")
    counts = pd.concat([panel.cache.read(f"coverage/{part['year']}") for part in panel.report["yearly"]], ignore_index=True)
    tables = coverage_tables(counts, panel.report["first_target_month"], panel.report["last_target_month"])
    if (int(tables["monthly"].stocks.sum()) != panel.report["total_stock_months"]
            or int(tables["monthly"].labels.sum()) != panel.report["labeled_stock_months"]):
        raise ValueError("Coverage counts differ from the completed panel report.")
    actual = tables["characteristics"].loc[lambda f: f.period.eq("full_panel")].set_index("characteristic").observed_stock_months
    if any(int(actual[name]) != panel.report["observed_characteristic_counts"][name] for name in CHARACTERISTICS):
        raise ValueError("Pre-imputation characteristic counts differ from the panel report.")
    directory = ROOT/"_output/panel_coverage"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8])
    directory.mkdir(parents=True)
    for name, frame in tables.items():
        with (directory/f"coverage_{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            frame.to_csv(stream, index=False, float_format="%.10g")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT/"_output/matplotlib_cache"))
    with (directory/"coverage_annual.png").open("xb") as png, (directory/"coverage_annual.svg").open("xb") as svg:
        plot_coverage(tables["annual"], png, svg)
    report = {"complete": True, "source_origin": "original_wrds_rebuild", "panel_report": str(panel.report_path),
              "panel_identity": panel.cache.key, "formation_audit": str(audit_path), "formation_audit_sha256": file_sha256(audit_path),
              "total_formation_stock_months": panel.report["total_stock_months"], "labeled_stock_months": panel.report["labeled_stock_months"],
              "characteristics": len(CHARACTERISTICS), "first_target_month": panel.report["first_target_month"],
              "last_target_month": panel.report["last_target_month"], "counts_before_imputation": True,
              "denominator": "all retained formation stock-months; frequency groups also divide by characteristic count",
              "includes_stock_identifiers_or_return_values": False, "directory": str(directory),
              "code_sha256": {"coverage_report.py": file_sha256(ROOT/"src/gkx/coverage_report.py"),
                              "report_panel_coverage.py": file_sha256(__file__)},
              "outputs_sha256": {path.name: file_sha256(path) for path in directory.iterdir() if path.is_file()}}
    with (directory/"complete.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"A_COVERAGE_COMPLETED: {directory/'complete.json'}", flush=True)


if __name__ == "__main__":
    main()
