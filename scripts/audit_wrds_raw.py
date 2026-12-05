"""Offline source audit for a Slurm compute job; produces aggregate diagnostics only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.raw_store import RawStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=1950)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "_data/wrds_raw")
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    store = RawStore(args.raw_root)
    report = store.inventory(args.start_year, args.end_year)
    report.update(created_utc=datetime.now(timezone.utc).isoformat(),
                  slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                  raw_download_complete=report["all_sources_complete"],
                  characteristic_panel_complete=False)
    if not report["all_sources_complete"]:
        print(json.dumps(report, indent=2))
        raise SystemExit(1)
    if not args.inventory_only:
        diagnostics = {}
        specs = {
            "monthly": (["permno", "date"], ["permno", "date", "prc", "shrout", "ret"]),
            "annual": (["gvkey", "datadate"], ["gvkey", "datadate", "fyear", "curcd", "at", "sale", "ceq", "seq"]),
            "quarterly": (["gvkey", "datadate"], ["gvkey", "datadate", "fyearq", "fqtr", "curcdq", "atq", "ibq", "rdq"]),
        }
        for name, (keys, columns) in specs.items():
            frame = store.read(name, None if name == "annual" else args.start_year, args.end_year, columns)
            result = {"rows": len(frame), "duplicate_key_rows": int(frame.duplicated(keys, keep=False).sum()),
                      "missing_key_rows": int(frame[keys].isna().any(axis=1).sum()),
                      "missing": frame.isna().sum().astype(int).to_dict(),
                      "first_date": str(pd.to_datetime(frame[keys[-1]]).min().date()),
                      "last_date": str(pd.to_datetime(frame[keys[-1]]).max().date())}
            if name == "annual":
                result["duplicate_fiscal_period_rows"] = int(frame.duplicated(["gvkey", "fyear"], keep=False).sum())
                result["currency_counts"] = frame.curcd.fillna("MISSING").value_counts().to_dict()
            if name == "quarterly":
                result["duplicate_fiscal_period_rows"] = int(frame.duplicated(["gvkey", "fyearq", "fqtr"], keep=False).sum())
                result["currency_counts"] = frame.curcdq.fillna("MISSING").value_counts().to_dict()
                rdq = pd.to_datetime(frame.rdq)
                result["release_before_period_end"] = int((rdq < pd.to_datetime(frame.datadate)).sum())
            diagnostics[name] = result
            print(f"Audited {name}: {len(frame):,} source rows", flush=True)
        report["diagnostics"] = diagnostics
        names = store.read("names")
        names["namedt"], names["nameendt"] = pd.to_datetime(names.namedt), pd.to_datetime(names.nameendt)
        listed = names.loc[names.exchcd.isin([1, 2, 3])].copy()
        listed["sic2"] = np.floor(pd.to_numeric(listed.siccd, errors="coerce")/100)
        report["sic2_from_effective_listed_name_intervals"] = {
            label: sorted(int(code) for code in listed.loc[
                (listed.namedt <= end) & (listed.nameendt >= begin), "sic2"].dropna().unique())
            for label, begin, end in [("initial_training", "1957-03-01", "1974-12-31"),
                                      ("original_sample", "1957-03-01", "2016-12-31"),
                                      ("update_sample", "2017-01-01", "2024-12-31")]
        }
        report["source_keys_unique"] = all(v["duplicate_key_rows"] == 0 and v["missing_key_rows"] == 0
                                            for v in diagnostics.values())
        report["fiscal_periods_unique"] = all(v.get("duplicate_fiscal_period_rows", 0) == 0 for v in diagnostics.values())
        report["ready_for_accounting_formulas"] = (
            report["source_keys_unique"] and report["fiscal_periods_unique"]
            and diagnostics["annual"]["missing"]["fyear"] == 0
            and diagnostics["quarterly"]["missing"]["fyearq"] == 0
            and diagnostics["quarterly"]["missing"]["fqtr"] == 0)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "_output/data_audit"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"raw_audit_{stamp}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
