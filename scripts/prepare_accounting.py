"""Normalize derived filings, then audit currencies/SIC in actual US stock-months.

Run offline on a compute node. All original files are retained. Detailed firm
records stay in the ignored private data directory; stdout contains aggregates.
This is a data-preparation stage, not the completed 94-characteristic panel.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.accounting_cleaning import normalize_statements, normalization_summary
from gkx.availability import attach_statements, effective_links
from gkx.panel_primitives import monthly_base
from gkx.raw_store import RawStore


def write_frame(path, frame):
    with path.open("xb") as stream:
        frame.to_parquet(stream, index=False)


def effective_universe_audit(store, annual, quarterly, start_year, end_year):
    names, delist, links = store.read("names"), store.read("delist", 1950, end_year), store.read("links")
    rows, categories, non_usd_firms = [], {}, {"annual": set(), "quarterly": set()}
    categories = {label: {} for label in ["initial_training", "original_sample", "update_sample"]}
    for year in range(start_year, end_year+1):
        base = monthly_base(store.read("monthly", year, year), names, delist)
        base = base.loc[base.asof_month.ge(pd.Period("1957-03", freq="M"))].copy()
        if base.empty:
            continue
        base["asof_month"] = base.asof_month.astype(str)
        mapped = effective_links(base, links)
        result = {"year": year, "eligible_stock_months": len(base),
                  "ccm_mapped_stock_months": int(mapped.gvkey.notna().sum())}
        for name, statements, currency, age in [("annual", annual, "curcd", 18),
                                                  ("quarterly", quarterly, "curcdq", 10)]:
            first = (pd.Period(base.asof_month.min(), freq="M")-age).start_time
            last = pd.Period(base.asof_month.max(), freq="M").end_time
            subset = statements.loc[statements.datadate.between(first, last)]
            attached = attach_statements(base, mapped, subset, [currency, "_statement_usable"], name, age)
            counts = attached[currency].fillna("MISSING").value_counts().astype(int).to_dict()
            result[name+"_currency_stock_months"] = counts
            result[name+"_masked_filing_stock_months"] = int(attached._statement_usable.eq(False).sum())
            non_usd = attached[currency].notna() & attached[currency].ne("USD")
            non_usd_firms[name].update(mapped.loc[non_usd, "gvkey"].dropna().astype(str))
        labels = (["initial_training"] if year <= 1974 else []) + ["original_sample" if year <= 2016 else "update_sample"]
        for label in labels:
            counts = base.sic2.fillna(-1).value_counts().astype(int)
            for code, count in counts.items():
                text_code = "MISSING" if code == -1 else str(int(code))
                categories[label][text_code] = categories[label].get(text_code, 0)+int(count)
        rows.append(result)
        print(f"Audited effective US universe {year}: {len(base):,} stock-months", flush=True)
    totals = {}
    for name in ["annual", "quarterly"]:
        counts = {}
        for row in rows:
            for currency, count in row[name+"_currency_stock_months"].items():
                counts[currency] = counts.get(currency, 0)+count
        totals[name] = {"currency_stock_months": counts, "non_usd_mapped_firms": len(non_usd_firms[name]),
                        "masked_filing_stock_months": sum(row[name+"_masked_filing_stock_months"] for row in rows)}
    return {"yearly": rows, "totals": totals, "sic2_stock_month_counts": categories,
            "universe": "historical NYSE/AMEX/NASDAQ; all share codes; before conditioning on next-month return",
            "diagnostic_fiscal_age_limits": {"annual": 18, "quarterly": 10},
            "currency_converted": False, "industry_codes_forced_to_74": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--universe-start-year", type=int, default=1957)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "_data/wrds_raw")
    args = parser.parse_args()
    store = RawStore(args.raw_root)
    inventory = store.inventory(1950, args.end_year)
    if not inventory["all_sources_complete"]:
        raise ValueError("Finish the original-source download before preparing accounting.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"_"+uuid.uuid4().hex[:8]
    directory = ROOT / "_data/accounting_prepared" / stamp
    directory.mkdir(parents=True)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "stage_version": 1,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "raw_files_changed": False,
              "characteristic_panel_complete": False, "end_year": args.end_year,
              "universe_start_year": args.universe_start_year, "inventory": inventory,
              "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
    prepared = {}
    for name in ["annual", "quarterly"]:
        original = store.read(name, None if name == "annual" else 1950, args.end_year)
        normalized, decisions = normalize_statements(original, name, prepared.get("annual"))
        report[name] = normalization_summary(original, normalized, decisions, name)
        report[name]["raw_currency_counts"] = original["curcd" if name == "annual" else "curcdq"].fillna("MISSING").value_counts().astype(int).to_dict()
        write_frame(directory / f"{name}.parquet", normalized)
        write_frame(directory / f"{name}_decisions.parquet", decisions)
        print(json.dumps({name: report[name]}), flush=True)
        prepared[name] = normalized[["gvkey", "datadate", "available_month", "_statement_usable",
                                     "curcd", "fyear"] if name == "annual" else
                                    ["gvkey", "datadate", "available_month", "_statement_usable", "curcdq"]].copy()
        # Reassignment releases ordinary in-memory references; no file is removed.
        original = normalized = decisions = None
    report["effective_universe"] = effective_universe_audit(
        store, prepared["annual"], prepared["quarterly"], args.universe_start_year, args.end_year)
    report["prepared_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.glob("*.parquet")}
    report["normalization_complete"] = True
    report["ready_for_formal_panel"] = False
    report["pending"] = ["Resolve observed currency/industry diagnostics", "Integrate and validate all 94 characteristics"]
    with (directory / "complete.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({"normalization_complete": True, "annual": report["annual"], "quarterly": report["quarterly"],
                      "effective_us_currency_coverage": report["effective_universe"]["totals"],
                      "actual_sic2_stock_month_counts": report["effective_universe"]["sic2_stock_month_counts"],
                      "ready_for_formal_panel": False, "prepared_directory": str(directory)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
