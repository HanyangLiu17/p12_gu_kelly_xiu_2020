"""Offline integration of the original-WRDS 94-characteristic panel.

Requires exact completed accounting, market and public snapshots, plus an
explicit accounting-currency choice. No model is fitted by this script.
"""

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
sys.path.insert(0, str(ROOT / "src"))
from gkx.announcement_features import announcement_features
from gkx.artifacts import ArtifactStore, file_sha256
from gkx.characteristic_schema import CHARACTERISTICS
from gkx.industry_design import initial_industry_codebook
from gkx.panel_build import assemble_year, financial_features, realized_monthly_returns
from gkx.panel_primitives import monthly_base
from gkx.raw_store import RawStore


def verify_snapshot(directory, hashes):
    if not hashes:
        raise ValueError(f"No completed-file hashes for snapshot {directory}.")
    for name, expected in hashes.items():
        if Path(name).name != name or file_sha256(directory/name) != expected:
            raise ValueError(f"Snapshot file changed: {directory/name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accounting-directory", type=Path, required=True)
    market_choice = parser.add_mutually_exclusive_group(required=True)
    market_choice.add_argument("--market-report", type=Path)
    market_choice.add_argument("--market-job-id")
    parser.add_argument("--public-directory", type=Path, required=True)
    parser.add_argument("--currency-policy", choices=["usd_statements_only"], required=True)
    parser.add_argument("--target-start", default="1957-03")
    parser.add_argument("--target-end", default="2024-12")
    args = parser.parse_args()
    accounting_report = json.loads((args.accounting_directory / "complete.json").read_text(encoding="utf-8"))
    if not accounting_report.get("normalization_complete"):
        raise ValueError("Accounting normalization is incomplete.")
    verify_snapshot(args.accounting_directory, accounting_report["prepared_sha256"])
    public = json.loads((args.public_directory / "complete.json").read_text(encoding="utf-8"))
    verify_snapshot(args.public_directory, public["prepared_sha256"])
    if args.market_job_id:
        matches = []
        for path in (ROOT / "_data/market_prepared").glob("*/market_complete_*.json"):
            report = json.loads(path.read_text(encoding="utf-8"))
            if str(report.get("slurm_job_id")) == args.market_job_id and report.get("market_complete"):
                matches.append(path)
        if len(matches) != 1:
            raise ValueError(f"Expected one completed market report for job {args.market_job_id}; found {len(matches)}.")
        args.market_report = matches[0]
    market_report = json.loads(args.market_report.read_text(encoding="utf-8"))
    if not market_report.get("market_complete"):
        raise ValueError("Market build is incomplete.")
    market = ArtifactStore(Path(market_report["directory"]).parent, market_report["identity"])
    if market.key != market_report["identity_sha256"]:
        raise ValueError("Market snapshot identity does not match its completion report.")
    store = RawStore(ROOT / "_data/wrds_raw")
    last_year = pd.Period(args.target_end, freq="M").year
    links, names, sp500 = store.read("links"), store.read("names"), store.read("sp500")
    delist = store.read("delist", 1950, last_year)
    def initial_universe():
        for year in range(1957, 1975):
            initial = monthly_base(store.read("monthly", year, year), names, delist)
            yield pd.DataFrame({"sic2": initial.sic2,
                                "target_month": (pd.PeriodIndex(initial.asof_month, freq="M")+1).astype(str)})
    preliminary_codebook = initial_industry_codebook(initial_universe())
    print(f"Initial training industry check: {preliminary_codebook['industry_count']} codes; "
          f"{preliminary_codebook['feature_count']} inputs", flush=True)
    metadata_inputs = [store.receipt(name) for name in ["links", "names", "sp500"]]
    identity = {"stage": "original_wrds_94_characteristic_panel", "version": 1,
                "source_origin": "original_wrds_rebuild", "currency_policy": args.currency_policy,
                "target_start": args.target_start, "target_end": args.target_end,
                "accounting_sha256": file_sha256(args.accounting_directory / "complete.json"),
                "market_identity": market.key, "public_sha256": file_sha256(args.public_directory / "complete.json"),
                "link_membership_inputs": [{key: value[key] for key in ["path", "query_sha256", "rows", "file_bytes"]}
                                           for value in metadata_inputs],
                "code": {name: file_sha256(ROOT / "src/gkx" / name) for name in
                         ["panel_build.py", "accounting_features.py", "availability.py", "announcement_features.py",
                          "panel_primitives.py", "splits.py", "industry_design.py"]},
                "script_sha256": file_sha256(__file__),
                "rank_imputation": "observed ranks [-1,1], median rank fill; whole missing month gets zero",
                "industry": "fixed initial train 1957-03..1974-12 nonzero historical SIC2; exactly 74 required; others zero",
                "portfolio_accounting": "previous-calendar-year available reports; USD millions / previous December CRSP dollars",
                "portfolio_universe": "10/11 share codes for FF sorts; all listed share codes retained for stock predictions"}
    cache = ArtifactStore(ROOT / "_data/panel_prepared", identity)
    cpi_frame = pd.read_parquet(args.public_directory / "fiscal_cpi.parquet")
    cpi = pd.Series(cpi_frame.fiscal_cpi.to_numpy(), index=pd.PeriodIndex(cpi_frame.month, freq="M"))
    for frequency in ["annual", "quarterly"]:
        if cache.completed(f"financial/{frequency}") is None:
            normalized = pd.read_parquet(args.accounting_directory / f"{frequency}.parquet")
            values = financial_features(normalized, frequency, currency_policy=args.currency_policy, fiscal_cpi=cpi)
            cache.write(f"financial/{frequency}", values)
            normalized = values = None
            print(f"Prepared own-firm {frequency} formulas", flush=True)
    annual, quarter = cache.read("financial/annual"), cache.read("financial/quarterly")
    normalized_quarters = pd.read_parquet(args.accounting_directory / "quarterly.parquet",
                                        columns=["gvkey", "datadate", "rdq", "_statement_usable"])
    macro = pd.read_parquet(args.public_directory / "macro.parquet")
    reports = []
    for item in market_report["yearly"]:
        year = item["year"]
        names_to_write = [f"panel/{year}", f"unranked/{year}", f"coverage/{year}"]
        complete = [cache.completed(name) for name in names_to_write]
        if not all(complete):
            formation = market.read(f"characteristics/{year}")
            first, last = pd.Timestamp(year-2, 1, 1), pd.Timestamp(year, 12, 31)
            a = annual.loc[annual.datadate.between(first, last)]
            q = quarter.loc[quarter.datadate.between(first, last)]
            event_quarters = normalized_quarters.loc[normalized_quarters._statement_usable
                & normalized_quarters.datadate.between(pd.Timestamp(year-1, 1, 1), last)
                & pd.to_datetime(normalized_quarters.rdq).le(last)]
            daily = store.read("daily", year-2, year, ["permno", "date", "ret", "vol"])
            calendar = store.read("market_daily", year-2, year, ["date"]).date
            events = announcement_features(event_quarters, links, daily, calendar)
            outcomes = realized_monthly_returns(store.read("monthly", year, min(year+1, last_year)), delist)
            previous = monthly_base(store.read("monthly", year-1, year-1), names, delist)
            december = previous.loc[previous.asof_month.dt.month.eq(12), ["permno", "market_equity"]].rename(
                columns={"market_equity": "december_market_equity"})
            outputs = assemble_year(formation, a, q, links, macro, sp500, outcomes, december, events,
                                    target_start=args.target_start, target_end=args.target_end)
            for name, output, previous_record in zip(names_to_write, outputs, complete):
                if previous_record is None:
                    cache.write(name, output)
            print(f"Integrated 94 characteristics: {year}; {len(outputs[0]):,} formation observations", flush=True)
        coverage = cache.read(f"coverage/{year}")
        reports.append({"year": year, "panel": cache.completed(f"panel/{year}"),
                        "coverage": cache.completed(f"coverage/{year}"),
                        "stock_months": int(coverage.stocks.sum()), "labeled_stock_months": int(coverage.labels.sum())})
    coverage = pd.concat([cache.read(f"coverage/{item['year']}") for item in reports], ignore_index=True)
    targets = (pd.PeriodIndex(coverage.asof_month, freq="M")+1).sort_values()
    required = pd.period_range(args.target_start, args.target_end, freq="M")
    counts = coverage[list(CHARACTERISTICS)].sum().astype(int)
    never_observed = counts.index[counts.eq(0)].tolist()
    complete_months = targets.equals(required)
    codebook = initial_industry_codebook(cache.read(f"panel/{item['year']}", columns=["sic2", "target_month"])
                                       for item in reports if item["year"] <= 1974)
    if codebook["codes"] != preliminary_codebook["codes"]:
        raise ValueError("Integrated panel industry vocabulary differs from the original formation universe.")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "identity": identity, "identity_sha256": cache.key, "directory": str(cache.directory),
              "source_origin": "original_wrds_rebuild", "industry_codebook": codebook, "panel_complete": complete_months,
              "ready_for_model_fitting": complete_months and not never_observed,
              "yearly": reports, "observed_characteristic_counts": counts.to_dict(),
              "never_observed_characteristics": never_observed,
              "total_stock_months": int(coverage.stocks.sum()), "labeled_stock_months": int(coverage.labels.sum()),
              "first_target_month": str(targets.min()), "last_target_month": str(targets.max()),
              "original_test_period": ["1987-01", "2016-12"], "update_test_period": ["2017-01", args.target_end]}
    report_path = cache.directory / f"panel_complete_{uuid.uuid4().hex}.json"
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({key: report[key] for key in ["panel_complete", "ready_for_model_fitting", "industry_codebook", "never_observed_characteristics",
                      "total_stock_months", "labeled_stock_months", "first_target_month", "last_target_month"]}, indent=2))
    print(f"PANEL_REPORT: {report_path}", flush=True)
    if not report["ready_for_model_fitting"]:
        raise SystemExit("Panel validation requires attention; model fitting is not authorized by this report.")


if __name__ == "__main__":
    main()
