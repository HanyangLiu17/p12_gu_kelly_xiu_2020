"""After explicit confirmation, write a new formation-corrected original-WRDS panel."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from gkx.announcement_features import announcement_features
from gkx.artifacts import ArtifactStore, file_sha256
from gkx.characteristic_schema import CHARACTERISTICS
from gkx.formation_policy import POLICY, filter_reviewed_formations, normalize_cases, require_formation_approval
from gkx.formation_audit import validate_formation_history
from gkx.industry_design import initial_industry_codebook
from gkx.panel_build import assemble_year, realized_monthly_returns
from gkx.panel_primitives import monthly_base
from gkx.raw_store import RawStore
from gkx.training_inputs import PanelSnapshot


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def snapshot_by_hash(paths, expected):
    matches = [path for path in paths if file_sha256(path) == expected]
    if len(matches) != 1:
        raise ValueError(f"Expected one immutable source snapshot for hash {expected}.")
    path = matches[0]
    report = read_json(path)
    for name, sha in report["prepared_sha256"].items():
        if Path(name).name != name or file_sha256(path.parent/name) != sha:
            raise ValueError(f"Prepared source file changed: {path.parent/name}")
    return path.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(args.plan)
    parent = PanelSnapshot(plan["parent_panel_report"])
    audit_path, cases_path = Path(plan["audit_report"]), Path(plan["cases_file"])
    audit_hash, cases_hash = file_sha256(audit_path), file_sha256(cases_path)
    choices = read_json(ROOT/"config/approved_data_choices.json")
    decision = require_formation_approval(choices, parent.cache.key, audit_path.name)
    if (file_sha256(parent.report_path) != plan["parent_panel_report_sha256"]
            or audit_hash != plan["audit_sha256"] or cases_hash != plan["cases_sha256"]):
        raise ValueError("Reviewed source receipts changed after repair submission.")
    if plan["approval_sha256"] != file_sha256(ROOT/"config/approved_data_choices.json"):
        raise ValueError("Approved policy changed after the repair was scheduled.")
    for name, sha in plan["repair_code"].items():
        if file_sha256(ROOT/name) != sha:
            raise ValueError(f"Repair implementation changed after submission: {name}")
    audit, cases = read_json(audit_path), normalize_cases(pd.read_parquet(cases_path))
    if (audit["panel_identity"] != parent.cache.key or len(cases) != decision["expected_exclusions"]
            or len(cases) != audit["needs_review_stock_months"]):
        raise ValueError("The reviewed cases do not match the approved source panel/audit.")
    # Reuse only the immutable own-statement calculations with unchanged formulas.
    for name in ["panel_build.py", "accounting_features.py"]:
        if parent.report["identity"]["code"][name] != file_sha256(ROOT/"src/gkx"/name):
            raise ValueError(f"Own-statement formula implementation changed: {name}")
    accounting = snapshot_by_hash((ROOT/"_data/accounting_prepared").glob("*/complete.json"),
                                   parent.report["identity"]["accounting_sha256"])
    public = snapshot_by_hash((ROOT/"_data/public").glob("prepared*/complete.json"),
                              parent.report["identity"]["public_sha256"])
    market_key = parent.report["identity"]["market_identity"]
    market_reports = [read_json(path) for path in (ROOT/"_data/market_prepared"/market_key[:24]).glob("market_complete_*.json")]
    market_reports = [value for value in market_reports if value.get("market_complete") and value.get("identity_sha256") == market_key]
    if not market_reports:
        raise ValueError("Original completed market snapshot is missing.")
    market = ArtifactStore(ROOT/"_data/market_prepared", market_reports[0]["identity"])
    if market.key != market_key:
        raise ValueError("Market-stage identity changed.")
    store = RawStore(ROOT/"_data/wrds_raw")
    last_year = int(parent.report["last_target_month"][:4])
    index = store.read("market_daily", 1957, last_year, columns=["date"])
    index["date"] = pd.to_datetime(index.date)
    dates = index.groupby(index.date.dt.to_period("M").astype(str)).date.max()
    links, names, sp500 = store.read("links"), store.read("names"), store.read("sp500")
    delist = store.read("delist", 1950, last_year)
    for name, expected in zip(["links", "names", "sp500"], parent.report["identity"]["link_membership_inputs"]):
        receipt = store.receipt(name)
        if any(receipt[key] != expected[key] for key in ["path", "query_sha256", "rows", "file_bytes"]):
            raise ValueError(f"Original link/membership snapshot changed: {name}")
    identity = {**parent.report["identity"], "version": 2, "parent_panel_identity": parent.cache.key,
                "formation_policy": POLICY, "reviewed_audit_file": str(audit_path), "reviewed_audit_sha256": audit_hash,
                "reviewed_cases_file": str(cases_path), "reviewed_cases_sha256": cases_hash,
                "code": {name: file_sha256(ROOT/"src/gkx"/name) for name in [*parent.report["identity"]["code"], "formation_policy.py"]},
                "script_sha256": file_sha256(__file__)}
    cache = ArtifactStore(ROOT/"_data/panel_prepared", identity)
    annual, quarterly = parent.cache.read("financial/annual"), parent.cache.read("financial/quarterly")
    for frequency, values in [("annual", annual), ("quarterly", quarterly)]:
        if cache.completed(f"financial/{frequency}") is None:
            cache.write(f"financial/{frequency}", values)
    normalized = pd.read_parquet(accounting/"quarterly.parquet", columns=["gvkey", "datadate", "rdq", "_statement_usable"])
    macro = pd.read_parquet(public/"macro.parquet")
    reports = []
    for part in parent.report["yearly"]:
        year = part["year"]
        outputs = [f"panel/{year}", f"unranked/{year}", f"coverage/{year}", f"formation_exclusions/{year}"]
        if not all(cache.completed(name) for name in outputs):
            formation = market.read(f"characteristics/{year}")
            target = (pd.PeriodIndex(formation.asof_month, freq="M")+1).astype(str)
            formation = formation.loc[(target >= parent.report["first_target_month"]) & (target <= parent.report["last_target_month"])].copy()
            reviewed = cases.loc[pd.PeriodIndex(cases.asof_month, freq="M").year == year]
            formation, exclusions = filter_reviewed_formations(formation, reviewed, dates)
            first, last = pd.Timestamp(year-2, 1, 1), pd.Timestamp(year, 12, 31)
            a = annual.loc[annual.datadate.between(first, last)]
            q = quarterly.loc[quarterly.datadate.between(first, last)]
            announced = normalized.loc[normalized._statement_usable & normalized.datadate.between(pd.Timestamp(year-1, 1, 1), last)
                                      & pd.to_datetime(normalized.rdq).le(last)]
            daily = store.read("daily", year-2, year, columns=["permno", "date", "ret", "vol"])
            calendar = store.read("market_daily", year-2, year, columns=["date"]).date
            events = announcement_features(announced, links, daily, calendar)
            outcomes = realized_monthly_returns(store.read("monthly", year, min(year+1, last_year)), delist)
            previous = monthly_base(store.read("monthly", year-1, year-1), names, delist)
            december = previous.loc[previous.asof_month.dt.month.eq(12), ["permno", "market_equity"]].rename(columns={"market_equity": "december_market_equity"})
            ranked, raw, coverage = assemble_year(formation, a, q, links, macro, sp500, outcomes, december, events,
                                                 target_start=parent.report["first_target_month"], target_end=parent.report["last_target_month"])
            old = parent.cache.read(f"panel/{year}", columns=["permno", "target_month", "y_true"])
            matched = ranked[["permno", "target_month", "y_true"]].merge(old, on=["permno", "target_month"], how="left",
                                                                          validate="one_to_one", suffixes=("", "_parent"), indicator=True)
            if matched._merge.ne("both").any() or not np.array_equal(matched.y_true, matched.y_true_parent, equal_nan=True):
                raise ValueError("An existing realized return changed during formation repair.")
            if len(ranked)+len(exclusions) != len(old):
                raise ValueError("Formation repair does not reconcile to its parent stock-month count.")
            for name, output in zip(outputs, [ranked, raw, coverage, exclusions]):
                if cache.completed(name) is None:
                    cache.write(name, output)
            print(f"Rebuilt eligible formation cross sections: {year}; {len(ranked):,} retained; {len(exclusions)} reviewed exclusions", flush=True)
        coverage = cache.read(f"coverage/{year}")
        reports.append({"year": year, "panel": cache.completed(f"panel/{year}"), "coverage": cache.completed(f"coverage/{year}"),
                        "formation_exclusions": cache.completed(f"formation_exclusions/{year}"),
                        "stock_months": int(coverage.stocks.sum()), "labeled_stock_months": int(coverage.labels.sum())})
    coverage = pd.concat([cache.read(f"coverage/{part['year']}") for part in reports], ignore_index=True)
    targets = (pd.PeriodIndex(coverage.asof_month, freq="M")+1).sort_values()
    if not targets.equals(pd.period_range(parent.report["first_target_month"], parent.report["last_target_month"], freq="M")):
        raise ValueError("Formation repair lost an evaluation month.")
    n, labeled = int(coverage.stocks.sum()), int(coverage.labels.sum())
    if (n != parent.report["total_stock_months"]-len(cases) or labeled != parent.report["labeled_stock_months"]
            or n != decision["expected_formation_stock_months"] or labeled != decision["expected_labeled_stock_months"]):
        raise ValueError("Formation repair changed more than the approved formation episodes.")
    codebook = initial_industry_codebook(cache.read(f"panel/{part['year']}", columns=["sic2", "target_month"])
                                       for part in reports if part["year"] <= 1974)
    if codebook["codes"] != parent.codebook["codes"]:
        raise ValueError("Industry vocabulary differs from the reviewed repair impact.")
    counts = coverage[list(CHARACTERISTICS)].sum().astype(int)
    never = counts.index[counts.eq(0)].tolist()
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "identity": identity, "identity_sha256": cache.key, "directory": str(cache.directory), "source_origin": "original_wrds_rebuild",
              "panel_complete": True, "ready_for_model_fitting": not never, "industry_codebook": codebook,
              "yearly": reports, "total_stock_months": n, "labeled_stock_months": labeled,
              "observed_characteristic_counts": counts.to_dict(), "never_observed_characteristics": never,
              "first_target_month": str(targets.min()), "last_target_month": str(targets.max()),
              "original_test_period": ["1987-01", "2016-12"], "update_test_period": ["2017-01", str(targets.max())],
              "formation_policy": POLICY, "excluded_formation_stock_months": len(cases), "parent_panel_report": str(parent.report_path),
              "parent_files_changed": False, "raw_files_changed": False, "existing_realized_returns_preserved": True}
    report["formation_audit_report"] = str(validate_formation_history(SimpleNamespace(report=report, cache=cache), ROOT))
    path = cache.directory/f"panel_complete_{uuid.uuid4().hex}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({key: report[key] for key in ["panel_complete", "ready_for_model_fitting", "total_stock_months", "labeled_stock_months", "excluded_formation_stock_months", "existing_realized_returns_preserved"]}, indent=2), flush=True)
    print(f"PANEL_REPORT: {path}", flush=True)
    if never:
        raise SystemExit("A characteristic became entirely unobserved; review before fitting.")


if __name__ == "__main__":
    main()
