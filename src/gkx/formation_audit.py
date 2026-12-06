"""Read-only final checks of month-end listing status before formal B training."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import pandas as pd

from .artifacts import ArtifactStore, file_sha256
from .formation_policy import POLICY, normalize_cases, reviewed_keep_mask
from .raw_store import RawStore


def audit_month_end_status(frame, market_dates):
    """A suspended quote alone is not an exit; known termination needs review."""
    month = pd.PeriodIndex(frame.asof_month, freq="M").astype(str)
    last_market_date = pd.to_datetime(pd.Series(month, index=frame.index).map(market_dates))
    if last_market_date.isna().any():
        raise ValueError("Missing CRSP monthly market date for a formation observation.")
    name_end = pd.to_datetime(frame.nameendt)
    delist = pd.to_datetime(frame.dlstdt)
    closed = name_end.lt(last_market_date)
    # CRSP's guide labels 100 and obsolete 150 as still-active statuses. Other
    # dated events are reviewed rather than silently interpreted as tradable.
    ended = delist.notna() & delist.le(last_market_date) & ~frame.dlstcd.isin([100, 150])
    result = {"stock_months": len(frame), "closed_name_interval_at_month_end": int(closed.sum()),
              "delisting_or_inactive_event_at_month_end": int(ended.sum()),
              "quote_date_precedes_month_end_market_date": int(pd.to_datetime(frame.date).lt(last_market_date).sum()),
              "needs_review_stock_months": int((closed | ended).sum()),
              "event_codes_needing_review": frame.loc[ended, "dlstcd"].map(
                  lambda value: str(int(value)) if pd.notna(value) else "MISSING").value_counts().astype(int).to_dict()}
    return result, frame.loc[closed | ended, ["permno", "asof_month", "date", "nameendt", "dlstdt", "dlstcd"]]


def validate_formation_history(panel, project_root):
    root = Path(project_root)
    market_key = panel.report["identity"]["market_identity"]
    reports = []
    for path in (root / "_data/market_prepared" / market_key[:24]).glob("market_complete_*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("market_complete") and value.get("identity_sha256") == market_key:
            reports.append(value)
    if not reports:
        raise ValueError("Original market-stage provenance is missing.")
    market = ArtifactStore(root / "_data/market_prepared", reports[0]["identity"])
    raw = RawStore(root / "_data/wrds_raw")
    index = raw.read("market_daily", 1957, int(panel.report["last_target_month"][:4]), columns=["date"])
    index["month"] = pd.PeriodIndex(pd.to_datetime(index.date), freq="M").astype(str)
    index["date"] = pd.to_datetime(index.date)
    dates = index.groupby("month").date.max()
    summaries, cases = [], []
    reviewed = None
    if panel.report["identity"].get("formation_policy") == POLICY:
        reviewed_path = Path(panel.report["identity"]["reviewed_cases_file"])
        if file_sha256(reviewed_path) != panel.report["identity"]["reviewed_cases_sha256"]:
            raise ValueError("Reviewed formation case file changed.")
        reviewed = normalize_cases(pd.read_parquet(reviewed_path))
    for part in panel.report["yearly"]:
        frame = market.read(f"characteristics/{part['year']}", columns=["permno", "asof_month", "date", "nameendt", "dlstdt", "dlstcd"])
        targets = (pd.PeriodIndex(frame.asof_month, freq="M")+1).astype(str)
        frame = frame.loc[(targets >= panel.report["first_target_month"]) & (targets <= panel.report["last_target_month"])]
        actual = panel.cache.read(f"panel/{part['year']}", columns=["permno", "asof_month"])
        actual["asof_month"] = pd.PeriodIndex(actual.asof_month, freq="M").astype(str)
        if reviewed is not None:
            selected = reviewed.loc[pd.PeriodIndex(reviewed.asof_month, freq="M").year == part["year"]]
            frame = frame.loc[reviewed_keep_mask(frame, selected, dates)].copy()
        expected_keys = frame[["permno", "asof_month"]].sort_values(["permno", "asof_month"]).reset_index(drop=True)
        actual_keys = actual.sort_values(["permno", "asof_month"]).reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(actual_keys, expected_keys, check_dtype=False)
        except AssertionError as error:
            raise ValueError("Actual formation universe does not match the exact declared policy.") from error
        summary, flagged = audit_month_end_status(frame, dates)
        summaries.append({"year": part["year"], **summary})
        if not flagged.empty:
            cases.append(flagged.head(1000))
    token = uuid.uuid4().hex
    directory = root / "_output/data_audit"
    directory.mkdir(parents=True, exist_ok=True)
    codes = {}
    for value in summaries:
        for code, count in value["event_codes_needing_review"].items():
            codes[code] = codes.get(code, 0)+count
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "panel_identity": panel.cache.key,
              "market_identity": market.key, "yearly": summaries,
              "needs_review_stock_months": sum(value["needs_review_stock_months"] for value in summaries),
              "event_codes_needing_review": codes,
              "formation_policy": panel.report["identity"].get("formation_policy", "original_unfiltered_formations"),
              "actual_formation_keys_verified": True,
              "delisting_code_reference": "https://www.crsp.org/crsp_pdf/crsp-us-stock-indexes-databases-data-descriptions-guide-crspaccess/",
              "raw_files_changed": False}
    report["passed"] = report["needs_review_stock_months"] == 0
    path = directory/f"formation_audit_{token}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    if cases:
        with (directory/f"formation_cases_{token}.parquet").open("xb") as stream:
            pd.concat(cases, ignore_index=True).to_parquet(stream, index=False)
    print(f"FORMATION_AUDIT: passed={report['passed']}; needs_review={report['needs_review_stock_months']}; report={path}", flush=True)
    if codes:
        print(f"Event codes requiring review: {json.dumps(codes, sort_keys=True)}", flush=True)
    if not report["passed"]:
        raise ValueError("Review month-end listing events/name intervals before formal training. Original files were retained.")
    return path
