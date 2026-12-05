"""Conservative, causal normalization of original Compustat statements.

Only derived records are combined or masked. The raw store is never modified.
The prior-annual calendar projection adapts the team's reviewed implementation
at e2b1978d48ac1859ccf79903b5a8a407761dc6a6, accounting._quarter_calendars.
No later annual report may resolve an earlier ambiguous quarterly filing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel_primitives import assert_unique, statement_available_month


def _project_quarter(day, annual):
    if annual is None or annual.empty:
        return None
    eligible = annual.loc[(annual._available <= day) & (annual._expires >= day)]
    if eligible.empty:
        return None
    anchor = eligible.iloc[-1]
    months = (day.year-anchor.datadate.year)*12 + day.month-anchor.datadate.month
    info = {"annual_end": anchor.datadate, "annual_fyear": int(anchor.fyear)}
    if months % 3:
        return info
    steps = months//3
    return {**info, "expected_fyearq": int(anchor.fyear)+(steps+3)//4,
            "expected_fqtr": (steps-1) % 4 + 1}


def _valid_period(frame, quarterly):
    year = frame.fyearq if quarterly else frame.fyear
    valid = year.notna() & year.mod(1).eq(0) & year.between(1900, 2300)
    if quarterly:
        valid &= frame.fqtr.notna() & frame.fqtr.mod(1).eq(0) & frame.fqtr.between(1, 4)
    return valid


def _history_segments(frame, quarterly):
    """Restart at unknown filings and changes in the fiscal calendar, causally.

    Exact fiscal lags may span a missing observation only if the remaining
    fiscal labels and calendar spacing agree. A transition-period report can
    supply its own ratios, but cannot be treated as an ordinary 12/3-month lag.
    Appending later filings cannot change a preceding record's segment.
    """
    period = 4*frame.fyearq+frame.fqtr if quarterly else frame.fyear
    month = frame.datadate.dt.year*12+frame.datadate.dt.month
    groups = frame.gvkey
    previous_period = period.groupby(groups, sort=False).shift()
    previous_month = month.groupby(groups, sort=False).shift()
    previous_valid = frame._statement_usable.groupby(groups, sort=False).shift(fill_value=False)
    difference = period-previous_period
    regular = difference.gt(0) & (month-previous_month).eq((3 if quarterly else 12)*difference)
    restart = ~frame._statement_usable | ~previous_valid | ~regular
    return restart.cumsum().astype("int64"), restart & previous_valid


def normalize_statements(statements, frequency, annual=None):
    """Return one dated record per firm plus an explanation of every exception.

    Whole-row equality is required for exact copies. Multiple quarterly versions
    require one unique match to a previously public regular annual calendar;
    otherwise retain a key-only masked filing. Missing fiscal identifiers are
    also masked. A release date before period end is treated as unknown for
    announcement features; fixed publication delays still apply to accounting.
    """
    if frequency not in ("annual", "quarterly"):
        raise ValueError("frequency must be annual or quarterly.")
    quarterly = frequency == "quarterly"
    keys = ["gvkey", "datadate"]
    raw_columns = list(statements.columns)
    if any(name.startswith("_") for name in raw_columns):
        raise ValueError("Normalize original source columns only, not an already derived frame.")
    f = statements.copy().reset_index(drop=True)
    f["datadate"] = pd.to_datetime(f.datadate)
    if f[keys].isna().any().any():
        raise ValueError("Missing company or fiscal-end date requires source review.")
    f["gvkey"] = f.gvkey.astype(str)
    for name in (["fyearq", "fqtr"] if quarterly else ["fyear"]):
        f[name] = pd.to_numeric(f[name], errors="raise")
    if quarterly:
        f["rdq"] = pd.to_datetime(f.rdq)
    repeated = f.duplicated(keys, keep=False)
    base = f.loc[~repeated].copy()
    base["_decision"] = "unique"
    base["_source_rows"] = 1
    base["_distinct_versions"] = 1
    calendars = {}
    if quarterly and annual is not None and not annual.empty:
        a = annual.loc[annual._statement_usable, [*keys, "fyear", "available_month"]].copy()
        a["_available"] = pd.PeriodIndex(a.available_month, freq="M").to_timestamp("M")
        a["_expires"] = (pd.PeriodIndex(a.datadate, freq="M")+18).to_timestamp("M")
        a = a.sort_values("datadate")
        calendars = {key: group for key, group in a.groupby("gvkey", sort=False)}
    audit, selected = [], []
    for (firm, day), group in f.loc[repeated].groupby(keys, sort=True):
        versions = group.drop_duplicates(raw_columns)
        chosen, projection = None, None
        if len(versions) == 1:
            chosen, decision = versions.iloc[0].copy(), "exact_copy"
        else:
            decision = "conflicting_annual_versions"
            if quarterly:
                projection = _project_quarter(day, calendars.get(firm))
                decision = "no_eligible_annual" if projection is None else "no_regular_projection"
                if projection is not None and "expected_fqtr" in projection:
                    wanted = versions.fyearq.eq(projection["expected_fyearq"]) & versions.fqtr.eq(projection["expected_fqtr"])
                    matching = versions.loc[wanted]
                    decision = "no_calendar_match" if matching.empty else "multiple_calendar_matches"
                    if len(matching) == 1:
                        chosen, decision = matching.iloc[0].copy(), "prior_annual_calendar"
        if chosen is None:
            chosen = pd.Series({name: np.nan for name in raw_columns}, dtype=object)
            chosen["gvkey"], chosen["datadate"] = firm, day
            if quarterly:
                chosen["rdq"] = pd.NaT
        chosen["_decision"] = decision
        chosen["_source_rows"], chosen["_distinct_versions"] = len(group), len(versions)
        selected.append(chosen)
        audit.append({"gvkey": firm, "datadate": day, "source_rows": len(group),
                      "distinct_versions": len(versions), "decision": decision, **(projection or {})})
    if selected:
        base = pd.concat([base, pd.DataFrame(selected)], ignore_index=True)
    base = base.sort_values(keys).reset_index(drop=True)
    base["datadate"] = pd.to_datetime(base.datadate)
    base["_statement_usable"] = _valid_period(base, quarterly)
    invalid = ~base._statement_usable
    for row in base.loc[invalid & base._decision.isin(["unique", "exact_copy"])].itertuples():
        audit.append({"gvkey": row.gvkey, "datadate": row.datadate, "decision": "missing_or_invalid_fiscal_period"})
    base.loc[invalid & base._decision.isin(["unique", "exact_copy"]), "_decision"] = "missing_or_invalid_fiscal_period"
    payload = [name for name in raw_columns if name not in keys]
    base.loc[invalid, payload] = np.nan
    base["_invalid_release_date"] = False
    if quarterly:
        base["rdq"] = pd.to_datetime(base.rdq)
        bad_release = base.rdq < base.datadate
        base.loc[bad_release, "_invalid_release_date"] = True
        for row in base.loc[bad_release, [*keys, "rdq"]].itertuples(index=False):
            audit.append({"gvkey": row.gvkey, "datadate": row.datadate,
                          "decision": "release_before_period_end", "invalid_rdq": row.rdq})
        base.loc[bad_release, "rdq"] = pd.NaT
    base["available_month"] = statement_available_month(base.datadate, frequency,
                                                        base.rdq if quarterly else None).astype(str)
    base["_history_segment"], breaks = _history_segments(base, quarterly)
    for row in base.loc[breaks & base._statement_usable, keys].itertuples(index=False):
        audit.append({"gvkey": row.gvkey, "datadate": row.datadate, "decision": "fiscal_calendar_break"})
    assert_unique(base, keys, "normalized statement")
    valid = base.loc[base._statement_usable]
    period_keys = ["gvkey", "_history_segment", "fyearq", "fqtr"] if quarterly else ["gvkey", "_history_segment", "fyear"]
    assert_unique(valid, period_keys, "normalized fiscal history")
    audit_frame = pd.DataFrame(audit, columns=list(dict.fromkeys([
        *keys, "decision", "source_rows", "distinct_versions", "annual_end", "annual_fyear",
        "expected_fyearq", "expected_fqtr", "invalid_rdq"])))
    return base, audit_frame.sort_values([*keys, "decision"]).reset_index(drop=True)


def normalization_summary(original, normalized, audit, frequency):
    periods = ["gvkey", "fyearq", "fqtr"] if frequency == "quarterly" else ["gvkey", "fyear"]
    valid = _valid_period(original, frequency == "quarterly")
    return {"raw_rows": len(original), "derived_filing_rows": len(normalized),
            "usable_filings": int(normalized._statement_usable.sum()),
            "masked_filings": int((~normalized._statement_usable).sum()),
            "raw_duplicate_date_rows": int(original.duplicated(["gvkey", "datadate"], keep=False).sum()),
            "raw_duplicate_valid_fiscal_period_rows": int(original.loc[valid].duplicated(periods, keep=False).sum()),
            "raw_missing_or_invalid_fiscal_period_rows": int((~valid).sum()),
            "decisions": audit.decision.value_counts().astype(int).to_dict(),
            "raw_files_changed": False}
