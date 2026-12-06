"""Opt-in, reviewed exclusions from forecast formations, preserving histories."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel_primitives import assert_unique

POLICY = "exclude_reviewed_month_end_ended_issues"
CASE_FIELDS = ["permno", "asof_month", "date", "nameendt", "dlstdt", "dlstcd"]


def normalize_cases(frame):
    result = frame[CASE_FIELDS].copy()
    result["asof_month"] = pd.PeriodIndex(result.asof_month, freq="M").astype(str)
    for field in ["date", "nameendt", "dlstdt"]:
        result[field] = pd.to_datetime(result[field])
    result["dlstcd"] = pd.to_numeric(result.dlstcd, errors="raise").astype(float)
    assert_unique(result, ["permno", "asof_month"], "formation-policy records")
    return result.sort_values(["permno", "asof_month"]).reset_index(drop=True)


def reviewed_keep_mask(formation, reviewed_cases, market_dates):
    """Match only the explicitly reviewed rows, using dates/status rather than Y.

    The reviewed episode ended on the last trading day, including the three
    historical stopped-trading/lost-source code-160 episodes. An old quote or
    active code alone cannot exclude another row. Unexpected cases still fail
    the independent final audit rather than extending this policy silently.
    """
    source, cases = normalize_cases(formation), normalize_cases(reviewed_cases)
    keys = ["permno", "asof_month"]
    matched = source.merge(cases[keys], on=keys, how="inner", validate="one_to_one").sort_values(keys).reset_index(drop=True)
    if len(matched) != len(cases):
        raise ValueError("A reviewed formation case is missing from its original market snapshot.")
    if not matched.equals(cases):
        # PERMNO numeric widths can differ between Arrow metadata and fixtures.
        try:
            pd.testing.assert_frame_equal(matched, cases, check_dtype=False)
        except AssertionError as error:
            raise ValueError("Reviewed formation dates/status differ from their original market snapshot.") from error
    last = pd.to_datetime(cases.asof_month.map(market_dates))
    recognized = (cases.dlstcd.eq(160) | cases.dlstcd.between(200, 599)) & cases.dlstcd.mod(1).eq(0)
    valid = last.notna() & cases.dlstdt.eq(last) & cases.nameendt.eq(last) & cases.date.le(last) & recognized
    if not valid.all():
        raise ValueError("Only the reviewed last-trading-day ended-issue episodes are authorized by this policy.")
    original_keys = pd.MultiIndex.from_arrays([formation.permno, pd.PeriodIndex(formation.asof_month, freq="M").astype(str)])
    excluded_keys = pd.MultiIndex.from_frame(cases[keys])
    return ~original_keys.isin(excluded_keys)


def filter_reviewed_formations(formation, reviewed_cases, market_dates):
    """Create a new in-memory formation cross section before peers and ranks.

    The caller retains the complete original market/return cache. Industry
    momentum must be recomputed here since the cached version used the old
    formation cross section. Own-stock lag histories are left intact.
    """
    keep = reviewed_keep_mask(formation, reviewed_cases, market_dates)
    retained = formation.loc[keep].copy().reset_index(drop=True)
    retained["asof_month"] = pd.PeriodIndex(retained.asof_month, freq="M").astype(str)
    sector = retained.sic2.where(retained.sic2.between(1, 99))
    retained["indmom"] = retained.mom12m.groupby([retained.asof_month, sector], observed=True).transform("mean")
    excluded = normalize_cases(formation.loc[~keep])
    excluded["target_month"] = (pd.PeriodIndex(excluded.asof_month, freq="M")+1).astype(str)
    excluded["reason"] = POLICY
    return retained, excluded


def require_formation_approval(choices, parent_identity, audit_filename):
    decision = choices.get("formation_eligibility", {})
    if (decision.get("status") != "approved" or decision.get("policy") != POLICY
            or decision.get("parent_panel_identity") != parent_identity
            or decision.get("reviewed_audit_filename") != audit_filename):
        raise ValueError("The exact reviewed formation policy is awaiting user confirmation; no data changed.")
    return decision
