"""Historical CCM and statement availability joins; never backfill future reports."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel_primitives import assert_unique


def effective_links(stock_months, links):
    """Resolve LC/LU and P/C links at each information month end.

    Prefer a researched LC link to LU, then primary P to C. Equally preferred
    links to different firms are an error, not an arbitrary first-row choice.
    """
    base = stock_months[["permno", "asof_month"]].copy().reset_index(drop=True)
    base["asof_month"] = pd.PeriodIndex(base.asof_month, freq="M").astype(str)
    assert_unique(base, ["permno", "asof_month"], "CCM formation")
    eligible = links.loc[links.linktype.isin(["LC", "LU"]) & links.linkprim.isin(["P", "C"])
                         & links.lpermno.notna()].copy()
    eligible = eligible.rename(columns={"lpermno": "permno"})
    eligible["linkdt"] = pd.to_datetime(eligible.linkdt).fillna(pd.Timestamp("1900-01-01"))
    eligible["linkenddt"] = pd.to_datetime(eligible.linkenddt).fillna(pd.Timestamp("2262-04-11"))
    eligible["_priority"] = eligible.linktype.map({"LC": 0, "LU": 2}) + eligible.linkprim.map({"P": 0, "C": 1})
    candidates = base.merge(eligible[["permno", "gvkey", "linkdt", "linkenddt", "_priority"]], on="permno")
    dates = pd.PeriodIndex(candidates.asof_month, freq="M").to_timestamp("M")
    candidates = candidates.loc[(candidates.linkdt <= dates) & (dates <= candidates.linkenddt)]
    keys = ["permno", "asof_month"]
    if not candidates.empty:
        best = candidates.groupby(keys, observed=True)._priority.transform("min")
        candidates = candidates.loc[candidates._priority.eq(best), [*keys, "gvkey"]].drop_duplicates()
        if candidates.duplicated(keys).any():
            raise ValueError("Ambiguous equally preferred effective CCM links.")
    return base.merge(candidates[[*keys, "gvkey"]], on=keys, how="left", validate="one_to_one")


def attach_statements(stock_months, mapped, statements, columns, prefix, max_age_months):
    """Use the newest fiscal period available by t, retaining unmapped securities.

    availability is computed before this operation. A delayed older filing must
    never overwrite a newer already-public fiscal period. The maximum-age rule
    is explicit in months since fiscal period end, not since download time.
    """
    if max_age_months < 1 or not prefix:
        raise ValueError("Explicit prefix and positive fiscal-age limit required.")
    keys = ["permno", "asof_month"]
    base = stock_months[keys].copy().reset_index(drop=True)
    base["asof_month"] = pd.PeriodIndex(base.asof_month, freq="M").astype(str)
    assert_unique(base, keys, "statement formation")
    left = base.merge(mapped, on=keys, how="left", validate="one_to_one")
    left["_formation"] = pd.PeriodIndex(left.asof_month, freq="M").to_timestamp("M")
    right = statements[["gvkey", "datadate", "available_month", *columns]].copy()
    right["datadate"] = pd.to_datetime(right.datadate)
    right["_available"] = pd.PeriodIndex(right.available_month, freq="M").to_timestamp("M")
    if right[["gvkey", "datadate", "_available"]].isna().any().any():
        raise ValueError("Missing statement identity/fiscal/availability date.")
    if (right._available < right.datadate).any():
        raise ValueError("Statement cannot be available before its fiscal period ends.")
    right = right.sort_values(["gvkey", "_available", "datadate"])
    newest = right.groupby("gvkey", observed=True).datadate.cummax()
    right = right.loc[right.datadate.eq(newest)].drop_duplicates(["gvkey", "_available"], keep="last")
    names = {"datadate": f"{prefix}_datadate", "_available": f"{prefix}_available"}
    right = right.rename(columns=names)
    left = left.loc[left.gvkey.notna()]
    expected = [*columns, *names.values()]
    if left.empty or right.empty:
        return pd.DataFrame(np.nan, index=base.index, columns=expected)
    # Key-type normalization is identifiers only, not value or currency coercion.
    left["gvkey"], right["gvkey"] = left.gvkey.astype(str), right.gvkey.astype(str)
    joined = pd.merge_asof(
        left.sort_values("_formation"), right.drop(columns="available_month").sort_values(names["_available"]),
        left_on="_formation", right_on=names["_available"], by="gvkey", direction="backward")
    fiscal = pd.PeriodIndex(joined[names["datadate"]], freq="M")
    formation = pd.PeriodIndex(joined._formation, freq="M")
    age = np.full(len(joined), np.nan)
    known = ~fiscal.isna()
    age[known] = formation.asi8[known]-fiscal.asi8[known]
    stale = fiscal.isna() | (age > max_age_months)
    joined.loc[stale, columns] = np.nan
    return base.merge(joined[[*keys, *expected]], on=keys, how="left", validate="one_to_one")[expected]


def industry_adjustments(panel):
    """Available-firm peer means/medians, counting a firm's share classes once.

    The largest traded share class supplies a firm's point-in-time industry.
    Missing inputs stay missing; score comparisons never treat NaN as zero.
    """
    result = panel.copy()
    group_keys = ["asof_month", "sic2"]
    valid = result.gvkey.notna() & result.sic2.between(1, 99)
    firms = (result.loc[valid].sort_values("market_equity", ascending=False)
             .drop_duplicates(["asof_month", "gvkey"]))
    peer = firms.groupby(group_keys, observed=True)
    pairs = {"bm": "bm_ia", "cfp": "cfp_ia", "_chato": "chatoia", "hire": "chempia",
             "_chpm": "chpmia", "_pchcapx": "pchcapx_ia", "_market_equity_fiscal": "mve_ia", "_tb": "tb"}
    means = peer[list(pairs)].mean().rename(columns={name: f"_peer_{name}" for name in pairs})
    result = result.merge(means, on=group_keys, how="left", validate="many_to_one")
    for source, output in pairs.items():
        result[output] = result[source]-result[f"_peer_{source}"]
    # Concentration uses nonnegative available sales; no missing company gets a zero sale.
    sales = firms.sale.where(firms.sale >= 0)
    industry_sales = sales.groupby([firms[k] for k in group_keys], observed=True).transform("sum")
    share_squared = (sales/industry_sales.replace(0, np.nan))**2
    herf = share_squared.groupby([firms[k] for k in group_keys], observed=True).sum(min_count=1).rename("herf")
    result = result.merge(herf, on=group_keys, how="left", validate="many_to_one")
    score_specs = [("_ms_roa", True), ("_ms_cfroa", True), ("_ms_xrd", True),
                   ("_ms_capx", True), ("_ms_xad", True), ("roavol", False), ("_ms_sgrvol", False)]
    medians = peer[[name for name, _ in score_specs]].median().rename(columns=lambda c: f"_median_{c}")
    result = result.merge(medians, on=group_keys, how="left", validate="many_to_one")
    pieces = [result._ms_cfo_exceeds_ni]
    for name, higher in score_specs:
        reference = result[f"_median_{name}"]
        compare = result[name].gt(reference) if higher else result[name].lt(reference)
        pieces.append(compare.astype(float).where(result[name].notna() & reference.notna()))
    score = pd.concat(pieces, axis=1)
    result["ms"] = score.sum(axis=1).where(score.notna().all(axis=1))
    return result
