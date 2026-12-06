"""Aggregate date/name context for flagged formations; no eligibility decisions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel_primitives import assert_unique


def date_and_name_context(cases, market_dates, names):
    """Describe all saved cases without using following returns to select stocks.

    A name record covering the final trading day does not establish that an
    issue remained tradable after its same-day merger/delisting. In particular,
    report endpoints equal to that day separately from intervals extending past
    it. These counts diagnose the audit; they do not waive it or filter a panel.
    """
    assert_unique(cases, ["permno", "asof_month"], "saved formation-review cases")
    f = cases.reset_index(drop=True).copy()
    f["_case"] = np.arange(len(f))
    f["asof_month"] = pd.PeriodIndex(f.asof_month, freq="M").astype(str)
    f["_market_end"] = pd.to_datetime(f.asof_month.map(market_dates))
    if f._market_end.isna().any():
        raise ValueError("A flagged case has no final trading date in the market calendar.")
    f["_calendar_end"] = pd.PeriodIndex(f.asof_month, freq="M").to_timestamp("M")
    event = pd.to_datetime(f.dlstdt)
    end = pd.to_datetime(f.nameendt)

    def relation(values):
        return pd.Series(np.select([values.isna(), values.lt(f._market_end), values.eq(f._market_end)],
                                   ["missing", "before_last_trading_day", "on_last_trading_day"],
                                   default="after_last_trading_day"), index=f.index)

    event_relation, name_relation = relation(event), relation(end)
    codes = pd.to_numeric(f.dlstcd, errors="raise")
    family = pd.Series(np.select([codes.between(200, 299), codes.between(300, 399),
                                 codes.between(400, 499), codes.between(500, 599), codes.eq(160)],
                                ["merger", "exchange_of_security", "liquidation", "dropped_from_exchange", "lost_source_160"],
                                default="other_or_missing"), index=f.index)
    context = names[["permno", "namedt", "nameendt", "exchcd"]].copy()
    context["namedt"] = pd.to_datetime(context.namedt)
    context["nameendt"] = pd.to_datetime(context.nameendt)
    joined = f[["_case", "permno", "_market_end", "_calendar_end"]].merge(context, on="permno", how="left")
    at_end = joined.loc[joined.namedt.le(joined._market_end) & joined.nameendt.ge(joined._market_end)].copy()
    matches = at_end.groupby("_case").size().reindex(f._case, fill_value=0)
    labels = pd.Series("no_name_interval_at_last_trading_day", index=f._case)
    labels.loc[matches.gt(1)] = "multiple_name_intervals_require_review"
    single = at_end.loc[at_end._case.isin(matches.index[matches.eq(1)])].set_index("_case")
    listed = single.exchcd.isin([1, 2, 3])
    labels.loc[single.index[~listed]] = "name_interval_on_other_exchange"
    labels.loc[single.index[listed & single.nameendt.eq(single._market_end)]] = "listed_name_interval_ends_on_last_trading_day"
    labels.loc[single.index[listed & single.nameendt.gt(single._market_end)]] = "listed_name_interval_extends_past_last_trading_day"
    later = joined.namedt.gt(joined._market_end) & joined.namedt.le(joined._calendar_end)
    next_name_in_same_month = int(joined.loc[later, "_case"].nunique())
    targets = (pd.PeriodIndex(f.asof_month, freq="M")+1).astype(str)
    period = pd.Series(np.select([targets <= "1974-12", targets <= "1986-12", targets <= "2016-12"],
                                 ["initial_training", "initial_validation", "original_test"], default="sample_update"), index=f.index)
    counts = pd.DataFrame({"event_family": family, "event_date": event_relation}).value_counts(sort=False)
    return {"case_count": len(f), "event_date_vs_last_trading_day": event_relation.value_counts().to_dict(),
            "saved_name_end_vs_last_trading_day": name_relation.value_counts().to_dict(),
            "full_name_history_context": labels.value_counts().to_dict(),
            "later_name_interval_begins_within_same_calendar_month": next_name_in_same_month,
            "event_family": family.value_counts().to_dict(), "target_period": period.value_counts().to_dict(),
            "event_family_by_date": [{"family": key[0], "date_relation": key[1], "stock_months": int(value)}
                                     for key, value in counts.items()],
            "eligibility_policy_applied": False, "future_return_used_for_eligibility": False}
