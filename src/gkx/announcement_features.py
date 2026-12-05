"""Announcement-window returns/volume from observed trading days and effective CCM."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel_primitives import assert_unique


def announcement_features(quarterly, links, daily, trading_days, min_normal_days=15):
    """Three-day return sum and abnormal volume against trading days [-30,-10].

    Nontrading-day RDQ maps to the next trading day. The complete [-1,+1]
    window must be observed before these signals become available. This date is
    separate from the availability of the firm's accounting statement itself.
    """
    if not 1 <= min_normal_days <= 21:
        raise ValueError("Normal-window minimum must be between 1 and 21.")
    events = quarterly[["gvkey", "datadate", "rdq"]].dropna().drop_duplicates().copy()
    events["datadate"], events["rdq"] = pd.to_datetime(events.datadate), pd.to_datetime(events.rdq)
    eligible = links.loc[links.linktype.isin(["LC", "LU"]) & links.linkprim.isin(["P", "C"])
                         & links.lpermno.notna()].copy()
    eligible["linkdt"] = pd.to_datetime(eligible.linkdt).fillna(pd.Timestamp("1900-01-01"))
    eligible["linkenddt"] = pd.to_datetime(eligible.linkenddt).fillna(pd.Timestamp("2262-04-11"))
    events = events.merge(eligible, on="gvkey", how="inner")
    events = events.loc[(events.linkdt <= events.rdq) & (events.rdq <= events.linkenddt)]
    events = events.rename(columns={"lpermno": "permno"})
    events = events[["permno", "gvkey", "datadate", "rdq"]].drop_duplicates()
    assert_unique(events, ["permno", "gvkey", "datadate"], "announcement mapping")
    dates = pd.DatetimeIndex(pd.to_datetime(trading_days)).sort_values().unique()
    observations = daily[["permno", "date", "ret", "vol"]].copy()
    observations["date"] = pd.to_datetime(observations.date)
    assert_unique(observations, ["permno", "date"], "announcement daily source")
    groups = {stock: group.set_index("date").sort_index() for stock, group in observations.groupby("permno", observed=True)}
    rows = []
    for report in events.itertuples(index=False):
        day = dates.searchsorted(report.rdq)
        if day < 30 or day+1 >= len(dates) or report.permno not in groups:
            continue
        source = groups[report.permno]
        window = source.reindex(dates[day-1:day+2])
        normal = source.vol.reindex(dates[day-30:day-9])
        ordinary = normal.mean()
        aeavol, ear = np.nan, np.nan
        if normal.count() >= min_normal_days and ordinary > 0 and window.vol.notna().all():
            aeavol = float(window.vol.mean()/ordinary-1)
        if window.ret.notna().all():
            ear = float(window.ret.sum())
        rows.append({"permno": report.permno, "gvkey": report.gvkey,
                     "datadate": report.datadate, "event_known": dates[day+1],
                     "ear": ear, "aeavol": aeavol})
    return pd.DataFrame(rows, columns=["permno", "gvkey", "datadate", "event_known", "ear", "aeavol"])
