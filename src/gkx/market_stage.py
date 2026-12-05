"""Bounded yearly build of all 20 CRSP characteristics, before imputation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .artifacts import ArtifactStore, file_sha256
from .characteristic_schema import MONTHLY
from .market_features import daily_features, monthly_features, weekly_market_features, weekly_returns
from .panel_primitives import assert_unique, monthly_base


def build_market(store, output_root, first_year=1957, last_year=2024, progress=print):
    if first_year < 1953 or last_year < first_year:
        raise ValueError("At least 1950-52 must be available as historical warm-up.")
    first_history = first_year-4
    # An additional year supplies market lags before the three-year window.
    if first_history < 1950:
        first_history = 1950
    inputs = []
    for name in ["monthly", "daily", "names", "delist"]:
        begin = max(1950, first_history-1) if name == "daily" else first_history
        years = [None] if name == "names" else range(begin, last_year+1)
        for year in years:
            record = store.receipt(name, year)
            inputs.append({key: record[key] for key in ["path", "query_sha256", "rows", "file_bytes"]})
    source_dir = Path(__file__).parent
    identity = {"stage": "20_market_characteristics", "version": 1,
                "first_year": first_year, "last_year": last_year, "inputs": inputs,
                "code": {name: file_sha256(source_dir / name) for name in
                         ["market_stage.py", "market_features.py", "panel_primitives.py"]},
                "weekly_calendar": "W-SAT; complete weeks only", "weekly_market": "mean raw CRSP weekly stock returns",
                "weekly_window": "formation month minus 35 through formation month end",
                "price_delay_r2": "unadjusted; direct least-squares fallback for unstable prefix moments",
                "daily_min_observations": 15, "min_regression_weeks": 52}
    cache = ArtifactStore(output_root, identity)
    names = store.read("names")
    delist = store.read("delist", first_history, last_year)
    # First stage: stream one daily year, retaining only monthly/weekly summaries.
    for year in range(first_history, last_year+1):
        daily_name, weekly_name = f"daily/{year}", f"weekly/{year}"
        daily_done, weekly_done = cache.completed(daily_name), cache.completed(weekly_name)
        if daily_done is not None and weekly_done is not None:
            progress(f"Reused daily/weekly market summaries: {year}")
            continue
        daily = store.read("daily", year, year)
        if daily_done is None:
            cache.write(daily_name, daily_features(daily))
        if weekly_done is None:
            parts = [daily[["permno", "date", "ret"]]]
            if year > 1950:
                previous = store.read("daily", year-1, year-1, ["permno", "date", "ret"])
                parts.insert(0, previous.loc[pd.to_datetime(previous.date) >= pd.Timestamp(year, 1, 1)-pd.Timedelta(days=6)])
            cache.write(weekly_name, weekly_returns(pd.concat(parts, ignore_index=True), end_year=year))
        progress(f"Built daily/weekly market summaries: {year}")
    # Second stage: four years of small monthly/weekly frames, not daily history.
    for year in range(first_year, last_year+1):
        output_name = f"characteristics/{year}"
        if cache.completed(output_name) is not None:
            progress(f"Reused 20 market characteristics: {year}")
            continue
        raw = store.read("monthly", year-3, year)
        base = monthly_features(monthly_base(raw, names, delist))
        base = base.loc[base.asof_month.dt.year.eq(year)].copy()
        base["asof_month"] = base.asof_month.astype(str)
        daily = cache.read(f"daily/{year}")
        weekly = pd.concat([cache.read(f"weekly/{y}") for y in range(year-4, year+1) if y >= first_history], ignore_index=True)
        regressions = weekly_market_features(weekly, base[["permno", "asof_month"]])
        keys = ["permno", "asof_month"]
        base = base.merge(daily[[*keys, *sorted(MONTHLY.intersection(daily.columns))]], on=keys,
                          how="left", validate="one_to_one")
        base = base.merge(regressions, on=keys, how="left", validate="one_to_one")
        assert_unique(base, keys, "market stage")
        if not MONTHLY.issubset(base.columns):
            raise ValueError(f"Missing market formulas: {sorted(MONTHLY.difference(base.columns))}")
        cache.write(output_name, base)
        progress(f"Built 20 market characteristics: {year}; {len(base):,} stock-months")
    return cache
