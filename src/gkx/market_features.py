"""Monthly, daily, and weekly-market characteristic calculations from CRSP SIZ.

All output dates identify information months, before the next month's return.
Complete Saturday-ended weeks prevent a month-end feature from using trading
days in the following month. Method choices belong in the data-build manifest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .panel_primitives import assert_unique, calendar_lag, momentum


def monthly_features(base):
    f = base.copy()
    f["mvel1"] = f.market_equity
    f["mom1m"] = f.ret_total
    f["mom6m"], f["mom12m"], f["mom36m"] = momentum(f, 1, 5), momentum(f, 1, 11), momentum(f, 12, 35)
    f["chmom"] = momentum(f, 0, 5) - momentum(f, 6, 11)
    dollar_volume = calendar_lag(f, "prc", 1).abs() * calendar_lag(f, "vol", 1) * 100
    f["dolvol"] = np.log(dollar_volume.where(dollar_volume > 0))
    # Legacy monthly vol is hundreds of shares; shrout is thousands of shares.
    volumes = pd.concat([calendar_lag(f, "vol", k) for k in [0, 1, 2]], axis=1)
    f["turn"] = (volumes.mean(axis=1) * 100 / (f.shrout * 1000)).where(volumes.notna().all(axis=1) & (f.shrout > 0))
    sector = f.sic2.where(f.sic2.between(1, 99))
    f["indmom"] = f.mom12m.groupby([f.asof_month, sector], observed=True).transform("mean")
    return f


def daily_features(daily, min_days=15):
    """Monthly daily-return/liquidity aggregates, with explicit coverage thresholds.

    baspread uses the legacy high/low quote proxy from the linked data code.
    std_turn uses shares/shares. zerotrade preserves the reference's legacy
    vol/shrout scale inside its 480000 correction, so the correction is not
    inadvertently multiplied by 1000 during a unit conversion.
    """
    f = daily.copy()
    f["date"] = pd.to_datetime(f.date)
    assert_unique(f, ["permno", "date"], "daily return")
    if min_days < 2:
        raise ValueError("At least two observations are needed for volatility.")
    f["asof_month"] = f.date.dt.to_period("M").astype(str)
    valid_dollars = (f.prc.abs() * f.vol).where((f.prc.abs() > 0) & (f.vol > 0))
    f["_log_dollar_volume"] = np.log(valid_dollars)
    f["_ill"] = (f.ret.abs() / valid_dollars)
    f["_daily_turn"] = (f.vol / (f.shrout*1000)).where((f.vol >= 0) & (f.shrout > 0))
    f["_legacy_turn"] = f._daily_turn * 1000
    f["_spread"] = ((f.askhi-f.bidlo)/((f.askhi+f.bidlo)/2)).where(
        (f.askhi >= f.bidlo) & (f.bidlo > 0))
    f["_zero"] = f.vol.eq(0).astype(int)
    g = f.groupby(["permno", "asof_month"], observed=True)
    result = g.agg(maxret=("ret", "max"), retvol=("ret", "std"),
                   baspread=("_spread", "mean"), std_dolvol=("_log_dollar_volume", "std"),
                   std_turn=("_daily_turn", "std"), ill=("_ill", "mean"),
                   zero_days=("_zero", "sum"), trading_days=("date", "size"),
                   return_days=("ret", "count"), legacy_turn=("_legacy_turn", "sum"))
    result["zerotrade"] = (result.zero_days + 1/result.legacy_turn.replace(0, np.nan)/480000) * 21/result.trading_days
    return_columns = ["maxret", "retvol"]
    liquidity_columns = ["baspread", "std_dolvol", "std_turn", "ill", "zerotrade"]
    result.loc[result.return_days < min_days, return_columns] = np.nan
    result.loc[result.trading_days < min_days, liquidity_columns] = np.nan
    return result.reset_index().replace([np.inf, -np.inf], np.nan)


def weekly_returns(daily, end_year=None):
    """Compound daily simple returns, keeping -100% returns and missingness.

    To build one year's complete weeks, include the last six calendar days of
    the previous year, then pass end_year to exclude partial cross-year weeks.
    """
    f = daily[["permno", "date", "ret"]].copy()
    f["date"] = pd.to_datetime(f.date)
    assert_unique(f, ["permno", "date"], "weekly aggregation source")
    if (f.ret.dropna() < -1).any() or np.isinf(f.ret).any():
        raise ValueError("Invalid daily simple returns.")
    f["week_end"] = f.date.dt.to_period("W-SAT").dt.end_time.dt.normalize()
    f["_gross"] = 1 + f.ret
    grouped = f.groupby(["permno", "week_end"], observed=True)["_gross"]
    result = (grouped.prod(min_count=1)-1).rename("weekly_return").reset_index()
    if end_year is not None:
        result = result.loc[result.week_end.dt.year.eq(end_year)]
    return result.sort_values(["permno", "week_end"]).reset_index(drop=True)


def _regression(x, y, adjusted):
    design = np.column_stack([np.ones(len(y)), x])
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < design.shape[1] or len(y) <= design.shape[1]:
        return None
    residual = y-design@beta
    denominator = float(((y-y.mean())**2).sum())
    r2 = 1-float(residual@residual)/denominator if denominator > 0 else np.nan
    if adjusted and np.isfinite(r2):
        r2 = 1-(1-r2)*(len(y)-1)/(len(y)-design.shape[1])
    return beta, residual, r2


def weekly_market_features_reference(weekly, stock_months, min_weeks=52, adjusted_price_delay=False):
    """Three-year weekly CAPM beta, lagged-market idiovol, and price delay.

    Market returns are the cross-sectional equal-weight mean of raw CRSP stock
    weekly returns. Market lags use the common weekly calendar, not the previous
    observed row for a stock. Price delay defaults to the original R2 definition;
    the linked GHZ-derived SAS uses adjusted R2, selectable explicitly here.
    """
    if min_weeks < 8:
        raise ValueError("Too few weekly observations for the six-parameter regression.")
    f = weekly.copy()
    f["week_end"] = pd.to_datetime(f.week_end)
    assert_unique(f, ["permno", "week_end"], "weekly stock")
    market = f.groupby("week_end").weekly_return.mean().sort_index()
    market = market.reindex(pd.date_range(market.index.min(), market.index.max(), freq="W-SAT"))
    market_frame = pd.DataFrame({f"m{k}": market.shift(k) for k in range(5)})
    f = f.merge(market_frame, left_on="week_end", right_index=True, validate="many_to_one")
    requested = stock_months[["permno", "asof_month"]].copy()
    requested["asof_month"] = pd.PeriodIndex(requested.asof_month, freq="M").astype(str)
    assert_unique(requested, ["permno", "asof_month"], "weekly characteristic request")
    groups = {key: group.sort_values("week_end") for key, group in f.groupby("permno", observed=True)}
    results = []
    for stock, months in requested.groupby("permno", observed=True):
        history = groups.get(stock)
        for month in months.asof_month:
            row = {"permno": stock, "asof_month": month, "beta": np.nan, "betasq": np.nan,
                   "idiovol": np.nan, "pricedelay": np.nan, "weekly_observations": 0}
            if history is not None:
                period = pd.Period(month, freq="M")
                start = (period-35).start_time
                end = period.end_time
                window = history.loc[(history.week_end >= start) & (history.week_end <= end)].dropna(
                    subset=["weekly_return", "m0", "m1", "m2", "m3", "m4"])
                row["weekly_observations"] = len(window)
                if len(window) >= min_weeks:
                    x, y = window[[f"m{k}" for k in range(5)]].to_numpy(), window.weekly_return.to_numpy()
                    small = _regression(x[:, :1], y, adjusted_price_delay)
                    full = _regression(x, y, adjusted_price_delay)
                    if small is not None:
                        row["beta"], row["betasq"] = small[0][1], small[0][1]**2
                    if full is not None:
                        row["idiovol"] = float(np.std(full[1], ddof=1))
                        if small is not None and full[2] > 0:
                            row["pricedelay"] = 1-small[2]/full[2]
            results.append(row)
    return pd.DataFrame(results)


def weekly_market_features(weekly, stock_months, min_weeks=52, adjusted_price_delay=False):
    """Same dated regressions using per-stock prefix sufficient statistics.

    Adapted from the team's reviewed market_features._weekly_regressions at
    e2b1978d48ac1859ccf79903b5a8a407761dc6a6. Preserve this module's Saturday
    weeks, equal-weight weekly stock market, calendar window and R2 convention.
    Ill-conditioned windows fall back to direct least squares. The original
    direct implementation is retained as an independent numerical check.
    """
    if min_weeks < 8:
        raise ValueError("Too few weekly observations for the six-parameter regression.")
    f = weekly.copy()
    f["week_end"] = pd.to_datetime(f.week_end)
    assert_unique(f, ["permno", "week_end"], "weekly stock")
    requested = stock_months[["permno", "asof_month"]].copy().reset_index(drop=True)
    requested["asof_month"] = pd.PeriodIndex(requested.asof_month, freq="M").astype(str)
    assert_unique(requested, ["permno", "asof_month"], "weekly characteristic request")
    names = ["beta", "betasq", "idiovol", "pricedelay"]
    for name in names:
        requested[name] = np.nan
    requested["weekly_observations"] = 0
    if f.empty or requested.empty:
        return requested
    if np.isinf(f.weekly_return.to_numpy(dtype=float)).any():
        raise ValueError("Infinite weekly return.")
    market = f.groupby("week_end").weekly_return.mean().sort_index()
    market = market.reindex(pd.date_range(market.index.min(), market.index.max(), freq="W-SAT"))
    predictors = pd.DataFrame({f"m{k}": market.shift(k) for k in range(5)})
    f = f.merge(predictors, left_on="week_end", right_index=True, validate="many_to_one")
    f = f.dropna(subset=["weekly_return", *predictors.columns]).sort_values(["permno", "week_end"])
    groups = {key: group for key, group in f.groupby("permno", sort=False, observed=True)}
    for stock, months in requested.groupby("permno", sort=False, observed=True):
        group = groups.get(stock)
        if group is None or group.empty:
            continue
        periods = pd.PeriodIndex(months.asof_month, freq="M")
        weeks = group.week_end.to_numpy()
        left = weeks.searchsorted((periods-35).start_time.to_numpy(), side="left")
        right = weeks.searchsorted(periods.end_time.to_numpy(), side="right")
        counts = right-left
        requested.loc[months.index, "weekly_observations"] = counts
        good = counts >= min_weeks
        if not good.any():
            continue
        x = np.column_stack([np.ones(len(group)), group[list(predictors.columns)], group.weekly_return])
        products = x[:, :, None]*x[:, None, :]
        prefix = np.concatenate([np.zeros((1, 7, 7)), products.cumsum(axis=0)])
        cross = prefix[right[good]]-prefix[left[good]]
        n = counts[good].astype(float)
        tss = cross[:, -1, -1]-cross[:, 0, -1]**2/n
        indices = months.index[good]

        def fit(k):
            gram, xy = cross[:, :k, :k], cross[:, :k, -1]
            stable = np.linalg.cond(gram) < 1e10
            coef, sse, r2 = np.full((len(n), k), np.nan), np.full(len(n), np.nan), np.full(len(n), np.nan)
            if stable.any():
                coef[stable] = np.linalg.solve(gram[stable], xy[stable, :, None])[:, :, 0]
                sse[stable] = np.maximum(cross[stable, -1, -1]-(xy[stable]*coef[stable]).sum(axis=1), 0)
                fraction = sse[stable]/np.where(tss[stable] > 0, tss[stable], np.nan)
                r2[stable] = 1-fraction*((n[stable]-1)/(n[stable]-k) if adjusted_price_delay else 1)
            for position in np.flatnonzero(~stable):
                lo, hi = left[good][position], right[good][position]
                solved = _regression(x[lo:hi, 1:k], x[lo:hi, -1], adjusted_price_delay)
                if solved is not None:
                    coef[position], residual, r2[position] = solved
                    sse[position] = residual@residual
            return coef, sse, r2

        small, _, small_r2 = fit(2)
        _, full_sse, full_r2 = fit(6)
        requested.loc[indices, "beta"] = small[:, 1]
        requested.loc[indices, "betasq"] = small[:, 1]**2
        requested.loc[indices, "idiovol"] = np.sqrt(full_sse/(n-1))
        requested.loc[indices, "pricedelay"] = 1-small_r2/np.where(full_r2 > 0, full_r2, np.nan)
    return requested
