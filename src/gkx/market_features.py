"""Twenty GKX market characteristics, labeled at the end of the formation month.

Input returns are decimals, prices dollars, volumes shares, shares outstanding
thousands. ``market`` holds the CRSP equal-weighted daily return (``ewretd``).
The current month's close can predict only the *following* calendar month.
See Gu, Kelly & Xiu (2020), Appendix E, and Green, Hand & Zhang (2017).
"""

import numpy as np
import pandas as pd

from .features import FREQUENCIES


MARKET_CHARS = FREQUENCIES["monthly"]


def _monthly_history(stock):
    # Reindex one stock, not the entire permno × month Cartesian product.
    observed = stock.set_index("date").sort_index()
    observed.index = observed.index.to_period("M")
    p = observed.reindex(pd.period_range(observed.index[0], observed.index[-1], freq="M"))
    gross = 1 + p.ret.where(p.ret >= -1)
    log_gross = np.log(gross.mask(gross.eq(0), 1.0))
    bankrupt = gross.eq(0).where(gross.notna()).astype(float)

    def growth(last_lag, months):
        log_return = log_gross.shift(last_lag).rolling(months).sum()
        zeros = bankrupt.shift(last_lag).rolling(months).sum()
        return np.expm1(log_return).mask(zeros > 0, -1.0)

    f = pd.DataFrame(index=p.index)
    f["mvel1"] = p.market_cap
    f["mom1m"] = p.ret
    f["mom6m"] = growth(1, 5)
    f["mom12m"] = growth(1, 11)
    f["mom36m"] = growth(12, 24)
    f["chmom"] = growth(0, 6) - growth(6, 6)
    dollars = (p.volume * p.price.abs()).shift(1)
    f["dolvol"] = np.log(dollars.where(dollars > 0))
    f["turn"] = p.volume.rolling(3).mean() / (p.shares.where(p.shares > 0) * 1000)
    f = f.loc[observed.index].copy()
    f.insert(0, "permno", stock.permno.iloc[0])
    f["date"] = f.index.to_timestamp("M")
    f["sic2"] = observed.sic2.to_numpy()
    return f.reset_index(drop=True)


def _daily_aggregates(daily):
    volume = daily.volume.where(daily.volume >= 0)
    dollars = (daily.price.abs() * volume).where(lambda x: x > 0)
    turnover = volume / (daily.shares.where(daily.shares > 0) * 1000)
    mid = (daily.ask + daily.bid) / 2
    spread = (daily.ask - daily.bid) / mid.where((daily.bid > 0) & (daily.ask >= daily.bid))
    d = pd.DataFrame(
        {
            "permno": daily.permno,
            "date": daily.date.dt.to_period("M").dt.to_timestamp("M"),
            "ret": daily.ret,
            "spread": spread,
            "ill": daily.ret.abs() / dollars,
            "log_dollars": np.log(dollars),
            "turnover": turnover,
            "zero": volume.eq(0).where(volume.notna()),
        }
    )
    m = d.groupby(["permno", "date"], sort=False).agg(
        baspread=("spread", "mean"),
        ill=("ill", "mean"),
        maxret=("ret", "max"),
        retvol=("ret", "std"),
        std_dolvol=("log_dollars", "std"),
        std_turn=("turnover", "std"),
        zero_days=("zero", "sum"),
        valid_days=("zero", "count"),
        sum_turnover=("turnover", "sum"),
    )
    liquid = m.sum_turnover.where(m.sum_turnover > 0)
    m["zerotrade"] = (m.zero_days + 1 / (480000 * liquid)) * 21 / m.valid_days.where(m.valid_days > 0)
    return m.drop(columns=["zero_days", "valid_days", "sum_turnover"]).reset_index()


def _weekly_regressions(daily, market, formation):
    """Use completed Friday-ending weeks in the last 36 calendar months.

    Prefix sums of X'X, X'y and y'y avoid refitting every overlapping weekly
    observation independently. Compute restricted and unrestricted R² over the
    same complete-case weeks. An unidentified fit stays missing.
    """

    def weekly_returns(frame, column, keys):
        week = frame.date.dt.to_period("W-FRI").dt.end_time.dt.normalize()
        gross = (1 + frame[column]).where(frame[column] >= -1)
        return gross.groupby([frame[k] for k in keys] + [week.rename("week")]).prod(min_count=1) - 1

    mw = weekly_returns(market, "mkt_ret", []).asfreq("W-FRI")
    regressors = pd.concat([mw.shift(lag).rename(f"m{lag}") for lag in range(5)], axis=1)
    sw = weekly_returns(daily, "ret", ["permno"]).rename("stock").reset_index()
    weekly = sw.join(regressors, on="week").dropna().sort_values(["permno", "week"])
    calendar = {pid: group.date.sort_values().to_numpy() for pid, group in formation.groupby("permno")}
    results = []
    for pid, group in weekly.groupby("permno", sort=False):
        if pid not in calendar or len(group) < 52:
            continue
        weeks = group.week.to_numpy()
        ends = pd.DatetimeIndex(calendar[pid])
        left = weeks.searchsorted((ends - pd.DateOffset(months=36)).to_numpy(), side="right")
        right = weeks.searchsorted(ends.to_numpy(), side="right")
        valid = right - left >= 52
        if not valid.any():
            continue
        ends, left, right = ends[valid], left[valid], right[valid]
        x = np.column_stack([np.ones(len(group)), group[regressors.columns], group.stock])
        products = x[:, :, None] * x[:, None, :]
        prefix = np.concatenate([np.zeros((1, 7, 7)), products.cumsum(axis=0)])
        cross = prefix[right] - prefix[left]
        n = cross[:, 0, 0]
        tss = cross[:, -1, -1] - cross[:, 0, -1] ** 2 / n

        def fit(k):
            gram = cross[:, :k, :k]
            usable = np.linalg.matrix_rank(gram, hermitian=True) == k
            coefficients = np.full((len(n), k), np.nan)
            xy = cross[:, :k, -1]
            if usable.any():
                coefficients[usable] = np.linalg.solve(gram[usable], xy[usable, :, None])[:, :, 0]
            sse = np.maximum(cross[:, -1, -1] - np.sum(xy * coefficients, axis=1), 0)
            adj_r2 = 1 - (sse / (n - k)) / np.where(tss > 0, tss / (n - 1), np.nan)
            return coefficients, sse, adj_r2

        restricted, _, r2_restricted = fit(2)
        _, sse_full, r2_full = fit(6)
        beta = restricted[:, 1]
        results.append(
            pd.DataFrame(
                {
                    "permno": pid,
                    "date": ends,
                    "beta": beta,
                    "betasq": beta**2,
                    "idiovol": np.sqrt(sse_full / (n - 1)),
                    "pricedelay": 1 - r2_restricted / np.where(r2_full > 0, r2_full, np.nan),
                }
            )
        )
    if results:
        return pd.concat(results, ignore_index=True)
    return formation.iloc[:0].assign(beta=np.nan, betasq=np.nan, idiovol=np.nan, pricedelay=np.nan)


def market_features(stocks, daily, market):
    """Return one row per observed monthly PERMNO and formation month-end.

    Use split & dividend adjusted total returns, unranked point-in-time SIC2,
    CRSP high/ask and low/bid fields for the spread proxy, and outstanding
    shares *as known at formation*. Preserve unavailable history as NaN for the
    downstream pre-imputation coverage audit. Include at least three years of
    warm-up. Process all securities together when calculating industry momentum.
    """
    stocks = stocks.assign(date=pd.to_datetime(stocks.date).dt.to_period("M").dt.to_timestamp("M"))
    daily = daily.assign(date=pd.to_datetime(daily.date).dt.normalize())
    market = market.assign(date=pd.to_datetime(market.date).dt.normalize())
    for dataset, key in [(stocks, ["permno", "date"]), (daily, ["permno", "date"]), (market, ["date"])]:
        if dataset.duplicated(key).any():
            raise ValueError(f"duplicate observations on {key}")
    if stocks.empty:
        return pd.DataFrame(columns=["permno", "date", *MARKET_CHARS])
    monthly = pd.concat(
        [_monthly_history(g) for _, g in stocks.groupby("permno", sort=False)], ignore_index=True
    )
    industry = monthly.groupby(["date", "sic2"]).mom12m
    count = industry.transform("count") - monthly.mom12m.notna().astype(int)
    monthly["indmom"] = (industry.transform("sum") - monthly.mom12m.fillna(0)) / count.where(count > 0)
    keys = ["permno", "date"]
    monthly = monthly.merge(_daily_aggregates(daily), on=keys, how="left", validate="1:1")
    weekly = _weekly_regressions(daily, market, monthly[keys])
    monthly = monthly.merge(weekly, on=keys, how="left", validate="1:1")
    return monthly[[*keys, *MARKET_CHARS]].replace([np.inf, -np.inf], np.nan)
