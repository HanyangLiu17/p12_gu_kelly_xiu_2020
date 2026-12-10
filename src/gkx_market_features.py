"""Monthly CRSP characteristics for the Gu–Kelly–Xiu feature panel."""

import logging
import multiprocessing
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

logger = logging.getLogger(__name__)

_DAILY_FEATURES = (
    "baspread",
    "beta",
    "betasq",
    "idiovol",
    "ill",
    "maxret",
    "pricedelay",
    "retvol",
    "std_dolvol",
    "std_turn",
    "zerotrade",
)


def _ratio(numerator, denominator):
    return numerator / denominator.where(denominator.ne(0))


def _log_positive(values):
    return np.log(values.where(values.gt(0)))


def _monthly_features(stocks):
    grouped = stocks.groupby("permno", sort=False)
    months = stocks.date.dt.year * 12 + stocks.date.dt.month
    histories = [stocks.ret.where(stocks.ret.ge(-1))]
    for lag in range(1, 36):
        exact_month = months - months.groupby(stocks.permno).shift(lag) == lag
        lagged = grouped.ret.shift(lag)
        histories.append(lagged.where(exact_month & lagged.ge(-1)))
    returns = pd.concat(histories, axis=1, ignore_index=True)

    def compound(first, last):
        return (1 + returns.iloc[:, first : last + 1]).prod(axis=1, skipna=False) - 1

    data = pd.DataFrame(
        {
            "mom1m": returns[0],
            "mom6m": compound(1, 5),
            "mom12m": compound(1, 11),
            "mom36m": compound(12, 35),
            "chmom": compound(0, 5) - compound(6, 11),
            "mvel1": stocks.market_cap,
            "dolvol": np.nan,
            "turn": np.nan,
        }
    )
    peer_sic2 = stocks.sic2.where(stocks.sic2.gt(0))
    if "exchcd" in stocks and "market_cap" in stocks:
        eligible = stocks.exchcd.isin((1, 2, 3)) & stocks.market_cap.gt(0)
        if "is_active" in stocks:
            eligible &= stocks.is_active.eq(True)
        if "securitytype" in stocks:
            eligible &= stocks.securitytype.eq("EQTY")
        eligible_mom = data.mom12m.where(eligible)
    else:
        eligible_mom = data.mom12m
    data["indmom"] = eligible_mom.groupby([stocks.date, peer_sic2]).transform("mean")
    if {"price", "volume"}.issubset(stocks):
        prev_month = months - months.groupby(stocks.permno).shift() == 1
        value = stocks.price.abs() * stocks.volume
        data["dolvol"] = _log_positive(
            value.groupby(stocks.permno).shift().where(prev_month)
        )
    if {"volume", "shares"}.issubset(stocks):
        volume = pd.concat(
            [
                stocks.volume,
                grouped.volume.shift().where(
                    months - months.groupby(stocks.permno).shift() == 1
                ),
                grouped.volume.shift(2).where(
                    months - months.groupby(stocks.permno).shift(2) == 2
                ),
            ],
            axis=1,
        )
        data["turn"] = _ratio(volume.mean(axis=1, skipna=False), stocks.shares)
    return data


def _daily_observations(daily):
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily.date).dt.normalize()
    if (
        daily[["permno", "date"]].isna().any().any()
        or daily.duplicated(["permno", "date"]).any()
    ):
        raise ValueError(
            "CRSP daily history must have unique, nonmissing permno–date keys"
        )
    for name in ("high", "low", "bid", "ask", "volume", "shares", "price", "ret"):
        if name not in daily:
            daily[name] = np.nan
    return daily.sort_values(["permno", "date"], ignore_index=True)


def _daily_features(daily):
    dollars = daily.price.abs() * daily.volume
    turnover = _ratio(daily.volume, daily.shares)
    # Match legacy CRSP ASKHI/BIDLO (used by GHZ baspread): prefer intraday
    # trade high/low when valid, falling back to closing ask/bid on quote-only
    # records or legacy snapshots without high/low columns.
    hl_valid = daily.high.ge(daily.low) & daily.low.gt(0)
    ba_valid = daily.ask.ge(daily.bid) & daily.bid.gt(0)
    if "dlyprcflg" in daily:
        use_hl = hl_valid & daily.dlyprcflg.ne("BA")
    else:
        use_hl = hl_valid
    upper = daily.high.where(use_hl, daily.ask.where(ba_valid))
    lower = daily.low.where(use_hl, daily.bid.where(ba_valid))
    spreads = _ratio(upper - lower, (upper + lower) / 2)
    monthly = daily.assign(
        date=daily.date.dt.to_period("M").dt.to_timestamp("M"),
        spread=spreads.where(upper.ge(lower) & lower.gt(0)),
        log_dollar_volume=_log_positive(dollars),
        daily_turn=turnover,
        amihud=_ratio(daily.ret.abs(), dollars),
        no_trade=daily.volume.eq(0).where(daily.volume.notna()),
    ).groupby(["permno", "date"])
    data = monthly.agg(
        baspread=("spread", "mean"),
        maxret=("ret", "max"),
        retvol=("ret", "std"),
        std_dolvol=("log_dollar_volume", "std"),
        std_turn=("daily_turn", "std"),
        ill=("amihud", "mean"),
        zero_days=("no_trade", "sum"),
        days=("no_trade", "count"),
        monthly_turn=("daily_turn", "sum"),
    )
    # Liu (2006) normalizes the zero-volume count to a 21-session month.
    inverse_turnover = 1 / data.monthly_turn.where(data.monthly_turn.gt(0)) / 480_000
    data["zerotrade"] = (
        (data.zero_days + inverse_turnover.fillna(0))
        * 21
        / data.days.where(data.days.gt(0))
    )
    return data.drop(columns=["zero_days", "days", "monthly_turn"])


def _weekly_dates(dates):
    """Map trading sessions to Saturday-ended weeks used by the linked data code."""
    return dates.dt.to_period("W-SAT").dt.end_time.dt.normalize()


def _weekly_compound(values, groups):
    gross = (1 + values.where(values.ge(-1))).groupby(groups).prod(min_count=1)
    return gross - 1


def _adjusted_r2(sst, sse, size, num_slopes):
    return 1 - sse * (size - 1) / (sst * (size - num_slopes - 1))


def _rolling_cross_products(values, begins, ends):
    """Sum and center the cross products of complete weeks in each rolling window."""
    present = np.isfinite(values).all(axis=1)
    clean = np.where(present[:, None], values, 0.0)
    rows, cols = np.triu_indices(values.shape[1])
    moments = np.column_stack((present, clean, clean[:, rows] * clean[:, cols]))
    prefix = np.vstack((np.zeros(moments.shape[1]), moments.cumsum(axis=0)))
    totals = prefix[ends] - prefix[begins]
    size = totals[:, 0]
    means = totals[:, 1 : 1 + values.shape[1]]
    centered = totals[:, 1 + values.shape[1] :] - (
        means[:, rows] * means[:, cols] / np.maximum(size, 1)[:, None]
    )
    matrix = np.empty((len(size), values.shape[1], values.shape[1]))
    matrix[:, rows, cols] = centered
    matrix[:, cols, rows] = centered
    return size, matrix


def _rolling_weekly_estimates(values, begins, ends):
    """Compute simple betas and five-slope regressions from rolling cross products."""
    simple_size, simple = _rolling_cross_products(values[:, :2], begins, ends)
    beta = np.full(len(begins), np.nan)
    valid = (simple_size >= 52) & (simple[:, 1, 1] > 0)
    beta[valid] = simple[valid, 0, 1] / simple[valid, 1, 1]

    full_size, full = _rolling_cross_products(values, begins, ends)
    sst = full[:, 0, 0]
    eligible = (full_size >= 52) & (sst > 0) & (full[:, 1, 1] > 0)
    source_indexes = np.flatnonzero(eligible)
    cross = full[eligible, 1:, 0]
    covariance = full[eligible, 1:, 1:]
    sse = np.empty(len(source_indexes))
    stable = np.linalg.cond(covariance) < 1e8
    if stable.any():
        coefficients = np.linalg.solve(covariance[stable], cross[stable, :, None])[
            :, :, 0
        ]
        sse[stable] = sst[eligible][stable] - (cross[stable] * coefficients).sum(axis=1)
    # Center the original observations for nearly singular designs, which can lose
    # precision when forming the covariance from products.
    for output_index in np.flatnonzero(~stable):
        source_index = source_indexes[output_index]
        window = values[begins[source_index] : ends[source_index]]
        window = window[np.isfinite(window).all(axis=1)]
        centered = window - window.mean(axis=0)
        y, x = centered[:, 0], centered[:, 1:]
        fit = np.linalg.lstsq(x, y, rcond=None)[0]
        sse[output_index] = np.square(y - x @ fit).sum()

    sse = np.maximum(sse, 0)
    restricted = sst[eligible] - np.square(cross[:, 0]) / covariance[:, 0, 0]
    r2_base = _adjusted_r2(sst[eligible], restricted, full_size[eligible], 1)
    r2_full = _adjusted_r2(sst[eligible], sse, full_size[eligible], 5)
    delay = np.full(len(begins), np.nan)
    delay[eligible] = 1 - np.divide(
        r2_base, r2_full, out=np.full(len(r2_full), np.nan), where=r2_full > 0
    )
    volatility = np.full(len(begins), np.nan)
    volatility[eligible] = np.sqrt(sse / (full_size[eligible] - 1))
    return np.column_stack((beta, beta * beta, volatility, delay))


def _weekly_regressions(stocks, daily, market):
    """Estimate 36-month weekly regressions with a minimum of 52 observations."""
    date = pd.to_datetime(market.date).dt.normalize()
    if date.isna().any() or date.duplicated().any():
        raise ValueError("Daily market returns must have unique, nonmissing dates")
    daily = daily.assign(week=_weekly_dates(daily.date))
    weekly = (
        _weekly_compound(daily.ret, [daily.permno, daily.week])
        .rename("stock_ret")
        .reset_index()
    )
    market_return = _weekly_compound(
        market.market_ret, _weekly_dates(date)
    ).sort_index()
    full_week_index = pd.date_range(
        market_return.index.min(), market_return.index.max(), freq="W-SAT"
    )
    market_return = market_return.reindex(full_week_index)
    market_lags = pd.concat([market_return.shift(k) for k in range(5)], axis=1)
    market_lags.columns = ["current", "lag1", "lag2", "lag3", "lag4"]
    weekly = weekly.merge(
        market_lags, left_on="week", right_index=True, validate="many_to_one"
    )
    result = np.full((len(stocks), 4), np.nan)
    daily_indexes = weekly.groupby("permno", sort=False).indices
    stock_indexes = stocks.groupby("permno", sort=False).indices
    week_dates = weekly.week.to_numpy()
    values = weekly[["stock_ret", *market_lags.columns]].to_numpy()
    start_dates = (stocks.date - pd.offsets.MonthEnd(36)).to_numpy()
    end_dates = stocks.date.to_numpy()
    for permno, monthly_positions in stock_indexes.items():
        weekly_positions = daily_indexes.get(permno)
        if weekly_positions is None or len(weekly_positions) < 52:
            continue
        dates = week_dates[weekly_positions]
        begins = np.searchsorted(dates, start_dates[monthly_positions], side="right")
        ends = np.searchsorted(dates, end_dates[monthly_positions], side="right")
        result[monthly_positions] = _rolling_weekly_estimates(
            values[weekly_positions], begins, ends
        )
    return pd.DataFrame(
        result, index=stocks.index, columns=["beta", "betasq", "idiovol", "pricedelay"]
    )


def read_daily_window(source, start, end, columns, *, permnos=None):
    """Read one calendar window from a DataFrame or date-typed Parquet source."""
    if isinstance(source, pd.DataFrame):
        dates = pd.to_datetime(source.date)
        included = dates.between(start, end)
        if permnos is not None:
            included &= source.permno.isin(permnos)
        available_columns = [name for name in columns if name in source.columns]
        return source.loc[included, available_columns].copy()

    dataset = ds.dataset(source, format="parquet")
    dtype = dataset.schema.field("date").type
    if not (pa.types.is_date(dtype) or pa.types.is_timestamp(dtype)):
        raise ValueError("Daily Parquet observations require a date or timestamp field")
    first = pa.scalar(pd.Timestamp(start).to_pydatetime(), type=dtype)
    last = pa.scalar(pd.Timestamp(end).to_pydatetime(), type=dtype)
    select = (ds.field("date") >= first) & (ds.field("date") <= last)
    if permnos is not None:
        select &= ds.field("permno").isin(permnos)
    available_columns = [name for name in columns if name in dataset.schema.names]
    return dataset.to_table(columns=available_columns, filter=select).to_pandas(
        date_as_object=False
    )


def terminal_month_returns(missing, daily, market):
    """Compound consecutive CIZ session returns through an observed terminal record."""
    trading_dates = pd.DatetimeIndex(pd.to_datetime(market.date)).sort_values().unique()
    sessions = pd.Series(np.arange(len(trading_dates)), index=trading_dates)
    month_first = sessions.groupby(trading_dates.to_period("M")).min()
    keys = ["permno", "target_date"]
    recovered = []
    for year, requests in missing.groupby(missing.target_date.dt.year):
        window = read_daily_window(
            daily,
            pd.Timestamp(year, 1, 1),
            pd.Timestamp(year, 12, 31),
            ["permno", "date", "price", "ret", "volume", "shares"],
            permnos=requests.permno.unique().tolist(),
        )
        dates = pd.to_datetime(window.date)
        window["target_date"] = dates.dt.to_period("M").dt.to_timestamp("M")
        window["session"] = dates.map(sessions)
        window["gross"] = (1 + window.ret).where(
            np.isfinite(window.ret) & window.ret.ge(-1)
        )
        rows = window.merge(requests[keys], on=keys, validate="m:1").sort_values(
            ["permno", "target_date", "date"]
        )
        if rows.duplicated(["permno", "date"]).any():
            raise ValueError(
                "Daily delisting returns require unique stock and session keys"
            )
        if rows.empty:
            continue
        tail = rows.drop_duplicates(keys, keep="last").set_index(keys)
        coverage = rows.groupby(keys).agg(
            gross=("gross", "prod"),
            count=("date", "size"),
            observed=("gross", "count"),
            first=("session", "min"),
            last=("session", "max"),
            trading_sessions=("session", "count"),
        )
        coverage["price"] = tail["price"]
        # CRSP CIZ dsf_v2 terminal delisting records set dlyprc=0 for cash-out/worthless
        # delistings and dlyvol=NULL, shrout=NULL on post-trading delisting return rows
        # (e.g., mergers and OTC bankruptcy quotes).
        terminal = coverage.price.eq(0)
        if {"volume", "shares"}.issubset(tail.columns):
            terminal = terminal | (tail["volume"].isna() & tail["shares"].isna())
        coverage = coverage.assign(terminal=terminal).reset_index()
        first = coverage.target_date.dt.to_period("M").map(month_first)
        complete = (
            coverage.terminal
            & coverage["count"].eq(coverage.observed)
            & coverage["count"].eq(coverage.trading_sessions)
            & coverage["count"].eq(coverage["last"] - coverage["first"] + 1)
            & coverage["first"].eq(first)
        )
        matches = coverage.loc[complete, keys].assign(
            daily_terminal_return=coverage.loc[complete, "gross"].sub(1)
        )
        recovered.append(matches)
    if not recovered:
        return pd.DataFrame(columns=[*keys, "daily_terminal_return"])
    return pd.concat(recovered, ignore_index=True)


def _market_year(item, *, daily, market, cache):
    year, group = item
    columns = (
        "permno",
        "date",
        "ret",
        "price",
        "volume",
        "shares",
        "high",
        "low",
        "bid",
        "ask",
        "dlyprcflg",
    )
    start, end = group.date.min(), group.date.max()
    cached = cache / f"{start:%Y%m}-{end:%Y%m}.parquet" if cache is not None else None
    if cached is not None and cached.is_file():
        result = pd.read_parquet(cached)
        if group.index.equals(result.index):
            return year, result

    window_start = start - pd.DateOffset(years=3, weeks=6)
    history = read_daily_window(daily, window_start, end, columns)
    if history.empty:
        return year, pd.DataFrame(index=group.index)
    history = _daily_observations(history)
    target_period = history.date.ge(start.replace(day=1))
    monthly = _daily_features(history.loc[target_period])
    period = group.join(monthly, on=["permno", "date"]).drop(columns=["permno", "date"])
    if market is not None and not market.empty:
        market_dates = pd.to_datetime(market.date)
        market_window = market.loc[market_dates.between(window_start, end)]
        if not market_window.empty:
            period = period.join(_weekly_regressions(group, history, market_window))
    if cached is not None:
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            path = Path(tmp) / cached.name
            period.to_parquet(path)
            path.replace(cached)
    return year, period


def _attach_daily_features(
    stocks, daily, market, *, first_formation, last_formation, cache, jobs
):
    """Compute daily-derived signals with bounded calendar windows."""
    keep = stocks.date.between(first_formation, last_formation)
    groups = stocks.loc[keep, ["permno", "date"]].groupby(stocks.date.dt.year)
    worker = partial(_market_year, daily=daily, market=market, cache=cache)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    if jobs > 1 and not isinstance(daily, pd.DataFrame):
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as workers:
            periods = _collect_market_years(workers.map(worker, groups))
    else:
        periods = _collect_market_years(map(worker, groups))
    return pd.concat(periods) if periods else pd.DataFrame(index=stocks.index)


def _collect_market_years(results):
    periods = []
    for year, frame in results:
        logger.info(
            "Daily market characteristics complete for %d (%d stock-months)",
            year,
            len(frame),
        )
        periods.append(frame)
    return periods


def market_features(
    stocks, *, daily=None, market=None, first=None, last=None, cache=None, jobs=1
):
    """Return up to 20 market characteristics using formation-date observations."""
    result = _monthly_features(stocks)
    if daily is not None:
        start = stocks.date.min() if first is None else first
        end = stocks.date.max() if last is None else last
        result = result.join(
            _attach_daily_features(
                stocks,
                daily,
                market,
                first_formation=start,
                last_formation=end,
                cache=cache,
                jobs=jobs,
            )
        )
    return result.reindex(
        columns=[
            *result.columns,
            *(name for name in _DAILY_FEATURES if name not in result),
        ]
    )
