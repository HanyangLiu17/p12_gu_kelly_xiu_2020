"""Auditable A panel operations: historical membership, returns, and information lags."""

from __future__ import annotations

import numpy as np
import pandas as pd


def assert_unique(frame, keys, description):
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate {description} keys: {keys}.")


def monthly_base(monthly, names, delist):
    """Historical NYSE/AMEX/NASDAQ universe, including non-10/11 share codes.

    The source must be legacy CRSP SIZ. Use observed delisting returns once;
    flag missing delisting returns instead of imposing an undocumented haircut.
    Keep missing-return rows for characteristic coverage/ranking; drop missing
    outcomes only when defining the common supervised sample later.
    """
    frame = monthly.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["asof_month"] = frame.date.dt.to_period("M")
    assert_unique(frame, ["permno", "asof_month"], "monthly stock")
    history = names[["permno", "namedt", "nameendt", "exchcd", "shrcd", "siccd"]].copy()
    history["namedt"] = pd.to_datetime(history.namedt)
    history["nameendt"] = pd.to_datetime(history.nameendt)
    if history[["permno", "namedt", "nameendt"]].isna().any().any():
        raise ValueError("Historical name interval dates/identifiers must be nonmissing.")
    joined = frame.merge(history, on="permno", how="inner", validate="many_to_many")
    joined = joined.loc[(joined.date >= joined.namedt) & (joined.date <= joined.nameendt)]
    assert_unique(joined, ["permno", "asof_month"], "historical stock-month name match")
    joined = joined.loc[joined.exchcd.isin([1, 2, 3])].copy()
    events = delist[["permno", "dlstdt", "dlret", "dlstcd"]].copy()
    events["asof_month"] = pd.to_datetime(events.dlstdt).dt.to_period("M")
    assert_unique(events, ["permno", "asof_month"], "delisting event month")
    joined = joined.merge(events, on=["permno", "asof_month"], how="left", validate="one_to_one")
    raw_return = pd.to_numeric(joined["ret"], errors="raise")
    dlret = pd.to_numeric(joined["dlret"], errors="raise")
    finite_raw, finite_delist = raw_return.notna(), dlret.notna()
    if (raw_return[finite_raw] < -1).any() or (dlret[finite_delist] < -1).any():
        raise ValueError("A simple total return below -100% indicates invalid CRSP return decoding.")
    if np.isinf(raw_return).any() or np.isinf(dlret).any():
        raise ValueError("Infinite raw returns.")
    joined["ret_siz"] = raw_return
    joined["ret_total"] = raw_return
    both = finite_raw & finite_delist
    joined.loc[both, "ret_total"] = (1 + raw_return[both]) * (1 + dlret[both]) - 1
    joined.loc[~finite_raw & finite_delist, "ret_total"] = dlret[~finite_raw & finite_delist]
    joined["delisting_return_missing"] = joined.dlstdt.notna() & ~finite_delist
    # CRSP legacy shares outstanding are in thousands; preserve dollar units.
    joined["market_equity"] = joined.prc.abs() * joined.shrout * 1000
    if joined.market_equity.dropna().lt(0).any():
        raise ValueError("Negative shares outstanding/market equity.")
    joined["sic2"] = np.floor(pd.to_numeric(joined.siccd, errors="coerce") / 100).astype("Int64")
    return joined.sort_values(["permno", "asof_month"]).reset_index(drop=True)


def calendar_lag(frame, column, months):
    """Exact calendar lookup: a missing month never becomes the previous observed row."""
    if not isinstance(months, (int, np.integer)) or months < 0:
        raise ValueError("months must be a nonnegative integer.")
    periods = pd.PeriodIndex(frame["asof_month"], freq="M")
    key = pd.MultiIndex.from_arrays([frame.permno, periods], names=["permno", "asof_month"])
    if key.has_duplicates or periods.hasnans or frame.permno.isna().any():
        raise ValueError("Calendar lag requires unique nonmissing stock/month keys.")
    requested = pd.MultiIndex.from_arrays([frame.permno, periods - months], names=key.names)
    values = pd.Series(frame[column].to_numpy(), index=key).reindex(requested).to_numpy()
    return pd.Series(values, index=frame.index, name=f"{column}_lag{months}")


def momentum(frame, first_lag, last_lag, column="ret_total"):
    """Compound inclusive calendar lag range relative to the information month."""
    if not 0 <= first_lag <= last_lag:
        raise ValueError("Invalid momentum lag range.")
    compounded = np.ones(len(frame))
    for lag in range(first_lag, last_lag + 1):
        compounded *= 1 + calendar_lag(frame, column, lag).to_numpy(dtype=float)
    return pd.Series(compounded - 1, index=frame.index)


def statement_available_month(datadate, frequency, release_date=None):
    """At least 6 calendar months for annual and 4 for quarterly statements.

    A known later quarterly release date takes precedence. These lags do not
    convert a current Compustat snapshot into historical unrevised vintages.
    """
    if frequency not in ("annual", "quarterly"):
        raise ValueError("frequency must be annual or quarterly.")
    fiscal = pd.PeriodIndex(pd.to_datetime(datadate), freq="M")
    if fiscal.hasnans:
        raise ValueError("Missing fiscal statement dates.")
    available = fiscal + (6 if frequency == "annual" else 4)
    if release_date is not None:
        release = pd.PeriodIndex(pd.to_datetime(release_date), freq="M")
        if len(release) != len(available):
            raise ValueError("Release/fiscal date lengths differ.")
        available = pd.PeriodIndex([
            max(a, r) if not pd.isna(r) else a for a, r in zip(available, release)
        ], freq="M")
    return available


def rank_characteristics(frame, columns):
    """Rank observed values by month into [-1,1], then median-fill rank missingness.

    Ties use average ranks; a singleton/constant cross section is neutral. If an
    entire characteristic-month is missing, use neutral zero and report that
    case separately in coverage diagnostics. This is an explicit preprocessing
    convention to record when comparing with other data versions.
    """
    assert_unique(frame, ["permno", "asof_month"], "rank sample")
    output = frame.copy()
    for column in columns:
        values = pd.to_numeric(output[column], errors="raise")
        if np.isinf(values).any():
            raise ValueError(f"Infinite characteristic: {column}.")
        groups = values.groupby(output.asof_month, observed=True)
        count, rank = groups.transform("count"), groups.rank(method="average")
        normalized = (2 * (rank - 1) / (count - 1).replace(0, np.nan) - 1)
        normalized.loc[(count == 1) & values.notna()] = 0
        normalized = normalized.fillna(normalized.groupby(output.asof_month, observed=True).transform("median"))
        output[column] = normalized.fillna(0.0)
    return output
