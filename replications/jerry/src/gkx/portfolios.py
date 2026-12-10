"""Monthly portfolio returns. All input and output returns are decimals."""

import numpy as np
import pandas as pd


MODELS = ("OLS", "OLS-3", "PLS", "PCR", "ENet", "GLM", "RF", "GBRT", "NN1", "NN2", "NN3", "NN4", "NN5")
ROBUST = {"OLS", "OLS-3", "ENet", "GLM", "GBRT"}
# First/second/third values follow the display order in Table 5. These are
# portfolio identifiers; the repeated neutral labels need distinct identifiers.
SORTS = {
    "bm": ("value", "growth", "neutral"),
    "inv": ("conservative", "aggressive", "neutral"),
    "op": ("robust", "weak", "neutral"),
    "mom": ("up", "down", "medium"),
}
FACTORS = ("S&P 500", "SMB", "HML", "RMW", "CMA", "UMD")
PORTFOLIOS = list(FACTORS) + [
    f"{field}/{size} {label}"
    for field, labels in SORTS.items()
    for size in ("Big", "Small")
    for label in labels
]


def decile_returns(predictions):
    """Return monthly decile/spread series and total traded dollars at transitions between adjacent months.

    Market caps are observed at formation. Identical forecasts break on
    permanent security ID. The tenth decile and first decile each have unit
    gross exposure before subtraction. Include exits when computing turnover.
    """
    rows, trades = [], []
    for model, part in predictions.groupby("model", observed=True, sort=False):
        last = {}
        for date, group in part.groupby("date", sort=True):
            ordered = group.sort_values(["prediction", "permno"]).set_index("permno")
            if ordered.index.has_duplicates:
                raise ValueError(f"Duplicate security in {model}, {date}")
            known = ordered[["prediction", "market_cap"]]
            if not np.isfinite(known).all().all() or (known.market_cap <= 0).any():
                raise ValueError(f"Incomplete formation inputs for {model}, {date}")
            n_stocks = len(ordered)
            buckets = np.arange(n_stocks) * 10 // n_stocks
            month = pd.Timestamp(date).to_period("M").ordinal
            for weighting in ("VW", "EW"):
                prior = last.get(weighting)
                adjacent = prior is not None and prior[0] == month - 1
                if n_stocks < 10:
                    rows.extend((date, model, weighting, d, np.nan, np.nan) for d in range(1, 12))
                    if adjacent:
                        trades.append((date, model, weighting, np.nan))
                    last[weighting] = month, None
                    continue
                capital = ordered.market_cap.values if weighting == "VW" else np.ones(n_stocks)
                weights = capital / np.bincount(buckets, weights=capital)[buckets]
                pred = np.bincount(buckets, weights=weights * ordered.prediction)
                # A missing held return propagates to its own decile only;
                # unobserved future returns never enter the formation sort.
                realized = ordered.excess_return.to_numpy(dtype=float, na_value=np.nan)
                real = np.bincount(buckets, weights=weights * realized)
                for bucket, (forecast, realized) in enumerate(zip(pred, real), 1):
                    rows.append((date, model, weighting, bucket, forecast, realized))
                rows.append((date, model, weighting, 11, pred[-1] - pred[0], real[-1] - real[0]))
                tail = (buckets == 9) | (buckets == 0)
                signed = weights[tail] * np.where(buckets[tail] == 9, 1.0, -1.0)
                target = pd.Series(signed, index=ordered.index[tail])
                if adjacent:
                    turnover = (
                        target.subtract(prior[1], fill_value=0).abs().sum()
                        if prior[1] is not None
                        else np.nan
                    )
                    trades.append((date, model, weighting, turnover))
                returns = ordered.ret.to_numpy(dtype=float, na_value=np.nan)[tail]
                denominator = 1 + signed @ returns
                drift = (
                    target * (1 + returns) / denominator
                    if np.isfinite(denominator) and denominator > 0
                    else None
                )
                last[weighting] = month, drift
    return (
        pd.DataFrame(rows, columns=["date", "model", "weighting", "decile", "predicted", "realized"]),
        pd.DataFrame(trades, columns=["date", "model", "weighting", "turnover"]),
    )


def _assign(frame, field):
    """Independent NYSE size median and NYSE 30/70 characteristic breakpoints."""
    signal = frame["sort_" + field]
    valid = np.isfinite(signal)
    if field == "bm":
        valid &= signal > 0
    nyse = (frame.exchcd == 1) & (frame.market_cap > 0)
    loc = pd.Series(index=frame.index, dtype="object")
    if not (nyse & valid).any():
        return loc
    lo, hi = signal[nyse & valid].quantile([0.30, 0.70])
    low, high = (0, 1) if field == "inv" else (1, 0)
    labels = np.asarray(SORTS[field])
    category = np.where(signal <= lo, low, np.where(signal > hi, high, 2))
    size = np.where(frame.market_cap <= frame.market_cap[nyse].median(), "Small ", "Big ")
    loc.loc[valid] = np.char.add(size[valid], labels[category[valid]])
    return loc


def fixed_portfolio_returns(panel, predictions):
    """Bottom-up predicted and realized excess returns using identical holdings.

    June classifications apply July–June in return time. Momentum is
    reclassified every month. The S&P sleeve uses dated index membership.
    Missing constituent outcomes invalidate that sleeve's month; preknown
    weights are never renormalized on realized data. SMB uses the FF5
    convention (average size spreads across B/M, OP, investment sorts).
    """
    needed = [
        "date",
        "target_date",
        "permno",
        "market_cap",
        "excess_return",
        "sp500",
        "exchcd",
        "sort_bm",
        "sort_inv",
        "sort_op",
        "sort_mom",
    ]
    if "excess_return" in panel:
        base = panel[needed].copy()
    elif {"ret", "rf"} <= set(panel):
        base = panel.assign(excess_return=panel.ret - panel.rf)[needed].copy()
    else:
        # Older exhibit inputs keep realized returns in the separate forecast file.
        outcomes = predictions[["date", "permno", "excess_return"]].drop_duplicates()
        outcomes = outcomes.rename(columns={"date": "target_date"})
        base = panel[[k for k in needed if k != "excess_return"]].merge(
            outcomes, on=["target_date", "permno"], how="left", validate="1:1"
        )
    base["date"] = pd.to_datetime(base.date)
    base["target_date"] = pd.to_datetime(base.target_date)
    june = base.loc[base.date.dt.month == 6]
    annual = {}
    for date, month in june.groupby("date", sort=False):
        month = month.set_index("permno")
        annual[date.year] = pd.DataFrame(
            {field: _assign(month, field) for field in ("bm", "inv", "op")}
        )
    observed = predictions.pivot(index=["date", "permno"], columns="model", values="prediction")
    models = observed.columns
    available = set(observed.index.get_level_values("date"))
    if not available:
        raise ValueError("No forecast months for fixed-weight portfolios")
    outputs = []
    totals, counts = np.zeros(len(PORTFOLIOS)), np.zeros(len(PORTFOLIOS), dtype=int)
    for date, month in base.loc[base.target_date.le(max(available))].groupby("target_date", sort=True):
        month = month.set_index("permno")
        formation = pd.Timestamp(month.date.iloc[0])
        sort_year = formation.year - int(formation.month < 6)
        chosen = annual.get(sort_year, pd.DataFrame(columns=["bm", "inv", "op"])).reindex(month.index)
        chosen["mom"] = _assign(month, "mom")
        w = pd.DataFrame(index=month.index, columns=PORTFOLIOS, dtype=float)
        cap = month.market_cap.where(month.market_cap > 0)

        def cap_weights(mask):
            group = cap.where(mask, 0.0)
            total = group.sum()
            return group / total if total > 0 else np.nan

        w["S&P 500"] = cap_weights(month.sp500.eq(True))
        size_spreads = []
        for field, labels in SORTS.items():
            for size in ("Big", "Small"):
                for label in labels:
                    bucket = f"{size} {label}"
                    w[f"{field}/{bucket}"] = cap_weights(chosen[field].eq(bucket))
            side_a = [f"{field}/{s} {labels[0]}" for s in ("Big", "Small")]
            side_b = [f"{field}/{s} {labels[1]}" for s in ("Big", "Small")]
            factor = {"bm": "HML", "inv": "CMA", "op": "RMW", "mom": "UMD"}[field]
            w[factor] = w[side_a].mean(axis=1, skipna=False) - w[side_b].mean(axis=1, skipna=False)
            if field != "mom":
                small = [f"{field}/Small {label}" for label in labels]
                big = [f"{field}/Big {label}" for label in labels]
                size_spreads.append(
                    w[small].mean(axis=1, skipna=False) - w[big].mean(axis=1, skipna=False)
                )
        w["SMB"] = sum(size_spreads) / 3
        actual = month.excess_return.to_numpy(dtype=float, na_value=np.nan)[:, None]
        y = (
            np.column_stack((observed.loc[date].reindex(w.index).to_numpy(dtype=float), actual))
            if date in available else actual
        )
        weights = w.to_numpy().T
        aggregates = weights @ np.where(np.isfinite(y), y, 0.0)
        missing = (weights != 0).astype(float) @ (~np.isfinite(y)).astype(float) > 0
        aggregates[missing] = np.nan
        prior = np.divide(totals, counts, out=np.full(len(counts), np.nan), where=counts > 0)
        realized = aggregates[:, -1]
        valid = np.isfinite(realized)
        totals[valid] += realized[valid]
        counts[valid] += 1
        if date not in available:
            continue
        by_port = pd.DataFrame(aggregates[:, :-1], index=PORTFOLIOS, columns=models)
        tidy = (
            by_port.rename_axis(index="portfolio", columns="model")
            .reset_index()
            .melt("portfolio", var_name="model", value_name="predicted")
        )
        tidy["realized"] = tidy.portfolio.map(dict(zip(PORTFOLIOS, aggregates[:, -1])))
        tidy["prior_mean"] = tidy.portfolio.map(dict(zip(PORTFOLIOS, prior)))
        tidy["date"] = date
        outputs.append(tidy)
    if not outputs:
        raise ValueError("No shared realized months for fixed-weight portfolios")
    return pd.concat(outputs, ignore_index=True)
