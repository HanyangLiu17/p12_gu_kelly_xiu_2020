"""Evaluate monthly GKX forecasts and construct the return portfolios."""

from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

matplotlib.use("Agg")
from matplotlib import pyplot as plt

MODEL_ORDER = (
    "OLS",
    "OLS-3",
    "PLS",
    "PCR",
    "ENet",
    "GLM",
    "RF",
    "GBRT",
    "NN1",
    "NN2",
    "NN3",
    "NN4",
    "NN5",
)
PLOT_MODELS = ("OLS-3", "PLS", "PCR", "ENet", "GLM", "RF", "GBRT", "NN4")
PREDICTION_COLUMNS = (
    "permno",
    "date",
    "target_date",
    "model",
    "prediction",
    "excess_return",
    "market_cap",
)
SORTS = {
    "value": ("sort_bm", ("growth", "neutral", "value")),
    "investment": ("sort_inv", ("conservative", "neutral", "aggressive")),
    "profitability": ("sort_op", ("weak", "neutral", "robust")),
    "momentum": ("sort_mom", ("down", "medium", "up")),
}
FACTORS = ("mktrf", "smb", "hml", "rmw", "cma", "mom")
# Coverage rule fixed before fitting historical forecasts. Apply it to each
# signed leg so well-observed longs cannot mask missing shorts (or vice versa).
MIN_LEG_WEIGHT_COVERAGE = 0.95
STOCK_FIELDS = (
    "market_cap",
    "ret",
    "excess_return",
    "nyse",
    "exchcd",
    "sp500",
    "sort_bm",
    "sort_op",
    "sort_inv",
    "sort_mom",
    "ff_eligible",
)


def _ordered_models(models):
    """Order standard GKX specifications before any extra models."""
    labels = list(dict.fromkeys(models))
    return [model for model in MODEL_ORDER if model in labels] + [
        model for model in labels if model not in MODEL_ORDER
    ]


def _validate_inputs(predictions, monthly):
    """Normalize dates and reject ambiguous forecasts and monthly observations."""
    missing = set(PREDICTION_COLUMNS).difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing forecast columns: {', '.join(sorted(missing))}")
    fields = tuple(dict.fromkeys((*PREDICTION_COLUMNS, *STOCK_FIELDS)))
    predictions = predictions.loc[
        :, [field for field in fields if field in predictions]
    ].copy()
    monthly = monthly.copy() if monthly is not None else pd.DataFrame()
    monthly = (
        monthly.rename(columns={"date": "target_date"})
        if "target_date" not in monthly
        else monthly
    )
    if monthly.empty and "target_date" not in monthly:
        monthly["target_date"] = pd.Series(dtype="datetime64[ns]")
    if "target_date" not in monthly:
        raise ValueError("Monthly inputs require date or target_date")
    for df, columns in (
        (predictions, ("date", "target_date")),
        (monthly, ("target_date",)),
    ):
        for col in columns:
            df[col] = pd.to_datetime(df[col]).dt.to_period("M").dt.to_timestamp("M")
    if predictions[["permno", "target_date", "date", "model"]].isna().any(axis=None):
        raise ValueError("Found missing forecast keys")
    if predictions.duplicated(["permno", "target_date", "model"]).any():
        raise ValueError("Found duplicate stock-month-model predictions")
    if (
        not predictions["date"]
        .add(pd.offsets.MonthEnd(1))
        .eq(predictions["target_date"])
        .all()
    ):
        raise ValueError("Stock return month must be the month after formation")
    if monthly["target_date"].isna().any() or monthly["target_date"].duplicated().any():
        raise ValueError("Monthly inputs must have one valid row per return month")
    numeric = ("prediction", "excess_return", "market_cap", "ret")
    for column in numeric:
        if column in predictions:
            predictions[column] = pd.to_numeric(predictions[column]).replace(
                [np.inf, -np.inf], np.nan
            )
    return predictions, monthly.set_index("target_date").sort_index()


def r2_oos(actual, prediction, benchmark=0.0):
    """Calculate pooled forecast R² in percentage points, using paired observations."""
    actual, prediction, benchmark = np.broadcast_arrays(
        np.asarray(actual, dtype=float),
        np.asarray(prediction, dtype=float),
        np.asarray(benchmark, dtype=float),
    )
    valid = np.isfinite(actual) & np.isfinite(prediction) & np.isfinite(benchmark)
    error = actual[valid] - prediction[valid]
    reference = actual[valid] - benchmark[valid]
    denominator = np.square(reference).sum()
    return (
        100 * (1 - np.square(error).sum() / denominator) if denominator > 0 else np.nan
    )


def stock_forecast_scores(predictions, stock_panel, size_count=1000):
    """Score pooled returns for the full panel and the contemporaneous size extremes."""
    if size_count < 1:
        raise ValueError("size_count must be positive")
    capitalization = stock_panel.loc[
        stock_panel.market_cap.gt(0) & np.isfinite(stock_panel.market_cap),
        ["date", "permno", "market_cap"],
    ].sort_values(["date", "market_cap", "permno"])
    by_month = capitalization.groupby("date", sort=False)
    selected = {
        "all": predictions,
        f"top_{size_count}": predictions.merge(
            by_month.tail(size_count)[["date", "permno"]],
            on=["date", "permno"],
            validate="m:1",
        ),
        f"bottom_{size_count}": predictions.merge(
            by_month.head(size_count)[["date", "permno"]],
            on=["date", "permno"],
            validate="m:1",
        ),
    }
    records = []
    for universe, scores in selected.items():
        for model in _ordered_models(predictions.model):
            sample = scores.loc[scores.model.eq(model)].dropna(
                subset=["prediction", "excess_return"]
            )
            records.append(
                {
                    "universe": universe,
                    "model": model,
                    "r2_oos_pct": r2_oos(sample.excess_return, sample.prediction),
                    "stock_months": len(sample),
                    "months": sample.target_date.nunique(),
                }
            )
    return pd.DataFrame(records)


def _monthly_hac(sample, lags):
    """Fit an intercept and Bartlett HAC standard error to a monthly series."""
    limit = min(lags, len(sample) - 1)
    fitted = sm.OLS(sample.to_numpy(), np.ones((len(sample), 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": limit}
    )
    return fitted.params[0], fitted.bse[0]


def forecast_comparisons(predictions, lags=3):
    """Compute GKX Eq. 20 on pairwise overlapping forecasts with stock-level loss."""
    models = _ordered_models(predictions.model)
    losses = predictions.assign(
        loss=(predictions.excess_return - predictions.prediction).pow(2)
    ).pivot(index=["target_date", "permno"], columns="model", values="loss")
    comparisons = 12 if len(models) >= 13 else max(len(models) - 1, 1)
    records = []
    for row_model, column_model in combinations(models, 2):
        monthly = (
            (losses[row_model] - losses[column_model])
            .groupby(level="target_date")
            .mean()
            .dropna()
        )
        if len(monthly) >= 2:
            calendar = pd.date_range(monthly.index.min(), monthly.index.max(), freq="ME")
            if len(calendar) == len(monthly):
                mean, se = _monthly_hac(monthly, lags)
            else:
                # Avoid compressing HAC lag distances across calendar gaps by
                # restricting to lag-0 when internal months are missing.
                mean, se = _monthly_hac(monthly, 0)
        else:
            mean, se = np.nan, np.nan
        statistic = mean / se if se > 0 else np.nan
        directional_pvalue = norm.sf(abs(statistic))
        pvalue = 2 * directional_pvalue
        records.append(
            {
                "row_model": row_model,
                "column_model": column_model,
                "dm": statistic,
                "p_value": pvalue,
                "one_sided_p_value": directional_pvalue,
                # Table 3 uses a one-sided Bonferroni critical value of 2.64
                # for twelve comparisons (the statistic sign names the winner).
                "adjusted_p_value": min(directional_pvalue * comparisons, 1.0),
                "months": len(monthly),
                "hac_lags": lags,
            }
        )
    return pd.DataFrame.from_records(
        records,
        columns=[
            "row_model",
            "column_model",
            "dm",
            "p_value",
            "one_sided_p_value",
            "adjusted_p_value",
            "months",
            "hac_lags",
        ],
    )


def _stock_panel(predictions, formation_panel):
    """Preserve the available-at-formation universe and the sorter metadata."""
    columns = ["date", "permno", *(col for col in STOCK_FIELDS if col in predictions)]
    stock_data = predictions[columns].drop_duplicates()
    if stock_data.duplicated(["date", "permno"]).any():
        raise ValueError("Stock attributes disagree across models")
    if formation_panel is None:
        return stock_data
    panel = formation_panel.loc[
        :, ["date", "permno", *(col for col in STOCK_FIELDS if col in formation_panel)]
    ].copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.to_period("M").dt.to_timestamp("M")
    panel = panel.set_index(["date", "permno"], verify_integrity=True)
    stock_data = stock_data.set_index(["date", "permno"])
    if not stock_data.index.difference(panel.index).empty:
        raise ValueError("Formation panel does not contain all forecast keys")
    for column in stock_data.columns.difference(panel.columns):
        panel[column] = stock_data[column]
    return panel.reset_index()


def _capital_weights(capitalization):
    """Value-weight the members of a single portfolio."""
    return capitalization / capitalization.sum()


def _observed_weights(weights, observed, min_leg_support=MIN_LEG_WEIGHT_COVERAGE):
    """Preserve ex-ante signed exposure within each adequately observed leg."""
    gross = np.abs(weights)
    total_gross = gross.sum()
    if total_gross == 0:
        return None, np.nan, np.nan
    if observed.all():
        return weights, 1.0, 1.0
    coverage = gross[observed].sum() / total_gross
    adjusted = np.zeros_like(weights)
    leg_coverages = []
    for active in (weights > 0, weights < 0):
        if active.any():
            total = gross[active].sum()
            kept = active & observed
            retained = gross[kept].sum()
            leg_fraction = retained / total
            leg_coverages.append(leg_fraction)
            if retained and leg_fraction >= min_leg_support - 1e-12:
                adjusted[kept] = weights[kept] * (total / retained)
    minimum = min(leg_coverages)
    return (
        adjusted if minimum and minimum >= min_leg_support - 1e-12 else None,
        coverage,
        minimum,
    )


def _paired_portfolio_returns(weights, prediction, actual):
    """Score a forecast and its outcome using identical covered holdings."""
    formation = weights @ prediction
    observed = np.isfinite(actual) & np.isfinite(prediction)
    adjusted, coverage, minimum = _observed_weights(weights, observed)
    if adjusted is None:
        return formation, np.nan, np.nan, coverage, minimum
    return (
        formation,
        adjusted[observed] @ prediction[observed],
        adjusted[observed] @ actual[observed],
        coverage,
        minimum,
    )


def _sort_memberships(stocks, signal):
    """Assign NYSE median size and NYSE 30/70 signal groups at formation."""
    cap_ok = stocks.market_cap.gt(0) & np.isfinite(stocks.market_cap)
    nyse_market = stocks.loc[cap_ok & stocks["_nyse"], "market_cap"]
    group = stocks.loc[cap_ok, ["permno", "market_cap", signal, "_nyse"]].copy()
    values = pd.to_numeric(group[signal], errors="coerce")
    group[signal] = values
    group = group.loc[np.isfinite(values)].copy()
    if signal == "sort_bm":
        group = group.loc[group[signal].gt(0)]
    nyse = group.loc[group["_nyse"], signal]
    if len(nyse) < 3:
        return pd.DataFrame(columns=["permno", "size", "bucket"])
    size_break = nyse_market.median()
    lower, upper = nyse.quantile([0.3, 0.7])
    if lower >= upper:
        return pd.DataFrame(columns=["permno", "size", "bucket"])
    group["size"] = np.where(group.market_cap.le(size_break), "small", "big")
    group["bucket"] = np.select(
        [group[signal].le(lower), group[signal].le(upper)], [0, 1], default=2
    )
    return group[["permno", "size", "bucket"]]


def _portfolio_legs(frame):
    """Return all populated combinations of size and characteristic groups."""
    return {
        (size, int(bucket)): _capital_weights(rows.set_index("permno").market_cap)
        for (size, bucket), rows in frame.groupby(["size", "bucket"], sort=False)
    }


def _combine_weights(weights, terms):
    """Compose a signed factor portfolio after verifying that every leg exists."""
    if all(key in weights for key, _ in terms):
        combined = pd.concat(
            [multiplier * weights[key] for key, multiplier in terms], axis=1
        )
        return combined.sum(axis=1)
    return pd.Series(dtype=float)


def _expected_portfolios():
    """List the six factor portfolios and the 24 size-characteristic intersections."""
    groups = ["S&P 500", "SMB", "HML", "RMW", "CMA", "UMD"]
    return groups + [
        f"{size}_{group_name}_{label}"
        for group_name, (_, labels) in SORTS.items()
        for size in ("big", "small")
        for label in labels
    ]


def _monthly_portfolio_weights(stocks, cap_floor=0.0):
    """Construct ex ante index and Fama-French-style portfolio weights."""
    stocks = stocks.copy()
    if "nyse" in stocks:
        stocks["_nyse"] = stocks.nyse.fillna(False).astype(bool)
    else:
        stocks["_nyse"] = stocks.get(
            "exchcd", pd.Series(index=stocks.index, dtype=float)
        ).eq(1)
    annual_memberships = {}
    for date, rows in stocks.groupby("date", sort=True):
        candidates = rows.loc[
            rows.market_cap.gt(cap_floor) & np.isfinite(rows.market_cap)
        ]
        weights = {}
        if "sp500" in candidates:
            members = candidates.loc[candidates.sp500.fillna(False).astype(bool)]
            if not members.empty:
                weights["S&P 500"] = _capital_weights(
                    members.set_index("permno").market_cap
                )
        if "ff_eligible" in rows:
            rows = rows.loc[rows.ff_eligible.fillna(False).astype(bool)]
            candidates = candidates.loc[
                candidates.ff_eligible.fillna(False).astype(bool)
            ]
        for group_name, (signal, labels) in SORTS.items():
            if signal not in rows:
                continue
            if group_name == "momentum":
                membership = _sort_memberships(rows, signal)
            else:
                if date.month == 6:
                    annual_memberships[group_name] = (
                        date.year,
                        _sort_memberships(rows, signal),
                    )
                sort_year = date.year - (date.month < 6)
                prior_june, membership = annual_memberships.get(
                    group_name, (None, None)
                )
                if prior_june != sort_year:
                    continue
            if membership is None or membership.empty:
                continue
            groups = candidates[["permno", "market_cap"]].merge(
                membership, on="permno", validate="1:1"
            )
            for (size, bucket), weight in _portfolio_legs(groups).items():
                weights[f"{size}_{group_name}_{labels[bucket]}"] = weight
        for factor, group, positive, negative in (
            ("HML", "value", "value", "growth"),
            ("RMW", "profitability", "robust", "weak"),
            ("CMA", "investment", "conservative", "aggressive"),
            ("UMD", "momentum", "up", "down"),
        ):
            terms = [
                (f"{size}_{group}_{label}", multiplier)
                for size in ("big", "small")
                for label, multiplier in ((positive, 0.5), (negative, -0.5))
            ]
            factor_weights = _combine_weights(weights, terms)
            if not factor_weights.empty:
                weights[factor] = factor_weights
        smb = _combine_weights(
            weights,
            [
                (f"{size}_{group}_{label}", multiplier / 9)
                for group in ("value", "profitability", "investment")
                for label in SORTS[group][1]
                for size, multiplier in (("small", 1), ("big", -1))
            ],
        )
        if not smb.empty:
            weights["SMB"] = smb
        yield date, weights


def prespecified_portfolios(predictions, stock_panel, monthly):
    """Aggregate each forecast to the index and 29 characteristic-based portfolios."""
    all_models = _ordered_models(predictions.model)
    market_models = [model for model in all_models if model != "OLS"] or all_models
    by_date = predictions.groupby("date", sort=False)
    records, prior_returns = [], {}
    use_history = "excess_return" in stock_panel
    stock_returns = stock_panel.groupby("date", sort=False) if use_history else None
    stop = predictions.date.max()
    for date, portfolios in _monthly_portfolio_weights(stock_panel):
        if date > stop:
            break
        rows = by_date.get_group(date) if date in by_date.groups else None
        if use_history:
            actual = stock_returns.get_group(date).set_index("permno").excess_return
        elif rows is not None:
            actual = (
                rows[["permno", "excess_return"]]
                .drop_duplicates()
                .set_index("permno")
                .excess_return
            )
        else:
            continue
        forecasts = (
            None
            if rows is None
            else rows.pivot(
                index="permno", columns="model", values="prediction"
            ).reindex(columns=market_models)
        )
        component_names = [
            name
            for name in portfolios
            if name not in {"SMB", "HML", "RMW", "CMA", "UMD"}
        ]
        component_realized = {}
        component_model_stats = {}
        for portfolio in component_names:
            proposed_weights = portfolios[portfolio]
            weights = proposed_weights.loc[proposed_weights.abs().gt(1e-15)]
            ex_ante = weights.to_numpy()
            actual_return = actual.reindex(weights.index).to_numpy(dtype=float)
            return_observed = np.isfinite(actual_return)
            return_weights, return_coverage, return_minimum = _observed_weights(
                ex_ante, return_observed
            )
            realized = np.nan
            if return_weights is not None:
                realized = (
                    return_weights[return_observed] @ actual_return[return_observed]
                )
            component_realized[portfolio] = (realized, return_coverage, return_minimum, len(weights))
            total, counts = prior_returns.get(portfolio, (0.0, 0))
            if forecasts is not None:
                aligned_forecasts = forecasts.reindex(weights.index)
                for model in aligned_forecasts:
                    estimate = aligned_forecasts[model].to_numpy(dtype=float)
                    if return_weights is not None and np.isfinite(estimate).all():
                        formation_prediction = ex_ante @ estimate
                        prediction = return_weights @ estimate
                        paired_return, coverage = realized, return_coverage
                        minimum = return_minimum
                    else:
                        (
                            formation_prediction,
                            prediction,
                            paired_return,
                            coverage,
                            minimum,
                        ) = _paired_portfolio_returns(ex_ante, estimate, actual_return)
                    component_model_stats[(portfolio, model)] = (
                        formation_prediction,
                        prediction,
                        paired_return,
                        coverage,
                        minimum,
                        int((return_observed & np.isfinite(estimate)).sum()),
                    )
                    records.append(
                        {
                            "target_date": date + pd.offsets.MonthEnd(1),
                            "portfolio": portfolio,
                            "model": model,
                            "prediction": prediction,
                            "excess_return": paired_return,
                            "formation_prediction": formation_prediction,
                            "return_only_excess": realized,
                            "weight_coverage": coverage,
                            "min_leg_weight_coverage": minimum,
                            "return_weight_coverage": return_coverage,
                            "prior_mean": total / counts if counts else np.nan,
                            "n_stocks": len(weights),
                            "n_stocks_observed": int(
                                (return_observed & np.isfinite(estimate)).sum()
                            ),
                        }
                    )
            if np.isfinite(realized):
                prior_returns[portfolio] = (total + realized, counts + 1)

        # Combine signed factors from their component portfolios with fixed multipliers
        # so missing security returns cannot alter relative component weights (e.g., in SMB).
        factor_specs = [
            (
                factor,
                [
                    (f"{size}_{group}_{label}", multiplier)
                    for size in ("big", "small")
                    for label, multiplier in ((pos, 0.5), (neg, -0.5))
                ],
            )
            for factor, group, pos, neg in (
                ("HML", "value", "value", "growth"),
                ("RMW", "profitability", "robust", "weak"),
                ("CMA", "investment", "conservative", "aggressive"),
                ("UMD", "momentum", "up", "down"),
            )
        ] + [
            (
                "SMB",
                [
                    (f"{size}_{group}_{label}", multiplier / 9)
                    for group in ("value", "profitability", "investment")
                    for label in SORTS[group][1]
                    for size, multiplier in (("small", 1), ("big", -1))
                ],
            )
        ]
        for factor, terms in factor_specs:
            if factor not in portfolios or not all(
                name in component_realized for name, _ in terms
            ):
                continue
            comp_vals = [component_realized[name][0] for name, _ in terms]
            realized = (
                sum(mult * val for (_, mult), val in zip(terms, comp_vals, strict=True))
                if all(np.isfinite(val) for val in comp_vals)
                else np.nan
            )
            return_coverage = float(
                np.nanmin([component_realized[name][1] for name, _ in terms])
            )
            return_minimum = float(
                np.nanmin([component_realized[name][2] for name, _ in terms])
            )
            n_stocks = len(portfolios[factor].loc[portfolios[factor].abs().gt(1e-15)])
            total, counts = prior_returns.get(factor, (0.0, 0))
            if forecasts is not None:
                for model in market_models:
                    if not all((name, model) in component_model_stats for name, _ in terms):
                        continue
                    stats = [component_model_stats[(name, model)] for name, _ in terms]
                    formation_prediction = sum(
                        mult * s[0] for (_, mult), s in zip(terms, stats, strict=True)
                    )
                    if all(np.isfinite(s[1]) and np.isfinite(s[2]) for s in stats):
                        prediction = sum(
                            mult * s[1] for (_, mult), s in zip(terms, stats, strict=True)
                        )
                        paired_return = sum(
                            mult * s[2] for (_, mult), s in zip(terms, stats, strict=True)
                        )
                    else:
                        prediction, paired_return = np.nan, np.nan
                    coverage = float(np.nanmin([s[3] for s in stats]))
                    minimum = float(np.nanmin([s[4] for s in stats]))
                    records.append(
                        {
                            "target_date": date + pd.offsets.MonthEnd(1),
                            "portfolio": factor,
                            "model": model,
                            "prediction": prediction,
                            "excess_return": paired_return,
                            "formation_prediction": formation_prediction,
                            "return_only_excess": realized,
                            "weight_coverage": coverage,
                            "min_leg_weight_coverage": minimum,
                            "return_weight_coverage": return_coverage,
                            "prior_mean": total / counts if counts else np.nan,
                            "n_stocks": n_stocks,
                            "n_stocks_observed": min(s[5] for s in stats),
                        }
                    )
            if np.isfinite(realized):
                prior_returns[factor] = (total + realized, counts + 1)
    returns = pd.DataFrame.from_records(
        records,
        columns=[
            "target_date",
            "portfolio",
            "model",
            "prediction",
            "excess_return",
            "formation_prediction",
            "return_only_excess",
            "weight_coverage",
            "min_leg_weight_coverage",
            "return_weight_coverage",
            "prior_mean",
            "n_stocks",
            "n_stocks_observed",
        ],
    )
    grouped = returns.groupby(["portfolio", "model"], sort=False)
    reference = {
        "S&P 500": "sp500_excess",
        "SMB": "smb",
        "HML": "hml",
        "RMW": "rmw",
        "CMA": "cma",
        "UMD": "mom",
    }
    scores = []
    expected_months = predictions.target_date.nunique()
    for portfolio in _expected_portfolios():
        for model in market_models:
            if (portfolio, model) not in grouped.groups:
                score, prior_mean_score, months, correlation = np.nan, np.nan, 0, np.nan
                adjusted_months, minimum = 0, np.nan
            else:
                sample = grouped.get_group((portfolio, model))
                score = r2_oos(sample.excess_return, sample.prediction)
                prior_mean_score = r2_oos(
                    sample.excess_return, sample.prediction, sample.prior_mean
                )
                scored = sample.prediction.notna() & sample.excess_return.notna()
                months = int(scored.sum())
                adjusted_months = int((scored & sample.weight_coverage.lt(1)).sum())
                minimum = sample.min_leg_weight_coverage.min()
                source = reference.get(portfolio)
                correlation = (
                    sample.set_index("target_date").return_only_excess.corr(
                        monthly[source]
                    )
                    if source in monthly
                    else np.nan
                )
            scores.append(
                {
                    "portfolio": portfolio,
                    "model": model,
                    "r2_oos_pct": prior_mean_score,
                    "prior_mean_r2_pct": prior_mean_score,
                    "zero_r2_oos_pct": score,
                    "months": months,
                    "missing_months": expected_months - months,
                    "adjusted_months": adjusted_months,
                    "min_leg_weight_coverage": minimum,
                    "reference_correlation": correlation,
                }
            )
    return pd.DataFrame(scores), returns


def _decile_assignments(rows):
    """Split ranked stocks into ten groups with deterministic PERMNO tie-breaking."""
    ranked = rows.loc[rows.prediction.notna() & rows.market_cap.gt(0), :].sort_values(
        ["prediction", "permno"]
    )
    if len(ranked) < 10:
        return ranked.iloc[:0].assign(decile=pd.Series(dtype=int))
    return ranked.assign(decile=1 + np.arange(len(ranked)) * 10 // len(ranked))


def _decile_record(rows, weights, *, return_date, model, weighting, decile, flat_signal=False):
    formation, prediction, outcome, coverage, minimum = _paired_portfolio_returns(
        weights.to_numpy(),
        rows.prediction.to_numpy(),
        rows.excess_return.to_numpy(),
    )
    return {
        "target_date": return_date,
        "model": model,
        "weighting": weighting,
        "decile": decile,
        "prediction": prediction,
        "excess_return": outcome,
        "formation_prediction": formation,
        "weight_coverage": coverage,
        "min_leg_weight_coverage": minimum,
        "n_stocks": len(rows),
        "n_stocks_observed": int(rows.excess_return.notna().sum()),
        "flat_signal": bool(flat_signal),
    }


def _decile_returns(predictions, monthly):
    """Return the forecast-sorted decile series and drift-adjusted turnover inputs."""
    columns = [
        "target_date",
        "model",
        "weighting",
        "decile",
        "prediction",
        "excess_return",
        "formation_prediction",
        "weight_coverage",
        "min_leg_weight_coverage",
        "n_stocks",
        "n_stocks_observed",
        "flat_signal",
    ]
    records, turnover = [], []
    for model, forecasts in predictions.groupby("model", sort=False):
        if model == "OLS":
            continue
        prior = {}
        seen_first = False
        for return_date, group in forecasts.groupby("target_date", sort=True):
            ranked = _decile_assignments(group)
            if ranked.empty:
                if seen_first:
                    for weighting in ("VW", "EW"):
                        turnover.append(
                            {
                                "target_date": return_date,
                                "model": model,
                                "weighting": weighting,
                                "turnover": np.nan,
                                "full_turnover": np.nan,
                                "lagged_weight_coverage": np.nan,
                            }
                        )
                prior.clear()
                continue
            seen_first = True
            flat_signal = ranked["prediction"].nunique(dropna=True) <= 1
            for weighting in ("VW", "EW"):
                legs = []
                for decile, members in ranked.groupby("decile", sort=True):
                    members = members.set_index("permno")
                    weights = (
                        _capital_weights(members.market_cap)
                        if weighting == "VW"
                        else pd.Series(1 / len(members), index=members.index)
                    )
                    records.append(
                        _decile_record(
                            members,
                            weights,
                            return_date=return_date,
                            model=model,
                            weighting=weighting,
                            decile=str(decile),
                            flat_signal=flat_signal,
                        )
                    )
                    if decile in (1, 10):
                        direction = 1 if decile == 10 else -1
                        legs.append(
                            pd.DataFrame(
                                {
                                    "weight": direction * weights,
                                    "prediction": members.prediction,
                                    "excess_return": members.excess_return,
                                }
                            )
                        )
                spread = pd.concat(legs)
                signed_weights = spread.weight
                if "ret" in ranked:
                    raw_return = ranked.set_index("permno").ret.reindex(spread.index)
                else:
                    raw_return = pd.Series(index=spread.index, dtype=float)
                if "rf" in monthly and return_date in monthly.index:
                    raw_return = raw_return.fillna(
                        spread.excess_return + monthly.at[return_date, "rf"]
                    )
                records.append(
                    _decile_record(
                        spread,
                        signed_weights,
                        return_date=return_date,
                        model=model,
                        weighting=weighting,
                        decile="H-L",
                        flat_signal=flat_signal,
                    )
                )
                last = prior.get(weighting)
                if last and last[0] + pd.offsets.MonthEnd(1) == return_date:
                    _, last_weights, last_returns = last
                    full_amount = portfolio_turnover(
                        signed_weights,
                        last_weights,
                        last_returns,
                        min_leg_support=MIN_LEG_WEIGHT_COVERAGE,
                        one_way=False,
                    )
                    turnover.append(
                        {
                            "target_date": return_date,
                            "model": model,
                            "weighting": weighting,
                            "turnover": 0.5 * full_amount if np.isfinite(full_amount) else np.nan,
                            "full_turnover": full_amount,
                            "lagged_weight_coverage": (
                                last_weights.abs()
                                .where(last_returns.notna(), 0.0)
                                .sum()
                                / last_weights.abs().sum()
                            ),
                        }
                    )
                elif last is not None:
                    turnover.append(
                        {
                            "target_date": return_date,
                            "model": model,
                            "weighting": weighting,
                            "turnover": np.nan,
                            "full_turnover": np.nan,
                            "lagged_weight_coverage": np.nan,
                        }
                    )
                prior[weighting] = (return_date, signed_weights, raw_return)
    return (
        pd.DataFrame.from_records(records, columns=columns),
        pd.DataFrame.from_records(
            turnover,
            columns=[
                "target_date",
                "model",
                "weighting",
                "turnover",
                "full_turnover",
                "lagged_weight_coverage",
            ],
        ),
    )


def portfolio_turnover(
    current_weights, past_weights, past_returns, *, min_leg_support=1.0, one_way=True
):
    """Measure drift-adjusted trading on the supported fraction of each prior leg.

    With ``one_way=True`` (default), returns half the absolute weight change sum
    (matching the empirically closer Table 8 convention); with ``one_way=False``,
    returns the full sum of dollars bought plus sold per dollar of strategy capital.
    """
    past_returns = past_returns.reindex(past_weights.index)
    observed = np.isfinite(past_returns.to_numpy())
    if not observed.all():
        adjusted, _, _ = _observed_weights(
            past_weights.to_numpy(), observed, min_leg_support
        )
        if adjusted is None:
            return np.nan
        past_weights = pd.Series(adjusted, index=past_weights.index)
        past_returns = past_returns.where(observed, 0.0)
    value = 1 + past_weights.dot(past_returns)
    if value <= 0:
        return np.nan
    drifted = past_weights * (1 + past_returns) / value
    full_sum = float(current_weights.sub(drifted, fill_value=0.0).abs().sum())
    return 0.5 * full_sum if one_way else full_sum


def table_seven(deciles):
    """Summarize the ten value-weighted deciles and the high-minus-low spread."""
    data = deciles.loc[deciles.weighting.eq("VW")].copy()
    common = data.prediction.notna() & data.excess_return.notna()
    data["paired_prediction"] = data.prediction.where(common)
    data["adjusted"] = common & data.weight_coverage.lt(1)
    if "flat_signal" not in data:
        data["flat_signal"] = False
    output = (
        data.groupby(["model", "decile"], sort=False)
        .agg(
            pred_pct=("formation_prediction", "mean"),
            paired_pred_pct=("paired_prediction", "mean"),
            avg_pct=("excess_return", "mean"),
            sd_pct=("excess_return", "std"),
            months=("excess_return", "count"),
            forecast_months=("formation_prediction", "count"),
            adjusted_months=("adjusted", "sum"),
            flat_months=("flat_signal", "sum"),
            min_leg_weight_coverage=("min_leg_weight_coverage", "min"),
        )
        .reset_index()
    )
    output["missing_months"] = data.target_date.nunique() - output.months
    output["sharpe"] = np.sqrt(12) * output.avg_pct.div(
        output.sd_pct.where(output.sd_pct.gt(0))
    )
    output[["pred_pct", "paired_pred_pct", "avg_pct", "sd_pct"]] *= 100
    return output


def maximum_log_drawdown(simple_returns):
    """Return the maximum peak-to-trough difference in cumulative log returns."""
    returns = np.asarray(simple_returns, dtype=float)
    if returns.size == 0 or not np.isfinite(returns).all() or (returns <= -1).any():
        return np.nan
    log_wealth = np.r_[0.0, np.cumsum(np.log1p(returns))]
    return float(np.max(np.maximum.accumulate(log_wealth) - log_wealth))


def maximum_drawdown(simple_returns):
    """Return the simple peak-to-trough percentage wealth loss on [0, 1]."""
    returns = np.asarray(simple_returns, dtype=float)
    if returns.size == 0 or not np.isfinite(returns).all():
        return np.nan
    if (returns <= -1).any():
        return 1.0
    wealth = np.r_[1.0, np.cumprod(1.0 + returns)]
    peak = np.maximum.accumulate(wealth)
    return float(np.max(1.0 - wealth / peak))


def _ff_regression(returns, monthly, lags):
    """Fit FF5 + momentum and report monthly alpha, HAC t, R², and annualized IR."""
    metrics = {
        "alpha_pct": np.nan,
        "alpha_t": np.nan,
        "r2_pct": np.nan,
        "ir": np.nan,
        "factor_months": 0,
    }
    if not set(FACTORS).issubset(monthly.columns):
        return metrics
    common = returns.join(monthly[list(FACTORS)], how="inner").dropna()
    common = common.loc[np.isfinite(common).all(axis=1)]
    metrics["factor_months"] = len(common)
    if len(common) <= len(FACTORS) + 1:
        return metrics
    x = sm.add_constant(common[list(FACTORS)], has_constant="add")
    if np.linalg.matrix_rank(x.to_numpy()) < len(FACTORS) + 1:
        return metrics
    fit = sm.OLS(common.excess_return, x).fit(
        cov_type="HAC", cov_kwds={"maxlags": min(lags, len(common) - 1)}
    )
    residual_sd = fit.resid.std(ddof=1)
    metrics.update(
        {
            "alpha_pct": 100 * fit.params["const"],
            "alpha_t": fit.tvalues["const"],
            "r2_pct": 100 * fit.rsquared,
            "ir": (
                np.sqrt(12) * fit.params["const"] / residual_sd
                if residual_sd > 0
                else np.nan
            ),
        }
    )
    return metrics


def table_eight(deciles, turnover, monthly, lags=3):
    """Summarize long-short drawdown, turnover, and factor-adjusted performance."""
    metrics = []
    spreads = deciles.loc[deciles.decile.eq("H-L")]
    turnover_groups = turnover.groupby(["model", "weighting"], sort=False)
    for (model, weighting), sample in spreads.groupby(
        ["model", "weighting"], sort=False
    ):
        realized = sample.set_index("target_date")[["excess_return"]].sort_index()
        calendar = pd.date_range(realized.index.min(), realized.index.max(), freq="ME")
        portfolio = realized.reindex(calendar)
        persistently_observed = portfolio.excess_return.notna().all()
        if (model, weighting) in turnover_groups.groups:
            trades = turnover_groups.get_group((model, weighting))
            trading = trades.turnover
            full_trading = (
                trades.full_turnover if "full_turnover" in trades else 2 * trades.turnover
            )
            adjusted_turnover = int(
                (trading.notna() & trades.lagged_weight_coverage.lt(1 - 1e-12)).sum()
            )
        else:
            trading = pd.Series(dtype=float)
            full_trading = pd.Series(dtype=float)
            adjusted_turnover = 0
        one_month = portfolio.excess_return.min()
        metrics.append(
            {
                "model": model,
                "weighting": weighting,
                "max_drawdown_pct": (
                    100 * maximum_drawdown(portfolio.excess_return)
                    if persistently_observed
                    else np.nan
                ),
                "max_log_drawdown_pct": (
                    100 * maximum_log_drawdown(portfolio.excess_return)
                    if persistently_observed
                    else np.nan
                ),
                "max_one_month_loss_pct": (
                    max(0.0, -100 * one_month) if np.isfinite(one_month) else np.nan
                ),
                "turnover_pct": 100 * trading.mean(),
                "full_turnover_pct": 100 * full_trading.mean(),
                "mean_ret_pct": 100 * portfolio.excess_return.mean(),
                "months": int(portfolio.excess_return.count()),
                "missing_months": int(portfolio.excess_return.isna().sum()),
                "adjusted_months": int(
                    (sample.excess_return.notna() & sample.weight_coverage.lt(1)).sum()
                ),
                "turnover_months": int(trading.count()),
                "turnover_adjusted_months": adjusted_turnover,
                "turnover_missing_months": int(trading.isna().sum()),
                **_ff_regression(realized, monthly, lags),
            }
        )
    return pd.DataFrame.from_records(
        metrics,
        columns=[
            "model",
            "weighting",
            "max_drawdown_pct",
            "max_log_drawdown_pct",
            "max_one_month_loss_pct",
            "turnover_pct",
            "full_turnover_pct",
            "mean_ret_pct",
            "months",
            "missing_months",
            "adjusted_months",
            "turnover_months",
            "turnover_adjusted_months",
            "turnover_missing_months",
            "alpha_pct",
            "alpha_t",
            "r2_pct",
            "ir",
            "factor_months",
        ],
    )


def _log_path(returns):
    """Return cumulative log returns and segment IDs since the last gap."""
    gross = 1 + returns
    observed = gross.gt(0) & np.isfinite(gross)
    segment = (~observed).cumsum()
    path = np.log(gross.where(observed)).groupby(segment).cumsum()
    return path, segment.where(observed).astype("Int64")


def figure_nine(deciles, benchmark, monthly, outdir, label=None):
    """Plot cumulative log excess returns for value-weighted deciles and the market."""
    matched = [model for model in PLOT_MODELS if model in deciles.model.unique()]
    if not matched:
        matched = _ordered_models(deciles.model)
    legs = deciles.loc[
        deciles.weighting.eq("VW")
        & deciles.decile.isin(["1", "10"])
        & deciles.model.isin(matched)
    ]
    sample_dates = pd.DatetimeIndex(deciles.target_date.unique())
    if sample_dates.empty:
        sample_dates = monthly.index
    calendar = (
        pd.date_range(sample_dates.min(), sample_dates.max(), freq="ME")
        if len(sample_dates)
        else sample_dates
    )
    paths = []
    risk_free = (
        monthly.rf.reindex(calendar)
        if "rf" in monthly
        else pd.Series(0.0, index=calendar)
    )
    for (model, decile), rows in legs.groupby(["model", "decile"], sort=False):
        returns = rows.set_index("target_date").excess_return.reindex(calendar)
        total_returns = returns + risk_free
        path, segment = _log_path(returns)
        paths.append(
            pd.DataFrame(
                {
                    "target_date": calendar,
                    "series": model,
                    "leg": "top" if decile == "10" else "bottom",
                    "monthly_excess_return": returns.to_numpy(),
                    "monthly_return": total_returns.to_numpy(),
                    "cumulative_log_return": path.to_numpy(),
                    "path_segment": segment.array,
                    "weight_coverage": rows.set_index("target_date")
                    .weight_coverage.reindex(calendar)
                    .to_numpy(),
                }
            )
        )
    if "sp500_return" in monthly:
        total_returns = monthly.sp500_return.reindex(calendar)
        returns = total_returns - risk_free
    elif "sp500_excess" in monthly:
        returns = monthly.sp500_excess.reindex(calendar)
        total_returns = returns + risk_free
    else:
        sp500 = benchmark.loc[benchmark.portfolio.eq("S&P 500")]
        returns = (
            sp500.drop_duplicates("target_date")
            .set_index("target_date")
            .excess_return.reindex(calendar)
        )
        total_returns = returns + risk_free
    if returns.notna().any():
        path, segment = _log_path(returns)
        paths.append(
            pd.DataFrame(
                {
                    "target_date": calendar,
                    "series": "S&P 500",
                    "leg": "benchmark",
                    "monthly_excess_return": returns.to_numpy(),
                    "monthly_return": total_returns.to_numpy(),
                    "cumulative_log_return": path.to_numpy(),
                    "path_segment": segment.array,
                    "weight_coverage": np.nan,
                }
            )
        )
    series = (
        pd.concat(paths, ignore_index=True)
        if paths
        else pd.DataFrame(
            columns=[
                "target_date",
                "series",
                "leg",
                "monthly_excess_return",
                "monthly_return",
                "cumulative_log_return",
                "path_segment",
                "weight_coverage",
            ]
        )
    )
    series["recession"] = (
        series.target_date.map(monthly["recession"])
        if "recession" in monthly
        else np.nan
    )

    fig, ax = plt.subplots(figsize=(9.25, 4.6), layout="constrained")
    palette = plt.get_cmap("tab10").colors
    colors = dict(zip(PLOT_MODELS, palette, strict=False))
    extra = [m for m in matched if m not in colors]
    for idx, m in enumerate(extra):
        colors[m] = palette[(len(PLOT_MODELS) + idx) % len(palette)]
    colors["S&P 500"] = "#161616"
    huber_labels = {"ENet": "ENet+H", "GLM": "GLM+H", "GBRT": "GBRT+H"}
    for (model, leg), rows in series.groupby(["series", "leg"], sort=False):
        legend_label = (
            "S&P 500 − Rf" if leg == "benchmark" else huber_labels.get(model, model)
        )
        singleton = np.flatnonzero(
            rows.path_segment.map(rows.path_segment.value_counts()).eq(1).fillna(False)
        )
        plot_kwargs = dict(
            color=colors.get(model),
            linestyle="--" if leg == "bottom" else "-",
            linewidth=1.2 if leg == "bottom" else 1.65,
            label=legend_label if leg != "bottom" else None,
        )
        if len(singleton):
            plot_kwargs.update(marker=".", markevery=singleton)
        ax.plot(rows.target_date, rows.cumulative_log_return, **plot_kwargs)
    if "recession" in monthly:
        recession = monthly.recession.reindex(calendar).fillna(0).eq(1)
        blocks = recession.ne(recession.shift(fill_value=False)).cumsum()
        for _, block in recession[recession].groupby(blocks[recession]):
            ax.axvspan(
                block.index.min().to_period("M").start_time,
                block.index.max().to_period("M").end_time,
                color="#d5d9df",
                alpha=0.7,
                linewidth=0,
                zorder=0,
            )
    ax.axhline(0, color="#9299a0", linewidth=0.8)
    ax.grid(axis="y", alpha=0.24)
    ax.set_ylabel("Cumulative log excess return")
    title = "Cumulative log excess returns of VW forecast-sorted deciles"
    if label:
        title = f"{title}\n{label}"
    ax.set_title(title, loc="left")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            handles, labels, ncol=min(5, len(handles)), fontsize=8, loc="upper left"
        )
    gaps = series.cumulative_log_return.isna().sum()
    footer = "Solid: top decile. Dashed: bottom decile. Shading: NBER recessions."
    if gaps:
        footer += (
            f"\n{gaps:,} missing series-months. Each observed segment starts afresh."
        )
    ax.text(
        0.0,
        -0.14,
        footer,
        transform=ax.transAxes,
        fontsize=8,
        color="#4b535c",
    )
    image_path = outdir / "figure_09.png"
    data_path = outdir / "figure_09.csv"
    fig.savefig(image_path, dpi=160)
    plt.close(fig)
    series.to_csv(data_path, index=False)
    return image_path, data_path


def generate_exhibits(
    predictions,
    monthly,
    outdir,
    *,
    formation_panel=None,
    size_count=1000,
    prior_predictions=None,
    dm_lags=3,
    alpha_lags=3,
    plot_label=None,
):
    """Write Tables 1, 3, 5, 7, 8 and Figure 9 from monthly decimal-return inputs."""
    if min(dm_lags, alpha_lags) < 0:
        raise ValueError("HAC lags must be nonnegative")
    forecasts, calendar = _validate_inputs(predictions, monthly)
    if forecasts.empty:
        raise ValueError("At least one stock forecast is required")
    if (
        "sp500_return" in calendar
        and "rf" in calendar
        and "sp500_excess" not in calendar
    ):
        calendar["sp500_excess"] = calendar.sp500_return - calendar.rf
    stock_panel = _stock_panel(forecasts, formation_panel)
    preselected, benchmark = prespecified_portfolios(forecasts, stock_panel, calendar)
    first_month = forecasts.target_date.min()
    portfolio_forecasts = forecasts
    if prior_predictions is not None:
        previous_month = first_month - pd.offsets.MonthEnd(1)
        dates = (
            pd.to_datetime(prior_predictions.target_date)
            .dt.to_period("M")
            .dt.to_timestamp("M")
        )
        prior, _ = _validate_inputs(
            prior_predictions.loc[dates.eq(previous_month)], None
        )
        portfolio_forecasts = pd.concat([prior, forecasts], ignore_index=True)
    deciles, turnover = _decile_returns(portfolio_forecasts, calendar)
    deciles = deciles.loc[deciles.target_date.ge(first_month)]
    turnover = turnover.loc[turnover.target_date.ge(first_month)]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tables = {
        "table_01": stock_forecast_scores(forecasts, stock_panel, size_count),
        "table_03": forecast_comparisons(forecasts, dm_lags),
        "table_05": preselected,
        "table_05_monthly": benchmark,
        "table_07": table_seven(deciles),
        "table_08": table_eight(deciles, turnover, calendar, alpha_lags),
        "portfolio_monthly": deciles,
        "turnover_monthly": turnover,
    }
    paths = {}
    for name, frame in tables.items():
        path = outdir / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = path
    paths["figure_09"], paths["figure_09_data"] = figure_nine(
        deciles, benchmark, calendar, outdir, plot_label
    )
    return paths
