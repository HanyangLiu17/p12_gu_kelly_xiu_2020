"""Zero-benchmark predictive R-squared and monthly loss-based forecast comparisons."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm

MODEL_ORDER = ("OLS+H", "OLS-3+H", "PLS", "PCR", "ENet+H", "GLM+H", "RF",
               "GBRT+H", "NN1", "NN2", "NN3", "NN4", "NN5")


def oos_r2(actual, predicted):
    """Pool squared errors against a zero excess-return forecast; do not demean."""
    y, forecast = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if y.shape != forecast.shape or y.ndim != 1 or not y.size:
        raise ValueError("Actual and predicted returns must be nonempty matching vectors.")
    if not np.isfinite(y).all() or not np.isfinite(forecast).all():
        raise ValueError("Nonfinite returns or predictions must be resolved explicitly.")
    denominator = float(y @ y)
    if denominator == 0:
        raise ValueError("Zero benchmark squared error; R-squared is undefined.")
    error = y - forecast
    return 1.0 - float(error @ error) / denominator


def align_predictions(predictions):
    """Require a common stock-month sample, identical outcomes, and finite forecasts."""
    required = {"permno", "target_month", "model", "y_true", "y_pred"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    p = predictions.copy()
    if p[list(required)].isna().any().any():
        raise ValueError("Prediction keys and values must be nonmissing.")
    p["target_month"] = pd.PeriodIndex(p["target_month"], freq="M").astype(str)
    keys = ["permno", "target_month"]
    if p.duplicated([*keys, "model"]).any():
        raise ValueError("Duplicate model/stock/month predictions.")
    p[["y_true", "y_pred"]] = p[["y_true", "y_pred"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(p[["y_true", "y_pred"]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite prediction values.")
    counts = p.groupby(keys, observed=True)["model"].nunique()
    if not counts.eq(p["model"].nunique()).all():
        raise ValueError("Models do not cover the same evaluation sample.")
    if p.groupby(keys, observed=True)["y_true"].nunique().gt(1).any():
        raise ValueError("Actual returns differ between model outputs.")
    return p.sort_values(["model", "target_month", "permno"]).reset_index(drop=True)


def table1(predictions, market_equity, size_count=1000):
    """Evaluate all and ex ante top/bottom cohorts, before missing-label filtering.

    market_equity must include the full formation universe, including stocks
    whose following return is unavailable. Missing capitalization excludes a
    stock from size cohorts only; it may still enter the all-stock evaluation.
    """
    p = align_predictions(predictions)
    keys = ["permno", "target_month"]
    equity = market_equity[[*keys, "market_equity_lag"]].copy()
    if equity[keys].isna().any().any():
        raise ValueError("Missing stock-month market-equity keys.")
    equity["target_month"] = pd.PeriodIndex(equity["target_month"], freq="M").astype(str)
    if equity.duplicated(keys).any():
        raise ValueError("Duplicate stock-month market equity.")
    matched = p[keys].drop_duplicates().merge(equity[keys], on=keys, how="left", indicator=True, validate="one_to_one")
    if matched._merge.ne("both").any():
        raise ValueError("Every evaluation stock-month needs a formation market-equity record.")
    equity["market_equity_lag"] = pd.to_numeric(equity.market_equity_lag, errors="raise")
    if np.isinf(equity.market_equity_lag).any() or equity.market_equity_lag.lt(0).any():
        raise ValueError("Invalid beginning-of-period equity.")
    sample = equity.loc[equity.market_equity_lag.notna()].copy()
    if not isinstance(size_count, (int, np.integer)) or size_count < 1:
        raise ValueError("size_count must be positive.")
    sample = sample.sort_values(["target_month", "market_equity_lag", "permno"])
    sample["from_bottom"] = sample.groupby("target_month").cumcount() + 1
    sample["from_top"] = sample.groupby("target_month").cumcount(ascending=False) + 1
    p = p.merge(sample[[*keys, "from_top", "from_bottom"]], on=keys, how="left", validate="many_to_one")
    results = []
    for model, rows in p.groupby("model", sort=False):
        for label, mask in (
            ("All", np.ones(len(rows), dtype=bool)),
            (f"Top {size_count}", rows["from_top"].le(size_count)),
            (f"Bottom {size_count}", rows["from_bottom"].le(size_count)),
        ):
            group = rows.loc[mask]
            y, forecast = group.y_true.to_numpy(), group.y_pred.to_numpy()
            squared_error = float((y-forecast)@(y-forecast))
            benchmark_error = float(y@y)
            results.append({"model": model, "sample": label, "n": len(group),
                            "sse": squared_error, "benchmark_sse": benchmark_error,
                            "r2": 1-squared_error/benchmark_error if benchmark_error > 0 else np.nan,
                            "status": "ok" if benchmark_error > 0 else "undefined_benchmark_or_no_labels"})
    return pd.DataFrame(results)


def dm_test(monthly_loss_difference, nw_lags):
    """Test row-model minus column-model loss; positive favors the column model.

    Bartlett/Newey-West HAC variance without small-sample correction. The lag
    choice is explicit and must be fixed before examining empirical results.
    """
    d = np.asarray(monthly_loss_difference, dtype=float)
    n = len(d)
    if d.ndim != 1 or n < 3 or not np.isfinite(d).all():
        raise ValueError("DM requires at least three finite monthly loss differences.")
    if not isinstance(nw_lags, (int, np.integer)) or not 0 <= nw_lags < n:
        raise ValueError("Newey-West lags must be an integer in [0, n_months).")
    mean = float(d.mean())
    u = d - mean
    long_run_variance = float(u @ u) / n
    for lag in range(1, nw_lags + 1):
        covariance = float(u[lag:] @ u[:-lag]) / n
        long_run_variance += 2 * (1 - lag / (nw_lags + 1)) * covariance
    if long_run_variance <= np.finfo(float).eps * max(float(d @ d) / n, 1e-30):
        return {"dm": np.nan, "p_value": np.nan, "p_column_better": np.nan,
                "p_row_better": np.nan, "mean_loss_difference": mean,
                "n_months": n, "nw_lags": nw_lags, "status": "degenerate_variance"}
    statistic = mean / np.sqrt(long_run_variance / n)
    return {"dm": statistic, "p_value": float(2 * norm.sf(abs(statistic))),
            "p_column_better": float(norm.sf(statistic)), "p_row_better": float(norm.cdf(statistic)),
            "mean_loss_difference": mean, "n_months": n, "nw_lags": nw_lags, "status": "ok"}


def table3(predictions, nw_lags, model_order=None, bonferroni_comparisons=None):
    """Pairwise DM tests using monthly cross-sectional mean squared errors.

    p_value/p_bonferroni are two-sided. paper_p_bonferroni is the one-sided
    column-better test matching the paper's stated 2.64 critical value for 12
    comparisons. These must not be confused in table formatting. Known paper
    models retain the 12-comparison family even if only B outputs are supplied.
    """
    p = align_predictions(predictions)
    p["squared_error"] = (p.y_true - p.y_pred) ** 2
    monthly = p.groupby(["target_month", "model"])["squared_error"].mean().unstack("model")
    return table3_from_monthly_losses(monthly, nw_lags, model_order, bonferroni_comparisons)


def table3_from_monthly_losses(monthly, nw_lags, model_order=None, bonferroni_comparisons=None):
    """The same DM table from streaming cross-sectional mean-loss summaries."""
    if monthly.index.has_duplicates or monthly.columns.has_duplicates or not np.isfinite(monthly.to_numpy()).all():
        raise ValueError("Monthly loss summaries require unique months/models and finite values.")
    dates = pd.PeriodIndex(monthly.index, freq="M")
    expected = pd.period_range(dates.min(), dates.max(), freq="M")
    if not dates.equals(expected):
        raise ValueError("Missing evaluation months; resolve the calendar before HAC inference.")
    present = set(monthly.columns)
    if len(present) < 2:
        raise ValueError("Table 3 requires at least two models.")
    if model_order is None:
        models = [model for model in MODEL_ORDER if model in present]
        models += sorted(present.difference(models))
    else:
        models = list(model_order)
        if len(models) != len(set(models)) or set(models) != present:
            raise ValueError("model_order must list every supplied model exactly once.")
    comparisons = bonferroni_comparisons
    if comparisons is None:
        comparisons = 12 if present.issubset(MODEL_ORDER) else len(models) - 1
    if not isinstance(comparisons, (int, np.integer)) or comparisons < len(models) - 1:
        raise ValueError("Bonferroni comparison count must cover the supplied model family.")
    results = []
    for row_model, column_model in combinations(models, 2):
        result = dm_test(monthly[row_model] - monthly[column_model], nw_lags)
        result.update(row_model=row_model, column_model=column_model)
        result["p_bonferroni"] = (
            min(1.0, result["p_value"] * comparisons)
            if np.isfinite(result["p_value"]) else np.nan
        )
        result["paper_p_bonferroni"] = (
            min(1.0, result["p_column_better"] * comparisons)
            if np.isfinite(result["p_column_better"]) else np.nan
        )
        result["bonferroni_comparisons"] = comparisons
        results.append(result)
    return pd.DataFrame(results)
