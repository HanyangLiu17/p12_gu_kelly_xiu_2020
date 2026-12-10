"""Statistics behind the six manuscript tables. Returns are decimal on input."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..portfolios import MODELS, PORTFOLIOS, fixed_portfolio_returns
from .layout import render_table


MACRO = ("dp", "ep", "bm", "ntis", "tbl", "tms", "dfy", "svar")
DECILES = ["Low(L)", *map(str, range(2, 10)), "High(H)", "H-L"]
RISK = ["Max DD(%)", "Max 1M loss(%)", "Turnover(%)", "Mean ret.", "FF5+Mom α", "t(α)", "R²", "IR"]


def predictive_r2(realized, predicted, benchmark=0.0):
    """Percentage predictive R² on the observations shared by forecast and benchmark."""
    realized, predicted, benchmark = np.broadcast_arrays(realized, predicted, benchmark)
    valid = np.isfinite(realized) & np.isfinite(predicted) & np.isfinite(benchmark)
    y = np.asarray(realized)[valid]
    error = y - np.asarray(predicted)[valid]
    reference = y - benchmark[valid]
    denominator = reference @ reference
    return 100 * (1 - (error @ error) / denominator) if denominator else np.nan


def accuracy(predictions):
    size = predictions[["date", "permno", "market_cap"]].drop_duplicates()
    size = size.sort_values(["date", "market_cap", "permno"])
    ranked = size.groupby("date", sort=False)
    size["Top 1,000"] = ranked.cumcount(ascending=False) < 1000
    size["Bottom 1,000"] = ranked.cumcount() < 1000
    size["All"] = True
    frame = predictions.merge(
        size.drop(columns="market_cap"), on=["date", "permno"], validate="many_to_one"
    )
    out = pd.DataFrame(index=["All", "Top 1,000", "Bottom 1,000"], columns=MODELS, dtype=float)
    for name in out.index:
        for model, part in frame[frame[name]].groupby("model", observed=True):
            out.loc[name, model] = predictive_r2(part.excess_return, part.prediction)
    return out


def _dm_stat(values):
    """Mean of monthly loss differences divided by Bartlett HAC standard error.

    Lag convention: floor(4(T/100)^(2/9)), truncated at T-1. The paper does
    not specify a lag. A zero HAC variance yields an unidentified statistic.
    """
    n = len(values)
    if n < 2:
        return np.nan
    x = np.asarray(values)
    d = x - x.mean()
    n_lags = min(n - 1, int(4 * (n / 100) ** (2 / 9)))
    variance = d @ d
    for lag in range(1, n_lags + 1):
        variance += 2 * (1 - lag / (1 + n_lags)) * (d[lag:] @ d[:-lag])
    return n * x.mean() / np.sqrt(variance) if variance > 0 else np.nan


def comparison(predictions):
    squared = (predictions.excess_return - predictions.prediction) ** 2
    losses = predictions.assign(loss=squared).pivot(
        index=["date", "permno"], columns="model", values="loss"
    )
    losses = losses.reindex(columns=MODELS)
    out = pd.DataFrame(np.nan, index=MODELS[:-1], columns=MODELS[1:])
    for i, row in enumerate(MODELS[:-1]):
        for col in MODELS[i + 1 :]:
            monthly = (losses[row] - losses[col]).groupby(level="date").mean().dropna()
            out.loc[row, col] = _dm_stat(monthly.values)
    return out


def macro_importance(importance):
    macro = importance.loc[importance.kind.eq("macro")].copy()
    macro["variable"] = macro.variable.str.removeprefix("macro_")
    scores = macro.groupby(["variable", "model"], observed=True).delta_r2.mean().unstack()
    scores = scores.reindex(index=MACRO, columns=MODELS[2:])
    # Follow the same display rule as Figure 4; signed drops remain in the
    # exported training results. All-nonpositive columns have no shares.
    scores = scores.clip(lower=0)
    total = scores.sum(axis=0, min_count=len(MACRO))
    return scores.divide(total.where(total.abs() > np.finfo(float).eps)) * 100


def fixed_accuracy(monthly):
    out = pd.DataFrame(index=PORTFOLIOS, columns=MODELS[1:], dtype=float)
    for (portfolio, model), part in monthly.groupby(["portfolio", "model"], observed=True):
        if model in out.columns:
            out.loc[portfolio, model] = predictive_r2(part.realized, part.predicted, part.prior_mean)
    return out


def performance(legs):
    index = pd.MultiIndex.from_product([MODELS[1:], DECILES], names=["model", "portfolio"])
    out = pd.DataFrame(index=index, columns=["Pred", "Avg", "SD", "SR"], dtype=float)
    vw = legs.loc[legs.weighting.eq("VW") & legs.model.isin(MODELS[1:])]
    for (model, decile), part in vw.groupby(["model", "decile"], observed=True):
        std = part.realized.std(ddof=1)
        avg = part.realized.mean()
        sr = np.sqrt(12) * avg / std if std > 0 else np.nan
        out.loc[(model, DECILES[decile - 1]), :] = (
            100 * part.predicted.mean(),
            100 * avg,
            100 * std,
            sr,
        )
    return out


def risk_analysis(legs, turnover, monthly):
    """Spread drawdown in log points; monthly FF5+MOM OLS and annualized IR.

    Regression t statistics use the usual intercept standard error. Report
    excess strategy returns for H-L directly (the two risk-free legs cancel).
    """
    columns = ["mktrf", "smb", "hml", "rmw", "cma", "mom"]
    market = monthly.set_index("date")[columns]
    index = pd.MultiIndex.from_product([["VW", "EW"], RISK], names=["weighting", "metric"])
    out = pd.DataFrame(index=index, columns=MODELS[1:], dtype=float)
    spread = legs.loc[legs.decile.eq(11) & legs.model.isin(MODELS[1:])]
    for (model, weighting), part in spread.groupby(["model", "weighting"], observed=True):
        realized = part.set_index("date").realized.sort_index()
        # A missing month destroys identification of an all-period maximum
        # drawdown. Keep the other statistics available on their valid months.
        drawdown = np.nan
        periods = pd.DatetimeIndex(realized.index).to_period("M").asi8
        if np.isfinite(realized).all() and (realized > -1).all() and (np.diff(periods) == 1).all():
            log_path = np.r_[0, np.log1p(realized).cumsum()]
            drawdown = np.max(np.maximum.accumulate(log_path) - log_path)
        trades = turnover[turnover.model.eq(model) & turnover.weighting.eq(weighting)]
        worst = realized.min()
        stats = [
            100 * drawdown,
            100 * max(0, -worst) if np.isfinite(worst) else np.nan,
            100 * trades.turnover.mean(),
            100 * realized.mean(),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        ]
        joined = realized.to_frame().join(market, how="inner").dropna()
        x = np.column_stack([np.ones(len(joined)), joined[columns].values])
        y = joined.realized.values
        if len(y) > x.shape[1] and np.linalg.matrix_rank(x) == x.shape[1]:
            beta = np.linalg.lstsq(x, y, rcond=None)[0]
            residual = y - x @ beta
            rss = residual @ residual
            tss = np.sum((y - y.mean()) ** 2)
            stderr = np.sqrt(rss / (len(y) - x.shape[1]) * np.linalg.inv(x.T @ x)[0, 0])
            resid_sd = residual.std(ddof=1)
            stats[4:] = (
                100 * beta[0],
                beta[0] / stderr if stderr > 0 else np.nan,
                100 * (1 - rss / tss) if tss else np.nan,
                np.sqrt(12) * beta[0] / resid_sd if resid_sd > 0 else np.nan,
            )
        out.loc[weighting, model] = stats
    return out


def write_tables(outdir, predictions, importance, panel, monthly, legs, turnover):
    """Write complete CSV, PNG, PDF and LaTeX includes for each paper table."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fixed = fixed_portfolio_returns(panel, predictions)
    fixed.to_csv(outdir / "fixed_portfolio_monthly.csv", index=False)
    tables = {
        1: accuracy(predictions),
        3: comparison(predictions),
        4: macro_importance(importance),
        5: fixed_accuracy(fixed),
        7: performance(legs),
        8: risk_analysis(legs, turnover, monthly),
    }
    for number, frame in tables.items():
        stem = f"table_{number:02d}"
        frame.to_csv(outdir / (stem + ".csv"))
        render_table(number, frame, outdir / stem)
    return tables
