"""Transaction-cost extension on the existing GKX high-minus-low portfolios.

Units are decimal returns and dollars bought plus sold per dollar of strategy
capital. One dollar long and one dollar short imply two dollars gross exposure.
The first unobserved rebalance is missing. Fees never alter the forecasts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from settings import ORIGINAL_END_YEAR

from .models import MODEL_NAMES


def parse_cost_grid(value):
    """Accept nonnegative bps per dollar traded and require the zero-cost control."""
    tokens = value.split(",") if isinstance(value, str) else value
    grid = tuple(sorted(set(float(x) for x in tokens)))
    if not grid or grid[0] != 0 or len(grid) < 2 or not np.isfinite(grid).all():
        raise ValueError("Use at least two distinct, finite, nonnegative costs including 0 bps")
    return grid


def monthly_costs(legs, turnover, cost_grid, *, debug=False):
    """Use the same calendar for every model and both weighting schemes in every scenario."""
    grid = parse_cost_grid(cost_grid)
    spread = legs.loc[
        legs.decile.eq(11) & legs.model.isin(MODEL_NAMES[1:]),
        ["date", "model", "weighting", "realized"],
    ].rename(columns={"realized": "gross"})
    keys = ["date", "model", "weighting"]
    series = spread.merge(
        turnover[keys + ["turnover"]], on=keys, how="left", validate="one_to_one"
    )
    if series.turnover.dropna().lt(0).any():
        raise ValueError(
            "Turnover must be total purchases plus sales, in nonnegative fractions"
        )
    if series.empty:
        raise ValueError("No long-short portfolios available")
    valid = np.isfinite(series.gross) & np.isfinite(series.turnover)
    pairs = series[["model", "weighting"]].drop_duplicates()
    complete = valid.groupby(series.date).sum().eq(len(pairs))
    series["comparable"] = series.date.map(complete)
    series["period"] = (
        "Synthetic"
        if debug
        else np.where(series.date.dt.year <= ORIGINAL_END_YEAR, "Original", "Update")
    )
    monthly = series.merge(pd.DataFrame({"cost_bps": grid}), how="cross")
    monthly["fee"] = monthly.turnover * (monthly.cost_bps / 10000)
    # Zero cost recovers the raw baseline even when no previous weights are available.
    monthly.loc[monthly.cost_bps.eq(0), "fee"] = 0.0
    monthly["net"] = monthly.gross - monthly.fee
    return monthly.sort_values(
        ["period", "weighting", "model", "cost_bps", "date"], ignore_index=True
    )


def summarize_costs(monthly):
    """Summarize common months; an internal gap/insolvency invalidates a full wealth path."""
    groups = ["period", "weighting", "model", "cost_bps"]
    rows, paths = [], []
    for key, part in monthly.groupby(groups, sort=False):
        valid = part.loc[part.comparable].sort_values("date")
        r, g, t = valid.net, valid.gross, valid.turnover
        wealth = pd.Series(np.nan, index=valid.index, dtype=float)
        drawdown = np.nan
        if len(valid):
            # The first common month is the inception date; wealth never bridges a missing month.
            ordinal = valid.date.dt.to_period("M").astype("int64")
            usable = ((ordinal.diff().fillna(1) == 1) & (1 + r > 0)).cummin()
            wealth.loc[usable] = (1 + r.loc[usable]).cumprod()
            if usable.all():
                peak = wealth.cummax().clip(lower=1.0)
                drawdown = (1 - wealth / peak).max()
            paths.append(
                pd.DataFrame(
                    {
                        "date": valid.date,
                        "wealth": wealth,
                        "period": key[0],
                        "weighting": key[1],
                        "model": key[2],
                        "cost_bps": key[3],
                    }
                )
            )
        avg, sd, trade = r.mean(), r.std(ddof=1), t.mean()
        breakeven = 10000 * g.mean() / trade if trade > 0 and g.mean() >= 0 else np.nan
        rows.append(
            (
                *key,
                len(valid),
                len(part),
                valid.date.min(),
                valid.date.max(),
                trade,
                g.mean(),
                avg,
                np.sqrt(12) * avg / sd if sd > 0 else np.nan,
                drawdown,
                wealth.iloc[-1] - 1 if len(wealth) else np.nan,
                breakeven,
            )
        )
    summary = pd.DataFrame(
        rows,
        columns=[
            *groups,
            "months_used",
            "months_available",
            "first",
            "last",
            "traded_fraction",
            "mean_gross",
            "mean_net",
            "annual_sharpe",
            "max_drawdown",
            "cumulative_net",
            "break_even_bps",
        ],
    )
    summary["sharpe_rank"] = summary.groupby(
        ["period", "weighting", "cost_bps"]
    ).annual_sharpe.rank(ascending=False, method="min")
    path = (
        pd.concat(paths, ignore_index=True)
        if paths
        else pd.DataFrame(columns=["date", "wealth", *groups])
    )
    return summary, path


def family(name):
    if name.startswith("NN"):
        return "Neural network"
    if name in {"RF", "GBRT"}:
        return "Trees"
    return "Linear / additive"


def _save(fig, folder, name):
    for fmt in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{fmt}", dpi=130, facecolor="white")
    fig.clear()


def write_cost_exhibits(folder, legs, turnover, grid, *, debug):
    """Write machine-readable scenarios, a comparison table and three economic figures."""
    folder = Path(folder)
    monthly = monthly_costs(legs, turnover, grid, debug=debug)
    summary, paths = summarize_costs(monthly)
    summary["family"] = summary.model.map(family)
    depth = pd.to_numeric(
        summary.model.str.extract(r"^NN([1-5])$", expand=False), errors="coerce"
    )
    summary["nn_depth"] = depth.astype("Int64")
    monthly.to_csv(folder / "cost_monthly.csv", index=False)
    summary.to_csv(folder / "cost_summary.csv", index=False)
    paths.to_csv(folder / "cost_paths.csv", index=False)
    control = summary.loc[summary.cost_bps.eq(0)].copy()
    control.to_csv(folder / "cost_complexity.csv", index=False)
    sensitivity = summary[
        ["period", "weighting", "model", "cost_bps", "mean_net", "annual_sharpe", "sharpe_rank"]
    ]
    sensitivity.to_csv(folder / "cost_sensitivity.csv", index=False)
    scenarios = sorted(summary.cost_bps.unique())
    shown = 10 if 10 in scenarios else scenarios[1]
    periods = [p for p in ("Synthetic", "Original", "Update") if p in set(summary.period)]
    label = "Synthetic stock panel" if debug else "Historical equity-universe evaluation"
    # Table rows compare precisely the same observations as the zero-cost baseline.
    spec = summary.loc[summary.cost_bps.eq(shown)]
    fig = Figure(figsize=(12, 2.0 + 0.24 * len(spec)), layout="constrained")
    ax = fig.subplots()
    ax.axis("off")
    names = [
        "Period",
        "Wt",
        "Model",
        "Months",
        "Traded %",
        "Gross %",
        "Net %",
        "SR",
        "DD %",
        "BE bps",
        "Rank",
    ]

    def fmt(x, factor=1):
        return f"{x*factor:.2f}" if np.isfinite(x) else "—"

    body = [
        [
            q.period,
            q.weighting,
            q.model,
            q.months_used,
            fmt(q.traded_fraction, 100),
            fmt(q.mean_gross, 100),
            fmt(q.mean_net, 100),
            fmt(q.annual_sharpe),
            fmt(q.max_drawdown, 100),
            fmt(q.break_even_bps),
            fmt(q.sharpe_rank),
        ]
        for q in spec.itertuples()
    ]
    table = ax.table(
        cellText=body, colLabels=names, cellLoc="right", loc="center", bbox=[0, 0, 1, 0.92]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    ax.set_title(
        f"Trading costs and H−L performance at {shown:g} bps per dollar traded\n"
        f"{label} · mean returns are monthly; break-even uses arithmetic mean return",
        fontsize=13,
    )
    _save(fig, folder, "cost_summary")

    colors = {"Neural network": "#276c97", "Trees": "#d4873b", "Linear / additive": "#688272"}
    fig = Figure(figsize=(10, 3.5 * len(periods)), layout="constrained")
    axes = fig.subplots(len(periods), 2, squeeze=False)
    for i, period in enumerate(periods):
        for j, weighting in enumerate(("VW", "EW")):
            sample = control[(control.period == period) & (control.weighting == weighting)]
            ax = axes[i, j]
            for f, color in colors.items():
                subset = sample[
                    (sample.family == f)
                    & sample.traded_fraction.notna()
                    & sample.mean_gross.notna()
                ]
                ax.scatter(
                    subset.traded_fraction * 100,
                    subset.mean_gross * 100,
                    color=color,
                    s=25,
                    label=f,
                )
                for row in subset.itertuples():
                    ax.annotate(
                        row.model,
                        (100 * row.traded_fraction, 100 * row.mean_gross),
                        xytext=(2, 3),
                        textcoords="offset points",
                        fontsize=6,
                    )
            ax.set(
                title=f"{period} · {weighting}",
                xlabel="Mean monthly purchases + sales (% of capital)",
                ylabel="Gross mean return (% per month)",
            )
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Turnover and gross performance by model family · NN1–NN5 denote depth")
    _save(fig, folder, "cost_complexity")

    fig = Figure(figsize=(11, 3.5 * len(periods)), layout="constrained")
    axes = fig.subplots(len(periods), 2, squeeze=False)
    for i, period in enumerate(periods):
        for j, weighting in enumerate(("VW", "EW")):
            ax = axes[i, j]
            group = summary[(summary.period == period) & (summary.weighting == weighting)]
            for model, part in group.groupby("model"):
                ax.plot(part.cost_bps, part.mean_net * 100, label=model, linewidth=1.2)
            ax.axhline(0, color="#55606a", linewidth=0.65)
            ax.set(
                title=f"{period} · {weighting}",
                xlabel="Cost per dollar traded (bps)",
                ylabel="Net mean return (% per month)",
            )
            if i == 0 and j == 1:
                ax.legend(fontsize=6, ncol=3)
    fig.suptitle("Sensitivity of forecast-sorted portfolios to execution costs")
    _save(fig, folder, "cost_sensitivity")

    fig = Figure(figsize=(11, 3.4 * len(periods)), layout="constrained")
    axes = fig.subplots(len(periods), 2, squeeze=False)
    for i, period in enumerate(periods):
        for j, weighting in enumerate(("VW", "EW")):
            ax = axes[i, j]
            sample = paths[
                (paths.model == "NN3")
                & (paths.period == period)
                & (paths.weighting == weighting)
            ]
            for rate, part in sample.groupby("cost_bps"):
                ax.plot(part.date, part.wealth, label=f"{rate:g} bps")
            ax.axhline(1, color="#55606a", linewidth=0.65)
            ax.set(
                title=f"{period} · {weighting}",
                xlabel="Return month",
                ylabel="Wealth per $1 of capital",
            )
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    fig.suptitle("NN3 H−L wealth at fixed cost scenarios · all models are in the CSV")
    _save(fig, folder, "cost_paths")
