"""Transaction-cost extension on GKX long-short decile portfolios.

Evaluates net-of-cost performance across proportional trading cost scenarios
(default 0, 5, 10, 25, 50 bps per dollar traded) using full two-way traded
dollars per dollar of strategy capital.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from gkx_exhibits import MODEL_ORDER, maximum_drawdown

matplotlib.use("Agg")
from matplotlib import pyplot as plt

DEFAULT_COST_GRID = (0.0, 5.0, 10.0, 25.0, 50.0)
COST_PLOT_MODELS = ("OLS-3", "PLS", "PCR", "ENet", "GLM", "RF", "GBRT", "NN3", "NN4")
DISPLAY_LABELS = {"ENet": "ENet+H", "GLM": "GLM+H", "GBRT": "GBRT+H"}


def parse_cost_grid(cost_grid=DEFAULT_COST_GRID):
    """Validate distinct nonnegative cost levels in bps, including the 0 bps control."""
    values = tuple(sorted({float(x) for x in cost_grid}))
    if (
        len(values) < 2
        or values[0] != 0.0
        or not np.isfinite(values).all()
        or any(v < 0 for v in values)
    ):
        raise ValueError(
            "Provide at least two finite nonnegative cost levels in bps including 0"
        )
    return values


def monthly_net_returns(deciles, turnover, cost_grid=DEFAULT_COST_GRID):
    """Align H-L monthly returns and full two-way turnover across cost scenarios."""
    grid = parse_cost_grid(cost_grid)
    spread = deciles.loc[
        deciles["decile"].eq("H-L"),
        ["target_date", "model", "weighting", "excess_return"],
    ].rename(columns={"excess_return": "gross_return"})
    if spread.empty:
        raise ValueError("No H-L decile returns available for transaction-cost analysis")
    turn_cols = ["target_date", "model", "weighting"]
    turn = turnover.copy()
    if "full_turnover" in turn:
        turn["traded_fraction"] = pd.to_numeric(turn["full_turnover"], errors="coerce")
    elif "turnover" in turn:
        turn["traded_fraction"] = 2.0 * pd.to_numeric(turn["turnover"], errors="coerce")
    else:
        raise ValueError("Turnover table must contain 'full_turnover' or 'turnover'")
    merged = spread.merge(
        turn[[*turn_cols, "traded_fraction"]],
        on=turn_cols,
        how="left",
        validate="one_to_one",
    )
    if merged["traded_fraction"].dropna().lt(0).any():
        raise ValueError("Traded fraction must be nonnegative")
    valid = np.isfinite(merged["gross_return"]) & np.isfinite(merged["traded_fraction"])
    n_pairs = len(merged[["model", "weighting"]].drop_duplicates())
    complete_dates = valid.groupby(merged["target_date"]).sum().eq(n_pairs)
    merged["comparable"] = merged["target_date"].map(complete_dates)
    expanded = merged.merge(pd.DataFrame({"cost_bps": grid}), how="cross")
    expanded["cost_drag"] = expanded["traded_fraction"] * (expanded["cost_bps"] / 10_000.0)
    # Zero-cost control recovers gross return identically.
    expanded.loc[expanded["cost_bps"].eq(0.0), "cost_drag"] = 0.0
    expanded["net_return"] = expanded["gross_return"] - expanded["cost_drag"]
    return expanded.sort_values(
        ["weighting", "model", "cost_bps", "target_date"], ignore_index=True
    )


def summarize_transaction_costs(monthly):
    """Compute gross/net mean, Sharpe, simple drawdown, and break-even bps."""
    rows = []
    ordered = [m for m in MODEL_ORDER if m in set(monthly["model"])] + [
        m for m in monthly["model"].unique() if m not in MODEL_ORDER
    ]
    for weighting in ("VW", "EW"):
        for model in ordered:
            subset = monthly.loc[
                monthly["weighting"].eq(weighting) & monthly["model"].eq(model)
            ]
            if subset.empty:
                continue
            for cost_bps, part in subset.groupby("cost_bps", sort=True):
                valid = part.loc[part["comparable"]].sort_values("target_date")
                if valid.empty:
                    valid = part.loc[
                        np.isfinite(part["net_return"]) & np.isfinite(part["gross_return"])
                    ].sort_values("target_date")
                net = valid["net_return"].to_numpy(dtype=float)
                gross = valid["gross_return"].to_numpy(dtype=float)
                trade = valid["traded_fraction"].to_numpy(dtype=float)
                n_months = len(valid)
                mean_gross = float(np.mean(gross)) if n_months else np.nan
                mean_net = float(np.mean(net)) if n_months else np.nan
                sd_gross = float(np.std(gross, ddof=1)) if n_months > 1 else np.nan
                sd_net = float(np.std(net, ddof=1)) if n_months > 1 else np.nan
                mean_trade = float(np.nanmean(trade)) if n_months else np.nan
                gross_sr = (
                    float(np.sqrt(12) * mean_gross / sd_gross)
                    if np.isfinite(sd_gross) and sd_gross > 0
                    else np.nan
                )
                net_sr = (
                    float(np.sqrt(12) * mean_net / sd_net)
                    if np.isfinite(sd_net) and sd_net > 0
                    else np.nan
                )
                calendar_ok = (
                    n_months > 0
                    and len(
                        pd.date_range(
                            valid["target_date"].min(),
                            valid["target_date"].max(),
                            freq="ME",
                        )
                    )
                    == n_months
                )
                max_dd = (
                    100.0 * maximum_drawdown(net)
                    if calendar_ok
                    else np.nan
                )
                cum_net = (
                    float(np.prod(1.0 + net) - 1.0)
                    if calendar_ok and (1.0 + net > 0).all()
                    else (-1.0 if calendar_ok and (1.0 + net <= 0).any() else np.nan)
                )
                breakeven = (
                    10_000.0 * mean_gross / mean_trade
                    if np.isfinite(mean_trade) and mean_trade > 0 and mean_gross > 0
                    else (0.0 if np.isfinite(mean_gross) and mean_gross <= 0 else np.nan)
                )
                rows.append(
                    {
                        "weighting": weighting,
                        "model": model,
                        "cost_bps": float(cost_bps),
                        "months": n_months,
                        "full_turnover_pct": 100.0 * mean_trade,
                        "gross_mean_pct": 100.0 * mean_gross,
                        "net_mean_pct": 100.0 * mean_net,
                        "gross_sharpe": gross_sr,
                        "net_sharpe": net_sr,
                        "max_drawdown_pct": max_dd,
                        "cumulative_net_return": cum_net,
                        "break_even_bps": breakeven,
                    }
                )
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary["sharpe_rank"] = summary.groupby(["weighting", "cost_bps"])[
            "net_sharpe"
        ].rank(ascending=False, method="min")
    return summary


def write_cost_exhibits(
    deciles, turnover, outdir, label=None, *, cost_grid=DEFAULT_COST_GRID
):
    """Write transaction-cost CSV summaries and a two-panel economic impact figure."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    monthly = monthly_net_returns(deciles, turnover, cost_grid=cost_grid)
    summary = summarize_transaction_costs(monthly)

    table_path = outdir / "table_costs.csv"
    sens_path = outdir / "cost_sensitivity.csv"
    figure_path = outdir / "figure_costs.png"

    summary.to_csv(table_path, index=False)
    summary[
        [
            "weighting",
            "model",
            "cost_bps",
            "full_turnover_pct",
            "net_mean_pct",
            "net_sharpe",
            "break_even_bps",
            "sharpe_rank",
        ]
    ].to_csv(sens_path, index=False)

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(11.5, 4.4), layout="constrained"
    )
    vw = summary.loc[summary["weighting"].eq("VW")]
    shown = [m for m in COST_PLOT_MODELS if m in set(vw["model"])]
    if not shown:
        shown = list(vw["model"].unique())
    palette = plt.get_cmap("tab10").colors
    for idx, model in enumerate(shown):
        sub = vw.loc[vw["model"].eq(model)].sort_values("cost_bps")
        ax_left.plot(
            sub["cost_bps"],
            sub["net_sharpe"],
            marker="o",
            linewidth=1.7,
            color=palette[idx % len(palette)],
            label=DISPLAY_LABELS.get(model, model),
        )
    ax_left.axhline(0.0, color="#424242", linewidth=0.8, linestyle="--")
    ax_left.set(
        title="VW Net Annualized Sharpe vs. Trading Cost",
        xlabel="One-way proportional cost (bps per dollar traded)",
        ylabel="Net annualized Sharpe ratio",
    )
    ax_left.grid(alpha=0.25)
    ax_left.legend(fontsize=7.5, ncol=2, loc="best")

    zero = summary.loc[summary["cost_bps"].eq(0.0)]
    models = [m for m in MODEL_ORDER[1:] if m in set(zero["model"])]
    positions = np.arange(len(models))
    width = 0.38
    vw_be = (
        zero.loc[zero["weighting"].eq("VW")]
        .set_index("model")["break_even_bps"]
        .reindex(models)
        .to_numpy(dtype=float)
    )
    ew_be = (
        zero.loc[zero["weighting"].eq("EW")]
        .set_index("model")["break_even_bps"]
        .reindex(models)
        .to_numpy(dtype=float)
    )
    ax_right.bar(positions - width / 2, np.nan_to_num(vw_be), width, label="VW", color="#17658a")
    ax_right.bar(positions + width / 2, np.nan_to_num(ew_be), width, label="EW", color="#e07a5f")
    ax_right.set_xticks(
        positions, [DISPLAY_LABELS.get(m, m) for m in models], rotation=45, ha="right"
    )
    ax_right.set(
        title="Break-Even Cost by Model (bps per dollar traded)",
        ylabel="Break-even cost (bps)",
    )
    ax_right.grid(axis="y", alpha=0.25)
    ax_right.legend(fontsize=8)

    heading = "Extension: Transaction-Cost Sensitivity of ML Long-Short Portfolios"
    if label:
        heading = f"{heading} | {label}"
    fig.suptitle(heading)
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)
    return {
        "table_costs": table_path,
        "cost_sensitivity": sens_path,
        "figure_costs": figure_path,
    }
