"""Independent mean-cost identity for checking the unified monthly engine.

Sally Cheng originally developed the Table 8 average-cost analysis. These
helpers preserve its return and turnover reconciliation as a numerical check,
not a separate publication or analysis pipeline. When months match, its
linear arithmetic-mean identity must equal the monthly engine exactly.
"""

import numpy as np
import pandas as pd

COST_GRID = (0, 5, 10, 25, 50)
PERIODS = {"original": "1987–2016", "update": "2017–2025"}
WEIGHTS = {"VW": "Value weighted", "EW": "Equal weighted"}
WEIGHTING_NOTE = "All returns are monthly percentages. Drag is in percentage points."
MODEL_LABELS = {
    "OLS-3": "OLS-3+H",
    "ENet": "ENet+H",
    "GLM": "GLM+H",
    "GBRT": "GBRT+H",
}
FIELDS = [
    "model",
    "weighting",
    "mean_ret_pct",
    "turnover_pct",
    "months",
    "turnover_months",
]


def estimate(table, turnover_units, cost_grid=COST_GRID):
    """Apply a proportional charge to each strategy's reported average turnover."""
    has_full = "full_turnover_pct" in table.columns
    table = table[FIELDS + (["full_turnover_pct"] if has_full else [])].copy()
    if table.duplicated(["model", "weighting"]).any():
        raise ValueError("Table 8 contains duplicate model and weighting pairs")
    if not table.weighting.isin(WEIGHTS).all():
        raise ValueError("Expected VW and EW weighting labels")
    if turnover_units not in ("one-way", "buys-plus-sells"):
        raise ValueError("Unknown turnover convention")
    columns = ["mean_ret_pct", "turnover_pct", "months", "turnover_months"] + (
        ["full_turnover_pct"] if has_full else []
    )
    for name in columns:
        table[name] = pd.to_numeric(table[name], errors="raise")
    if not np.isfinite(table[columns]).all().all():
        raise ValueError(
            "Average returns, turnover and observation counts must be finite"
        )
    if (
        table.turnover_pct.lt(0).any()
        or table[["months", "turnover_months"]].le(0).any().any()
        or table[["months", "turnover_months"]].mod(1).ne(0).any().any()
    ):
        raise ValueError(
            "Expected nonnegative turnover and positive observation counts"
        )
    table = table.rename(
        columns={"mean_ret_pct": "mean_gross_pct", "months": "return_months"}
    )
    table.model = table.model.replace(MODEL_LABELS)
    converted = table.turnover_pct * (2 if turnover_units == "one-way" else 1)
    if has_full:
        if table.full_turnover_pct.lt(0).any() or not np.allclose(
            table.full_turnover_pct, converted, rtol=0, atol=1e-8
        ):
            raise ValueError(
                "full_turnover_pct disagrees with the declared turnover convention"
            )
        table["total_traded_pct"] = table.full_turnover_pct
    else:
        table["total_traded_pct"] = converted
    # Turnover is in percent of capital and returns are in percent per month.
    table["break_even_bps"] = 10_000 * table.mean_gross_pct.div(
        table.total_traded_pct.where(
            table.total_traded_pct.gt(0) & table.mean_gross_pct.ge(0)
        )
    )
    from gkx_costs import parse_cost_grid

    result = table.merge(
        pd.DataFrame({"cost_bps": parse_cost_grid(cost_grid)}), how="cross"
    )
    result["est_cost_drag_pp"] = result.total_traded_pct * result.cost_bps / 10_000
    result["est_mean_net_pct"] = result.mean_gross_pct - result.est_cost_drag_pp
    result["mean_return_rank"] = (
        result.groupby(["weighting", "cost_bps"])["est_mean_net_pct"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    return result


def comparison_table(scenarios):
    summary = scenarios.loc[scenarios.cost_bps.eq(0)].copy()
    summary = summary.rename(columns={"mean_return_rank": "gross_rank"})
    summary = summary[
        [
            "period",
            "weighting",
            "model",
            "mean_gross_pct",
            "total_traded_pct",
            "break_even_bps",
            "gross_rank",
            "return_months",
            "turnover_months",
        ]
    ]
    keys = ["period", "weighting", "model"]
    for bps in COST_GRID[1:]:
        sample = scenarios.loc[scenarios.cost_bps.eq(bps)]
        values = sample[keys + ["est_mean_net_pct", "mean_return_rank"]].rename(
            columns={
                "est_mean_net_pct": f"net_{bps}_bps_pct",
                "mean_return_rank": f"rank_{bps}_bps",
            }
        )
        summary = summary.merge(values, on=keys, validate="one_to_one")
    return summary.sort_values(
        ["period", "weighting", "rank_50_bps", "model"], ignore_index=True
    )
