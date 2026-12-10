"""Append a full-calendar, independent Table 1 comparison to the reviewed course paper."""

import json
import sys
from pathlib import Path

import pandas as pd

from handoff import MODELS, ROOT

sys.path.insert(0, str(ROOT / "src"))
from gkx_review import build_review


def appendix(team):
    from gkx_report import _latex

    grid = pd.read_csv(team / "comparison/table_01_comparison.csv")
    scores = grid[grid.universe.eq("all")].set_index(
        ["period", "model"], verify_integrity=True
    )
    expected = {
        (period, model) for period in ("original", "update") for model in MODELS
    }
    if set(scores.index) != expected:
        raise ValueError("Expected two periods and 13 model rows in the comparison")
    meta = json.loads((team / "manifest.json").read_bytes())
    periods = meta["ivonne"]["periods"]
    order = ("original", "update")
    labels = [
        f"{periods[k]['first_return']} to {periods[k]['last_return']}" for k in order
    ]
    lines = [
        r"\section*{Independent replication cross-check}",
        r"The main exhibits use Ivonne Li's replication. This appendix compares it with Jiarui Feng's independently fitted models. Both studies pool squared stock-return forecast errors against a zero forecast. They use their own eligible securities.",
        r"\begin{table}[htbp]\centering\small",
        r"\caption{All-stock out-of-sample $R^2$ in percent. Jerry's month counts show prediction coverage. A dash denotes an incomplete period. A star flags at least one selected fit that reached its iteration cap.}",
        r"\begin{tabular}{lrrrrrrr}\toprule",
        r"& \multicolumn{4}{c}{"
        + labels[0]
        + r"} & \multicolumn{3}{c}{"
        + labels[1]
        + r"} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}",
        r"Model & Paper & Ivonne & Jerry & Months & Ivonne & Jerry & Months \\ \midrule",
    ]

    def score(x):
        return f"{x:.3f}" if pd.notna(x) else r"\textemdash{}"

    for model in MODELS:
        cols = [_latex(model), score(scores.loc[("original", model), "paper_r2_pct"])]
        for period in order:
            row = scores.loc[(period, model)]
            months, full = row.jerry_months, periods[period]["forecast_months"]
            jerry = score(row.jerry_r2_pct) if months == full else r"\textemdash{}"
            if (
                pd.notna(row.jerry_r2_pct)
                and months == full
                and row.jerry_unconverged_selected_fits > 0
            ):
                jerry += r"$^{*}$"
            cols.extend(
                [
                    score(row.ivonne_r2_pct),
                    jerry,
                    f"{int(months) if pd.notna(months) else 0}/{full}",
                ]
            )
        lines.append(" & ".join(cols) + r" \\")
    lines.extend([r"\bottomrule\end{tabular}\end{table}"])
    if meta["jerry"].get("type") == "interim":
        lines.append(
            "Jerry's interim table archive was created "
            + _latex(meta["jerry"]["created_utc"])
            + ". The archive predates subsequent scheduler updates."
        )
    for period in order:
        rf = scores.loc[(period, "RF")]
        if pd.notna(rf.jerry_stock_months):
            lines.append(
                f"The {period} RF rows cover {int(rf.ivonne_stock_months):,} Ivonne and {int(rf.jerry_stock_months):,} Jerry stock-months."
            )
    lines.append(
        "The comparison CSV retains the period, universe, coverage and precision used for each cell. The transaction-cost study uses Ivonne's portfolios."
    )
    return "\n\n".join(lines)


def render(team, publication, destination, fee_grid):
    meta = json.loads((team / "manifest.json").read_bytes())
    source = json.loads((publication / "run_summary.json").read_bytes())
    if any(
        meta["ivonne"][key] != source[key] for key in ("sample", "profile", "periods")
    ):
        raise ValueError("Joint report and main-paper sources differ")
    costs = meta.get("transaction_costs", {})
    if costs.get("cost_bps") != [float(v) for v in fee_grid.split(",")]:
        raise ValueError("Joint report and extension fee grid differ")
    build_review(publication, destination, cost_bps=fee_grid, appendix=appendix(team))
