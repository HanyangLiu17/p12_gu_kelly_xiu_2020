"""Render monthly cost tables and figures from the analysis outputs."""

from html import escape

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from gkx_average_costs import COST_GRID, MODEL_LABELS, WEIGHTS
from gkx_cost_inputs import MODELS, PERIODS, WEIGHTINGS

COLORS = dict(zip(MODELS, ("#506784", "#bd6732", "#2c846e", "#653a92"), strict=True))
FIGURES = (
    "net_sharpe_sensitivity.png",
    "cumulative_wealth.png",
    "turnover_performance.png",
)


def _label(model):
    return MODEL_LABELS.get(model, model)


def _axes(title, metadata):
    figure = Figure(figsize=(11, 7.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2, squeeze=False)
    for i, period in enumerate(PERIODS):
        first, last = metadata["periods"][period]
        for j, weighting in enumerate(WEIGHTINGS):
            ax = axes[i, j]
            ax.set_title(
                f"{first[:7]} to {last[:7]} | {WEIGHTS[weighting]}", fontsize=10
            )
            ax.grid(alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
    if metadata["fixture"]:
        sample = "SYNTHETIC TEST DATA"
    elif metadata.get("result_status") == "preview":
        sample = f"PROVISIONAL HISTORICAL PREVIEW | {metadata['profile']}"
    else:
        sample = f"Historical | {metadata['profile']}"
    figure.suptitle(f"{title}\n{sample}", fontsize=14)
    return figure, axes


def _figures(output, summary, paths, comparison, metadata):
    fig, axes = _axes("Annualized net Sharpe across trading costs", metadata)
    for i, period in enumerate(PERIODS):
        for j, weighting in enumerate(WEIGHTINGS):
            ax = axes[i, j]
            data = summary[summary.period.eq(period) & summary.weighting.eq(weighting)]
            for model in MODELS:
                part = data[data.model.eq(model)].sort_values("cost_bps")
                ax.plot(
                    part.cost_bps,
                    part.net_sharpe,
                    color=COLORS[model],
                    marker="o",
                    ms=3,
                    label=_label(model),
                )
            ax.axhline(0, color="#777777", lw=0.8)
            ax.set_xticks(COST_GRID)
            ax.set_xlabel("Cost per dollar traded (bps)")
            ax.set_ylabel("Annualized Sharpe")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncol=4)
    fig.savefig(output / FIGURES[0], dpi=160)

    fig, axes = _axes("Illustrative compounded wealth: zero cost vs 25 bps", metadata)
    for i, period in enumerate(PERIODS):
        for j, weighting in enumerate(WEIGHTINGS):
            ax = axes[i, j]
            data = paths[paths.period.eq(period) & paths.weighting.eq(weighting)]
            comparable = data.loc[data.comparable, "target_date"]
            for model in MODELS:
                for bps, style in [(0, "-"), (25, "--")]:
                    part = data[
                        data.model.eq(model) & data.cost_bps.eq(bps)
                    ].sort_values("target_date")
                    if not comparable.empty:
                        # Plot the same unit capital before the first included return.
                        x = [
                            comparable.min() - pd.offsets.MonthEnd(1),
                            *part.loc[
                                part.target_date.ge(comparable.min()), "target_date"
                            ],
                        ]
                        y = [
                            1.0,
                            *part.loc[part.target_date.ge(comparable.min()), "wealth"],
                        ]
                        ax.plot(
                            x,
                            y,
                            color=COLORS[model],
                            ls=style,
                            lw=1.2,
                            label=_label(model) if bps == 0 else "_nolegend_",
                        )
            ax.axhline(1, color="#888888", lw=0.6)
            ax.set_yscale("log")
            ax.set_ylabel("Wealth (initial value = 1; log scale)")
            ax.tick_params(axis="x", labelrotation=25)
            if data.loc[data.comparable, "wealth"].isna().any():
                ax.text(
                    0.02,
                    0.02,
                    "Path stops at gap / invalid wealth",
                    transform=ax.transAxes,
                    fontsize=8,
                    color="#555555",
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D

    fig.legend(
        handles
        + [
            Line2D([], [], color="#444444", ls="-"),
            Line2D([], [], color="#444444", ls="--"),
        ],
        labels + ["0 bps", "25 bps"],
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(output / FIGURES[1], dpi=160)

    fig, axes = _axes("Turnover and gross return on the matched calendar", metadata)
    for i, period in enumerate(PERIODS):
        for j, weighting in enumerate(WEIGHTINGS):
            ax = axes[i, j]
            data = comparison[
                comparison.period.eq(period) & comparison.weighting.eq(weighting)
            ]
            for _, row in data.iterrows():
                ax.scatter(
                    100 * row.mean_traded_fraction,
                    100 * row.mean_gross,
                    color=COLORS[row.model],
                    s=45,
                    label=_label(row.model),
                    marker="o" if row.family == "Neural network" else "s",
                )
            ax.axhline(0, color="#888888", lw=0.6)
            ax.set_xlabel("Buys plus sells / reference capital (%)")
            ax.set_ylabel("Mean gross monthly return (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(output / FIGURES[2], dpi=160)


def _table(summary, period, weighting):
    data = summary.loc[
        summary.period.eq(period) & summary.weighting.eq(weighting)
    ].copy()
    data["model"] = data.model.map(_label)
    for field in [
        "mean_traded_fraction",
        "mean_gross",
        "mean_cost_drag",
        "mean_net",
        "max_drawdown",
        "cumulative_net",
    ]:
        data[field] *= 100
    cols = {
        "model": "Model",
        "cost_bps": "Cost (bps)",
        "common_months": "Months",
        "mean_traded_fraction": "Traded (%)",
        "mean_gross": "Gross/month (%)",
        "mean_cost_drag": "Drag (pp/month)",
        "mean_net": "Net/month (%)",
        "net_sharpe": "Net Sharpe",
        "max_drawdown": "Max DD (%)",
        "cumulative_net": "Cumulative net (%)",
        "break_even_bps": "Break-even (bps)",
        "net_sharpe_rank": "Sharpe rank",
        "path_status": "Path status",
    }
    return data[list(cols)].rename(columns=cols).sort_values(["Cost (bps)", "Model"])


def _markdown_table(frame):
    def fmt(value):
        if pd.isna(value):
            return "n.a."
        return f"{value:.3f}" if isinstance(value, (float, np.floating)) else str(value)

    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "| " + " | ".join("---" for _ in frame.columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(fmt(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def write_results(output, summary, paths, comparison, metadata):
    """Create local HTML/Markdown, data-backed charts and descriptive captions."""
    _figures(output, summary, paths, comparison, metadata)
    if metadata["fixture"]:
        warning = "SYNTHETIC DEMONSTRATION ONLY. These are constructed test returns; no historical result has been calculated."
    elif metadata.get("result_status") == "preview":
        warning = "PROVISIONAL HISTORICAL PREVIEW ONLY. The replication inputs are an earlier run; regenerate with the agreed final handoff before reporting final findings."
    else:
        warning = (
            "Historical portfolio-level analysis using saved out-of-sample forecasts."
        )
    intro = [
        warning,
        "OLS-3+H, ENet+H, NN3 and NN4 were selected ex ante for this extension from the published paper's high/low portfolio Sharpe comparison. Rankings are descriptive, not a new model-selection exercise.",
        "The cost grid is 0, 5, 10, 25 and 50 bps per dollar bought or sold. Costs use a fixed pre-cost trading path with one dollar long and one dollar short per unit of reference capital. No financing, short-borrow or price-impact model is included.",
        f"Source: {metadata['source_ref']}; profile: {metadata['profile']}. Reported turnover convention: {metadata['turnover_units']}; total-traded multiplier: {metadata['total_traded_multiplier']:g}.",
        "Every model, weighting and cost rate uses the same paired months within each sample. Zero-cost rows preserve the original gross observations in the monthly file. Means/Sharpe use only common months. A gap inside the common window or a nonpositive wealth factor makes whole-window cumulative performance and drawdown unavailable; no missing return is imputed.",
        "Sharpe uses sqrt(12) times the mean divided by sample standard deviation. Wealth compounds 1 + the excess-return spread after costs, starting at 1; these are illustrative fixed-exposure strategy returns. Max DD is a fractional peak-to-trough loss; the CSV also includes the paper's cumulative log-return drawdown. Break-even concerns arithmetic mean return, not terminal wealth or statistical significance.",
        f"Upstream Table 8 reconciliation: {metadata['table8_checks_passed']}/{metadata['table8_checks_total']} checks passed. All nine input hashes are in cost_run_summary.json. Where supplied, full_turnover is used directly after checking it against the declared one-way/two-way convention and the full-turnover Table 8 means.",
    ]
    for period, counts in metadata.get("flat_signal_months", {}).items():
        flat = ", ".join(f"{_label(model)}: {n}" for model, n in counts.items() if n)
        if flat:
            intro.append(
                f"{period.capitalize()} flat-forecast months ({flat}). The upstream strategy uses deterministic tie-breaking; these months do not demonstrate cross-sectional predictive skill. They remain in the pre-specified fixed-strategy comparison."
            )
    md = ["# Monthly transaction-cost analysis", "", *[p + "\n" for p in intro]]
    html = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>GKX monthly transaction costs</title>",
        "<style>body{font:15px/1.55 system-ui,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#203040}table{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}th,td{border-bottom:1px solid #ddd;padding:6px;text-align:right}th{background:#edf3f5}section{overflow-x:auto}img{width:100%;height:auto}figcaption{color:#4a5965}strong{color:#203040}</style></head><body><h1>Monthly transaction-cost analysis</h1>",
    ]
    html.extend(f"<p>{escape(p)}</p>" for p in intro)
    captions = (
        "Net Sharpe ratios use identical months at each cost level. Different slopes show the combined effect of trading intensity and variation in net returns.",
        "Illustrative wealth from the observed common window at 0 and 25 bps. A curve stops at an internal missing month or invalid wealth; omitted path statistics are not zero.",
        "Each point is one model in a fixed sample/weighting. Squares denote linear models, circles neural networks. Four selected models support a descriptive comparison only, not a causal statement about complexity.",
    )
    for name, caption in zip(FIGURES, captions, strict=True):
        md += [f"![{caption}]({name})", "", caption, ""]
        html.append(
            f'<figure><img src="{name}" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>'
        )
    for period in PERIODS:
        for weighting in WEIGHTINGS:
            table = _table(summary, period, weighting)
            heading = f"{period.capitalize()} | {WEIGHTS[weighting]}"
            n = metadata["common_months"][period]
            expected = int(
                summary.loc[summary.period.eq(period), "expected_months"].iloc[0]
            )
            text = f"Common months: {n}/{expected}. Returns are monthly percentages; all missing path metrics are shown as unavailable."
            md += [f"## {heading}", "", text, "", _markdown_table(table), ""]
            html += [
                f"<h2>{escape(heading)}</h2>",
                f"<p>{escape(text)}</p><section>",
                table.to_html(
                    index=False, border=0, float_format="%.3f", na_rep="n.a."
                ),
                "</section>",
            ]
    downloads = [
        "cost_monthly.csv",
        "cost_summary.csv",
        "cost_paths.csv",
        "turnover_performance.csv",
        "turnover_return_association.csv",
        "flat_signal_diagnostic.csv",
        "table8_reconciliation.csv",
        "cost_run_summary.json",
    ]
    md += [
        "## Machine-readable outputs",
        "",
        *[f"- [{name}]({name})" for name in downloads],
        "",
    ]
    html += [
        "<h2>Machine-readable outputs</h2><ul>",
        *[f'<li><a href="{name}">{name}</a></li>' for name in downloads],
        "</ul></body></html>",
    ]
    (output / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    (output / "RESULTS.html").write_text("\n".join(html), encoding="utf-8")
