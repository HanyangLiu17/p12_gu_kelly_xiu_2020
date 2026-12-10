"""Render a unified cost study from the generated monthly analysis tables.

Every statistic in the research text and exhibits is computed from the
same tables. This module does not estimate models or a second cost path.
"""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from gkx_exhibits import MODEL_ORDER

MODELS = MODEL_ORDER[1:]
LABELS = {"OLS-3": "OLS-3+H", "ENet": "ENet+H", "GLM": "GLM+H", "GBRT": "GBRT+H"}
FAMILIES = {
    "Simple linear benchmark": ("#38688a", "s"),
    "Regularized / dimension reduction": ("#b56c32", "D"),
    "Nonlinear additive": ("#477d4b", "^"),
    "Tree": ("#89598f", "v"),
    "Neural network": ("#1a797c", "o"),
}
FOCUS = ("OLS-3", "ENet", "NN3", "NN4")
COLORS = dict(zip(FOCUS, ("#466d89", "#b56c32", "#4c938f", "#173f68")))
CHARTS = {
    "turnover_performance": (
        "turnover_performance",
        "Each point is a model; correlations are descriptive across models.",
    ),
    "net_sharpe_sensitivity": (
        "cost_summary",
        "Annualized net Sharpe by model and fee on the matched monthly calendar.",
    ),
    "relative_economic_value": (
        "benchmark_comparison",
        "Monthly net-return advantages over OLS-3 with descriptive paired HAC intervals.",
    ),
    "period_decomposition": (
        "period_decomposition",
        "Update minus original mean net return equals gross return change plus savings in trading costs.",
    ),
    "cumulative_wealth": (
        "cost_paths",
        "Illustrative unit-capital compounding for four paper-selected models at zero and a positive fee.",
    ),
    "flat_signal_performance": (
        "flat_signal_performance",
        "Trading volume conditional on whether all forecasts are identical; labels show month counts.",
    ),
}
OUTPUT_FILES = [
    "extension_section.tex",
    "FINDINGS.md",
    "RESULTS.html",
    *(f"{name}.png" for name in CHARTS),
]


def _label(model):
    return LABELS.get(model, model)


def _order(models):
    available = set(models)
    return [m for m in MODELS if m in available] + sorted(available - set(MODELS))


def _periods(data):
    available = set(data.period)
    return [p for p in ("original", "update") if p in available] + sorted(
        available - {"original", "update"}
    )


def _weights(data):
    return [w for w in ("VW", "EW") if w in set(data.weighting)]


def _fees(summary):
    grid = sorted(summary.cost_bps.unique())
    positive = [c for c in grid if c > 0]
    middle = min(positive, key=lambda c: abs(c - 25)) if positive else 0.0
    return grid, middle, max(grid)


def _figure(rows=1, cols=1, size=(10, 5)):
    fig = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots(rows, cols, squeeze=False)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.16, zorder=0)
    ax.tick_params(labelsize=8)


def _is_fixture(metadata):
    return (
        bool(metadata.get("fixture", False))
        or "synthetic" in str(metadata.get("sample", "")).lower()
    )


def _save(fig, output, name, metadata):
    # Historical charts have captions outside the image, but a detached
    # synthetic figure must not be mistaken for a historical result.
    if _is_fixture(metadata):
        fig.suptitle(
            "Synthetic pipeline check; not historical evidence",
            fontsize=9,
            color="#a04932",
        )
    fig.savefig(output / (name + ".png"), dpi=170, facecolor="white")
    fig.clear()


def _cell(data, period, weighting):
    return data.loc[data.period.eq(period) & data.weighting.eq(weighting)]


def _facets(data, size):
    periods, weights = _periods(data), _weights(data)
    fig, axes = _figure(len(periods), len(weights), size)
    return fig, axes, periods, weights


def _annotate_models(ax, points):
    """Place dense model labels away from neighboring labels and points."""
    canvas = ax.figure.canvas
    canvas.draw()
    renderer = canvas.get_renderer()
    axis_box = ax.get_window_extent(renderer)
    used = []
    point_pixels = ax.transData.transform([(x, y) for _, x, y, _ in points])
    scale = ax.figure.dpi / 72
    # Prefer compact placements, then fan tightly clustered labels out.
    candidates = [
        (dx, dy)
        for step in (5, 9, 14, 20, 27)
        for dx, dy in (
            (step, 0),
            (-step, 0),
            (0, step),
            (0, -step),
            (step, step),
            (-step, step),
            (step, -step),
            (-step, -step),
        )
    ]

    def intersects(a, b):
        return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])

    for (label, x, y, color), (px, py) in zip(points, point_pixels):
        font = 6.8
        width = max(len(label), 3) * font * scale * 0.60
        height = font * scale * 1.13
        ranked = []
        for dx, dy in candidates:
            horizontal = "left" if dx > 0 else "right" if dx < 0 else "center"
            vertical = "bottom" if dy > 0 else "top" if dy < 0 else "center"
            u, v = px + dx * scale, py + dy * scale
            left = (
                u
                if horizontal == "left"
                else u - width if horizontal == "right" else u - width / 2
            )
            bottom = (
                v
                if vertical == "bottom"
                else v - height if vertical == "top" else v - height / 2
            )
            box = (left - 2, bottom - 2, left + width + 2, bottom + height + 2)
            outside = not (
                box[0] >= axis_box.x0
                and box[1] >= axis_box.y0
                and box[2] <= axis_box.x1
                and box[3] <= axis_box.y1
            )
            labels = sum(intersects(box, other) for other in used)
            dots = sum(
                intersects(box, (qx - 4, qy - 4, qx + 4, qy + 4))
                for qx, qy in point_pixels
            )
            score = (
                outside * 1000 + 60 * labels + 15 * dots + abs(dx) * 0.2 + abs(dy) * 0.2
            )
            ranked.append((score, dx, dy, horizontal, vertical, box))
        _, dx, dy, ha, va, box = min(ranked, key=lambda row: row[0])
        used.append(box)
        ax.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=font,
            color=color,
            arrowprops=(
                {"arrowstyle": "-", "color": color, "lw": 0.35}
                if abs(dx) + abs(dy) > 15
                else None
            ),
        )


def _turnover(output, tables, metadata):
    baseline = tables["turnover_performance"]
    associations = tables["turnover_return_association"]
    fig, axes, periods, weights = _facets(baseline, (10, 5.0))
    label_points = {}
    for i, period in enumerate(periods):
        for j, weighting in enumerate(weights):
            ax = axes[i, j]
            part = _cell(baseline, period, weighting)
            points = []
            for _, row in part.iterrows():
                color, marker = FAMILIES.get(row.family, ("#546b79", "o"))
                x, y = 100 * row.mean_traded_fraction, 100 * row.mean_gross
                ax.scatter(x, y, s=34, color=color, marker=marker, zorder=3)
                if pd.notna(x) and pd.notna(y):
                    points.append((row.model, x, y, color))
            label_points[ax] = points
            cor = _cell(associations, period, weighting)
            stat = cor.pearson_turnover_mean_return.iloc[0] if len(cor) else np.nan
            ax.set_title(
                f"{period.capitalize()} / {weighting}: Pearson {stat:.2f}", fontsize=10
            )
            ax.axhline(0, color="#657582", lw=0.7)
            ax.margins(x=0.13, y=0.22)
            ax.set_xlabel("Full turnover (% of reference capital)", fontsize=8)
            ax.set_ylabel("Mean monthly gross return (%)", fontsize=8)
            _style(ax)
    fig.legend(
        [Line2D([], [], color=c, marker=m, ls="") for c, m in FAMILIES.values()],
        list(FAMILIES),
        loc="outside lower center",
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    for ax, points in label_points.items():
        if points:
            _annotate_models(ax, points)
    _save(fig, output, "turnover_performance", metadata)


def _sensitivity(output, tables, metadata):
    summary = tables["cost_summary"]
    fig, axes, periods, weights = _facets(summary, (10, 6.3))
    data = summary.net_sharpe.dropna()
    bound = max(float(data.abs().max()) if len(data) else 0, 0.1)
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    for i, period in enumerate(periods):
        for j, weighting in enumerate(weights):
            ax = axes[i, j]
            part = _cell(summary, period, weighting)
            grid = part.pivot(
                index="model", columns="cost_bps", values="net_sharpe"
            ).reindex(_order(part.model))
            image = ax.imshow(grid.to_numpy(), aspect="auto", cmap="RdBu", norm=norm)
            ax.set_xticks(
                range(len(grid.columns)), [f"{c:g}" for c in grid.columns], fontsize=8
            )
            ax.set_yticks(
                range(len(grid.index)), [_label(m) for m in grid.index], fontsize=7
            )
            ax.set_xlabel("Cost (bps per traded dollar)", fontsize=8)
            ax.set_title(f"{period.capitalize()} / {weighting}", fontsize=10)
            if grid.shape[1] <= 9:
                for row in range(grid.shape[0]):
                    for col in range(grid.shape[1]):
                        value = grid.iat[row, col]
                        if pd.notna(value):
                            ax.text(
                                col,
                                row,
                                f"{value:.2f}",
                                ha="center",
                                va="center",
                                fontsize=6.7,
                                color=(
                                    "white" if abs(value) > 0.60 * bound else "#26313c"
                                ),
                            )
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        shrink=0.8,
        pad=0.02,
        label="Annualized net Sharpe",
    )
    _save(fig, output, "net_sharpe_sensitivity", metadata)


def _benchmark(output, tables, metadata, middle, high):
    data = tables["benchmark_comparison"]
    data = data.loc[data.weighting.eq("VW") & data.model.ne("OLS-3")]
    periods = _periods(data) if len(data) else ["original"]
    fees = list(dict.fromkeys([middle, high]))
    fig, axes = _figure(len(periods), len(fees), (10, 5.3))
    for i, period in enumerate(periods):
        for j, fee in enumerate(fees):
            ax = axes[i, j]
            part = data.loc[data.period.eq(period) & data.cost_bps.eq(fee)].set_index(
                "model"
            )
            part = part.reindex(_order(part.index)).iloc[::-1]
            y = np.arange(len(part))
            ax.scatter(part.net_premium * 100, y, s=22, c="#286d79", zorder=3)
            for yi, (_, row) in zip(y, part.iterrows()):
                if pd.notna(row.ci_lower) and pd.notna(row.ci_upper):
                    ax.plot(
                        [100 * row.ci_lower, 100 * row.ci_upper],
                        [yi, yi],
                        color="#8c9da5",
                        lw=1.2,
                        zorder=2,
                    )
            ax.axvline(0, color="#414d56", ls="--", lw=0.8)
            ax.set_yticks(y, [_label(model) for model in part.index], fontsize=7)
            ax.set_title(f"{period.capitalize()} / {fee:g} bps", fontsize=10)
            ax.set_xlabel("Net premium vs OLS-3 (pp/month)", fontsize=8)
            _style(ax)
    _save(fig, output, "relative_economic_value", metadata)


def _decomposition(output, tables, metadata, middle):
    data = tables["period_decomposition"]
    weights = _weights(data) if len(data) else ["VW"]
    fig, axes = _figure(1, len(weights), (10, 4.5))
    for i, weighting in enumerate(weights):
        ax = axes[0, i]
        part = data.loc[
            data.weighting.eq(weighting) & data.cost_bps.eq(middle)
        ].set_index("model")
        part = part.reindex(_order(part.index)).iloc[::-1]
        if part.empty:
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "Both evaluation periods are needed.",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue
        y = np.arange(len(part))
        ax.barh(
            y - 0.15,
            100 * part.gross_change,
            height=0.27,
            label="Gross return change",
            color="#366d8c",
        )
        ax.barh(
            y + 0.15,
            100 * part.cost_savings,
            height=0.27,
            label="Cost savings",
            color="#d5a450",
        )
        ax.scatter(
            100 * part.net_change,
            y,
            marker="D",
            s=19,
            label="Net change",
            color="#243746",
            zorder=3,
        )
        ax.axvline(0, color="#64717b", lw=0.8)
        ax.set_yticks(y, [_label(m) for m in part.index], fontsize=8)
        ax.set_xlabel("Update minus original (pp/month)", fontsize=8)
        ax.set_title(f"{weighting}, {middle:g} bps", fontsize=10)
        _style(ax)
    h, labels = axes[0, 0].get_legend_handles_labels()
    if h:
        fig.legend(
            h, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8
        )
    _save(fig, output, "period_decomposition", metadata)


def _wealth(output, tables, metadata, middle):
    data = tables["cost_paths"].loc[lambda x: x.weighting.eq("VW")].copy()
    data["target_date"] = pd.to_datetime(data.target_date)
    periods = _periods(data)
    fig, axes = _figure(1, len(periods), (10, 3.1))
    for i, period in enumerate(periods):
        ax = axes[0, i]
        part = data.loc[data.period.eq(period)]
        for model in FOCUS:
            for fee, line in [(0, "-"), (middle, "--")]:
                rows = part.loc[
                    part.model.eq(model) & part.cost_bps.eq(fee)
                ].sort_values("target_date")
                if not rows.comparable.any():
                    continue
                first = rows.loc[rows.comparable, "target_date"].min()
                rows = rows.loc[rows.target_date.ge(first)]
                ax.plot(
                    [first - pd.offsets.MonthEnd(1), *rows.target_date],
                    [1, *rows.wealth],
                    c=COLORS[model],
                    ls=line,
                    lw=1.2,
                )
        ax.axhline(1, color="#657582", lw=0.6)
        ax.set_yscale("log")
        ax.set_title(f"{period.capitalize()} / VW", fontsize=10)
        ax.set_ylabel("Wealth (starts at 1, log scale)", fontsize=8)
        _style(ax)
    fig.legend(
        [
            *(Line2D([], [], color=COLORS[m]) for m in FOCUS),
            Line2D([], [], color="#444", ls="-"),
            Line2D([], [], color="#444", ls="--"),
        ],
        [*(_label(m) for m in FOCUS), "0 bps", f"{middle:g} bps"],
        loc="outside lower center",
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    _save(fig, output, "cumulative_wealth", metadata)


def _flat(output, tables, metadata):
    data = tables["flat_signal_performance"]
    data = data.loc[data.weighting.eq("VW") & data.cost_bps.eq(0)]
    periods = _periods(data) if len(data) else ["original"]
    fig, axes = _figure(1, len(periods), (10, 2.9))
    for i, period in enumerate(periods):
        ax = axes[0, i]
        part = data.loc[data.period.eq(period)]
        models = _order(part.loc[part.flat_signal.eq(True), "model"])
        if not models:
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "No observed flat-signal months.",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue
        y = np.arange(len(models))
        for flag, offset, color, label in [
            (False, -0.17, "#40768a", "Nonflat"),
            (True, 0.17, "#c19a58", "Flat"),
        ]:
            sub = part.loc[part.flat_signal.eq(flag)].set_index("model").reindex(models)
            ax.barh(
                y + offset,
                sub.mean_traded_fraction * 100,
                height=0.30,
                color=color,
                label=label,
            )
            for yi, (_, row) in enumerate(sub.iterrows()):
                if pd.notna(row.mean_traded_fraction):
                    ax.text(
                        100 * row.mean_traded_fraction + 3,
                        yi + offset,
                        f"n={int(row.months)}",
                        va="center",
                        fontsize=7,
                    )
        ax.set_yticks(y, [_label(m) for m in models], fontsize=8)
        ax.margins(x=0.22)
        ax.set_xlabel("Mean full turnover (% of capital)", fontsize=8)
        ax.set_title(f"{period.capitalize()} / VW", fontsize=10)
        _style(ax)
    for ax in axes.flat:
        h, labels = ax.get_legend_handles_labels()
        if h:
            fig.legend(
                h, labels, loc="outside lower center", ncol=2, fontsize=8, frameon=False
            )
            break
    _save(fig, output, "flat_signal_performance", metadata)


def _row(frame, **filters):
    for field, value in filters.items():
        frame = frame.loc[frame[field].eq(value)]
    return frame.iloc[0] if len(frame) == 1 else None


def _fmt(value, decimals=2, multiplier=1):
    return (
        f"{value*multiplier:.{decimals}f}"
        if pd.notna(value) and np.isfinite(value)
        else "n.a."
    )


def _display_table(summary, middle, high, kind, comparison):
    """Construct compact VW display tables; all EW results remain downloadable."""
    data = []
    for model in _order(summary.model):
        fields = {"Model": _label(model)}
        for period in _periods(summary):
            prefix = period.capitalize()[:4]
            zero = _row(summary, period=period, weighting="VW", model=model, cost_bps=0)
            mid = _row(
                summary, period=period, weighting="VW", model=model, cost_bps=middle
            )
            top = _row(
                summary, period=period, weighting="VW", model=model, cost_bps=high
            )
            if zero is None or mid is None or top is None:
                continue
            if kind == "turnover":
                fields.update(
                    {
                        prefix + " turn.": zero.mean_traded_fraction * 100,
                        prefix + " gross": zero.mean_gross * 100,
                        prefix + " SR": zero.gross_sharpe,
                    }
                )
            elif kind == "stress":
                fields.update(
                    {
                        prefix + f" net {middle:g}": mid.mean_net * 100,
                        **(
                            {prefix + f" net {high:g}": top.mean_net * 100}
                            if high != middle
                            else {}
                        ),
                        prefix + f" SR {middle:g}": mid.net_sharpe,
                        prefix + " BE": zero.break_even_bps,
                    }
                )
            elif kind == "benchmark":
                row = _row(
                    comparison,
                    period=period,
                    weighting="VW",
                    model=model,
                    cost_bps=middle,
                )
                if row is None:
                    continue
                fields.update(
                    {
                        prefix + " gross adv.": row.gross_premium * 100,
                        prefix + " extra turn.": row.extra_turnover * 100,
                        prefix + " net adv.": row.net_premium * 100,
                        prefix + " cross": row.relative_break_even_bps,
                    }
                )
        data.append(fields)
    return pd.DataFrame(data)


def _research_text(tables, metadata, middle, high):
    """Generate research narrative directly from evaluated tables."""
    summary = tables["cost_summary"]
    turnover = tables["turnover_performance"]
    assoc = tables["turnover_return_association"]
    bench = tables["benchmark_comparison"]
    decomp = tables["period_decomposition"]
    flat = tables["flat_signal_performance"]
    periods = _periods(summary)
    windows = []
    for period in periods:
        rows = summary.loc[summary.period.eq(period)]
        start = pd.to_datetime(rows.first_common_month).min()
        end = pd.to_datetime(rows.last_common_month).max()
        n = int(rows.common_months.max())
        windows.append(
            f"{period} ({start:%Y-%m} to {end:%Y-%m}, {n} months)"
            if pd.notna(start)
            else f"{period} (no matched months)"
        )
    scope = "; ".join(windows)
    grid = ", ".join(f"{x:g}" for x in sorted(summary.cost_bps.unique()))
    model_count = summary.model.nunique()
    design = [
        "We examine whether the economic gains from return forecasting survive implementation costs. Gu, Kelly, and Xiu (2020) compare predictive accuracy and gross portfolio returns; our fixed-trade stress test measures how much gross performance survives trading and distinguishes absolute profitability from incremental value relative to a simple three-characteristic benchmark.",
        f"The comparison uses {model_count} high-minus-low forecast-sorted strategies, excluding full OLS as in the paper's decile portfolio comparison. Value- and equal-weighted strategies use common monthly calendars: {scope}. We charge {grid} basis points per traded dollar while preserving the original forecasts, holdings, and drift-adjusted transactions.",
        "The fee per unit of reference capital is the fee rate times purchases plus sales, counting long and short positions. Full trading amounts can therefore exceed 100 percent. Unobserved returns or turnover are not zero-filled; the inception month may lack a previous position. Arithmetic mean net return equals mean gross return less the fee rate times mean full turnover on identical dates. The native Table 8 audit checks the source denominators; the average-cost reconciliation tests this identity using the matched dates.",
    ]
    turnover_text = []
    for period in periods:
        cor = _row(assoc, period=period, weighting="VW")
        rows = _cell(turnover, period, "VW")
        simple = _row(rows, model="OLS-3")
        neural = rows.loc[rows.model.str.match(r"NN\d+")]
        if cor is not None:
            turnover_text.append(
                f"For {period} VW, the Pearson and Spearman correlations between mean gross return and full turnover are {_fmt(cor.pearson_turnover_mean_return)} and {_fmt(cor.spearman_turnover_mean_return)}. These are descriptive, across {len(rows)} strategies."
            )
        if simple is not None and not neural.empty:
            vals = neural.set_index("model").mean_traded_fraction.reindex(
                _order(neural.model)
            )
            diff = np.diff(vals.dropna().to_numpy())
            relation = (
                "not monotonic"
                if (diff < 0).any() and (diff > 0).any()
                else "monotonic or constant in this sample"
            )
            turnover_text.append(
                f"{period.capitalize()} OLS-3 trades {_fmt(simple.mean_traded_fraction,1,100)} percent of reference capital per month; the neural-network range is {_fmt(vals.min(),1,100)} to {_fmt(vals.max(),1,100)} percent. Within-network turnover is {relation} across the available depths. Different model families have no single comparable complexity scale."
            )
    stress = []
    for period in periods:
        for weighting in _weights(summary):
            zero = _cell(summary, period, weighting).loc[lambda x: x.cost_bps.eq(0)]
            top = _cell(summary, period, weighting).loc[lambda x: x.cost_bps.eq(high)]
            if zero.empty or top.empty:
                continue
            winners = _order(top.loc[top.mean_net.gt(0), "model"])
            names = (
                "; ".join(_label(m) for m in winners) if 0 < len(winners) <= 3 else ""
            )
            stress.append(
                f"In {period} {weighting}, {int(zero.mean_net.gt(0).sum())} of {int(zero.mean_net.notna().sum())} scored strategies have positive mean gross returns, versus {len(winners)} at {high:g} bps"
                + (f" ({names})." if names else ".")
            )
    for period in periods:
        a = _row(summary, period=period, weighting="VW", model="NN4", cost_bps=middle)
        if a is not None:
            stress.append(
                f"For {period} VW NN4 at {middle:g} bps the net mean is {_fmt(a.mean_net,3,100)} percent per month and the net annualized Sharpe is {_fmt(a.net_sharpe,3)}. The arithmetic-mean absolute break-even fee is {_fmt(a.break_even_bps)} bps."
            )
    incremental = []
    for period in periods:
        b = _row(bench, period=period, weighting="VW", model="NN4", cost_bps=middle)
        if b is not None:
            incremental.append(
                f"In {period} VW, NN4's gross premium relative to OLS-3 is {_fmt(b.gross_premium,3,100)} pp/month for {_fmt(b.extra_turnover,1,100)} percent extra traded capital. At {middle:g} bps, extra fees consume {_fmt(b.extra_cost_drag,3,100)} pp, leaving {_fmt(b.net_premium,3,100)} pp of net premium (paired interval: [{_fmt(b.ci_lower,3,100)}, {_fmt(b.ci_upper,3,100)}] pp)."
            )
            if b.relative_status == "advantage_erodes":
                incremental.append(
                    f"NN4 and OLS-3 would earn the same arithmetic mean net return at {_fmt(b.relative_break_even_bps,2)} bps in {period}."
                )
        emerging = _cell(bench, period, "VW")
        emerging = emerging.loc[
            emerging.cost_bps.eq(middle)
            & emerging.relative_status.eq("advantage_emerges")
        ]
        if len(emerging):
            example = emerging.sort_values("relative_break_even_bps").iloc[0]
            incremental.append(
                f"In {period}, {_label(example.model)} starts behind OLS-3 but trades less, so its mean-return advantage emerges at fees above {_fmt(example.relative_break_even_bps,2)} bps."
            )
        a = _row(summary, period=period, weighting="VW", model="NN4", cost_bps=high)
        b = _row(bench, period=period, weighting="VW", model="NN4", cost_bps=high)
        if a is not None and b is not None and a.mean_net < 0 and b.net_premium > 0:
            incremental.append(
                f"At {high:g} bps in {period}, NN4 earns {_fmt(a.mean_net,3,100)} percent per month in net terms while still outperforming OLS-3 by {_fmt(b.net_premium,3,100)} pp."
            )
    changes = []
    if len(decomp):
        a = _row(decomp, weighting="VW", model="NN4", cost_bps=middle)
        if a is not None:
            changes.append(
                f"At {middle:g} bps, NN4's VW mean net return changes by {_fmt(a.net_change,3,100)} pp/month in the update: {_fmt(a.gross_change,3,100)} pp of gross-return change and {_fmt(a.cost_savings,3,100)} pp of cost savings."
            )
        rows = decomp.loc[decomp.weighting.eq("VW") & decomp.cost_bps.eq(middle)]
        n = int(rows.net_change.notna().sum())
        worse = int(rows.net_change.lt(0).sum())
        if n:
            changes.append(
                f"Across VW models, {worse} of {n} scored strategies have lower average net returns in the update at this same fee."
            )
    risk = []
    for period in periods:
        a = _row(summary, period=period, weighting="VW", model="NN4", cost_bps=middle)
        b = _row(summary, period=period, weighting="VW", model="NN4", cost_bps=0)
        if a is not None and b is not None:
            risk.append(
                f"At {middle:g} bps, {period} NN4's simple maximum drawdown is {_fmt(a.max_drawdown,1,100)} percent, versus {_fmt(b.max_drawdown,1,100)} percent at zero cost."
            )
    limitations = [
        "A flat signal means all eligible stocks receive the same forecast for a month. The portfolio implementation then sorts ties by PERMNO. Its resulting returns reflect this tie-breaking convention rather than cross-sectional forecast information."
    ]
    f = flat.loc[flat.weighting.eq("VW") & flat.cost_bps.eq(0)]
    if periods:
        period = periods[-1]
        a = _row(f, period=period, model="GLM", flat_signal=True)
        b = _row(f, period=period, model="GLM", flat_signal=False)
        if a is not None and b is not None:
            limitations.append(
                f"In {period} VW, GLM trades {_fmt(a.mean_traded_fraction,1,100)} percent on average over {int(a.months)} flat months versus {_fmt(b.mean_traded_fraction,1,100)} percent over {int(b.months)} nonflat months. Group-lasso shrinkage can produce a constant prediction, although the frequency of flat months in this replication merits caution. We retain the common calendar; GLM's cost ranking should be interpreted in light of this portfolio convention."
            )
            a_high = _row(flat, period=period, weighting="VW", model="GLM", cost_bps=high, flat_signal=True)
            b_high = _row(flat, period=period, weighting="VW", model="GLM", cost_bps=high, flat_signal=False)
            if high > 0 and a_high is not None and b_high is not None:
                limitations.append(
                    f"At {high:g} bps, the corresponding mean monthly net returns are {_fmt(a_high.mean_net,3,100)} percent for flat months and {_fmt(b_high.mean_net,3,100)} percent for nonflat months. These conditional estimates describe realized returns under the existing trades."
                )
    limitations += [
        "This proportional fixed-trade experiment does not estimate heterogeneous spreads, market impact, short borrowing, financing costs, or capacity. Equal weighting can be especially exposed to small-stock frictions. Paired intervals use monthly net differences and a fixed HAC lag specification; they are pointwise, descriptive and not adjusted for multiple comparisons. The smaller update sample and replication approximation choices limit interpretation.",
    ]
    # Interpret viability and rankings separately: a low-cost winner does not
    # necessarily have the highest risk-adjusted return under implementation costs.
    for period in periods:
        vw = _cell(summary, period, "VW")
        high_fee = vw.loc[vw.cost_bps.eq(high)]
        valid = high_fee.loc[high_fee.net_sharpe.notna()]
        if len(valid):
            winner = valid.loc[valid.net_sharpe.idxmax()]
            stress.append(
                f"At {high:g} bps, {_label(winner.model)} has the highest realized VW net Sharpe in {period} ({_fmt(winner.net_sharpe, 3)})."
                + (" Its ranking warrants caution because of the flat-signal months discussed below." if winner.model == "GLM" and _row(f, period=period, model="GLM", flat_signal=True) is not None else "")
            )
    limitations.append(
        "The investment decision has two distinct hurdles: generating a positive net premium on its own and adding value relative to a feasible benchmark. Thresholds beyond the reported fee grid are algebraic extrapolations under fixed trades."
    )
    if _is_fixture(metadata):
        design.insert(
            0,
            "Synthetic pipeline validation only; these results are not historical evidence.",
        )
    return {
        "design": design,
        "turnover": turnover_text,
        "stress": stress,
        "incremental": incremental,
        "changes": changes,
        "risk": risk,
        "limitations": limitations,
    }


def _findings_takeaways(tables, metadata, middle, high):
    """Interpret observed patterns in the web/Markdown findings, not the exhibit PDF."""
    if _is_fixture(metadata):
        return {}
    summary = tables["cost_summary"]
    turnover = tables["turnover_performance"]
    bench = tables["benchmark_comparison"]
    decomp = tables["period_decomposition"]
    findings = {}
    # Complexity is ordered within the NN family, not across unrelated models.
    for period in _periods(turnover):
        rows = _cell(turnover, period, "VW")
        neural = rows.loc[rows.model.str.match(r"NN\d+")].set_index("model")
        vals = neural.mean_traded_fraction.reindex(_order(neural.index)).dropna()
        diff = np.diff(vals.to_numpy())
        if (diff < 0).any() and (diff > 0).any():
            findings["turnover"] = (
                "Model complexity alone does not determine turnover; the stability of forecast rankings also matters.",
                "Deeper networks do not consistently trade more. "
                "When stocks move into or out of the extreme deciles, portfolios "
                "must rebalance, even if the model architecture stays fixed. "
                "Weight changes and portfolio drift contribute to trading as well. "
                "The within-family evidence motivates ranking stability as a mechanism to investigate.",
            )
            break

    original = _cell(summary, "original", "VW")
    update = _cell(summary, "update", "VW")
    old_high = original.loc[original.cost_bps.eq(high)]
    new_high = update.loc[update.cost_bps.eq(high)]
    if high > 0 and not old_high.empty and not new_high.empty:
        orig_positive = int(old_high.mean_net.gt(0).sum())
        update_positive = int(new_high.mean_net.gt(0).sum())
        if orig_positive > update_positive and len(old_high) == len(new_high):
            findings["stress"] = (
                "The economic gains from return prediction are much less resilient to trading costs in the update.",
                f"At {high:g} bps, positive mean VW net returns fall from "
                f"{orig_positive} strategies in the original period to {update_positive} "
                "in the update. A large gross premium gives a strategy room to absorb "
                "trading costs, while a small premium leaves little margin. "
                "EW results are generally worth comparing alongside VW because equal "
                "weighting increases exposure to smaller firms, for which a common "
                "proportional fee can be an optimistic approximation.",
            )
    a = _row(bench, period="original", weighting="VW", model="NN4", cost_bps=middle)
    b = _row(bench, period="update", weighting="VW", model="NN4", cost_bps=middle)
    if a is not None and b is not None and a.net_premium > 0 and b.net_premium > 0:
        findings["incremental"] = (
            "A higher-cost model can still add economic value relative to a simple benchmark.",
            f"At {middle:g} bps, NN4 earns an incremental "
            f"{_fmt(a.net_premium,3,100)} and {_fmt(b.net_premium,3,100)} pp/month against OLS-3 "
            "in the original and updated periods. Its relative crossing measures the fee "
            "at which those two net means are equal; absolute break-even measures when "
            "the strategy's own mean falls to zero. Together they illuminate the choice "
            "between models and the decision to trade at all.",
        )
    a = _row(decomp, weighting="VW", model="NN4", cost_bps=middle) if len(decomp) else None
    if a is not None and a.gross_change < 0 and a.cost_savings > 0 and a.net_change < 0:
        findings["changes"] = (
            "The deterioration in NN4's economic value is driven by weaker gross returns rather than higher turnover.",
            "Its lower trading intensity actually offsets a small part of the gross-return "
            "decline. Improving execution alone would therefore recover only part of the "
            "lost economic value. The underlying source of the weaker gross spread remains "
            "an open question for further research.",
        )
    for period in _periods(summary):
        net = _row(summary, period=period, weighting="VW", model="NN4", cost_bps=middle)
        gross = _row(summary, period=period, weighting="VW", model="NN4", cost_bps=0)
        if net is not None and gross is not None and net.max_drawdown > gross.max_drawdown:
            findings["risk"] = (
                "Implementation costs can amplify drawdowns as well as reduce average returns.",
                "We therefore evaluate the monthly net-return path alongside mean returns "
                "and Sharpe ratios."
            )
            break
    return findings


def _robustness_exhibits(tables, metadata, middle, high):
    """Render a fixed-model sensitivity check and matched-month diagnostics."""
    names = (
        "robustness_model_status",
        "robustness_summary",
        "robustness_conditional",
        "robustness_calendar",
    )
    if not all(name in tables for name in names):
        return [], []
    status, summary, conditional, calendar = [tables[name] for name in names]
    never = _order(status.loc[status.flag_status.eq("never_flat"), "model"])
    affected = _order(status.loc[status.flag_status.eq("flat_observed"), "model"])
    unknown = _order(status.loc[status.flag_status.eq("unknown"), "model"])
    prose = [
        f"The main analysis retains all {len(status)} portfolio models. "
        "The robustness check restricts the model set to strategies with known nonflat predictions throughout both samples, keeping the original common monthly calendars and transactions fixed. "
        "The screen uses realized forecast flags and is an ex post diagnostic, rather than a model-selection rule for future trading.",
    ]
    if affected:
        prose.append("Models with observed flat forecasts: " + ", ".join(map(_label, affected)) + ".")
    if never:
        prose.append("Models retained in the sensitivity check: " + ", ".join(map(_label, never)) + ".")
    else:
        prose.append("No models have complete known nonflat forecasts, so the restricted-model estimates are unavailable.")
    if unknown:
        prose.append(
            "Insufficient flag coverage prevents classifying " + ", ".join(map(_label, unknown)) + " as never flat."
        )

    exhibit_rows = []
    for period in _periods(summary):
        for scope, scope_name in (("all_models", "All"), ("never_flat", "Never flat")):
            a = _row(summary, period=period, weighting="VW", scope=scope, cost_bps=middle)
            b = _row(summary, period=period, weighting="VW", scope=scope, cost_bps=high)
            if a is None or b is None:
                continue
            exhibit_rows.append(
                {
                    "Period": period,
                    "Scope": scope_name,
                    "Months": int(a.common_months),
                    "Models": int(a.models),
                    f"Positive {high:g}": (
                        f"{int(b.positive_net_models)}/{int(b.models)}"
                        if pd.notna(b.positive_net_models) else "n.a."
                    ),
                    f"Declined {middle:g}": (
                        f"{int(a.models_net_declined)}/{int(a.models)}"
                        if pd.notna(a.models_net_declined)
                        else "--"
                    ),
                    "Pearson": _fmt(a.pearson_turnover_mean_return),
                    "Spearman": _fmt(a.spearman_turnover_mean_return),
                    f"NN4 adv. {middle:g}": _fmt(a.nn4_net_premium, 3, 100),
                }
            )
    exhibits = []
    if exhibit_rows:
        exhibits.append(
            (
                "Table E4. Fixed-model robustness (value-weighted)",
                pd.DataFrame(exhibit_rows),
                "Positive counts strategies with positive monthly mean net returns. Declined counts strategies with lower mean net returns in the update at the stated fee (bps). Correlations are across model averages of gross return and full turnover. NN4 advantage is the monthly net premium over OLS-3 in percentage points.",
            )
        )

    old = _row(summary, period="original", weighting="VW", scope="never_flat", cost_bps=high)
    new = _row(summary, period="update", weighting="VW", scope="never_flat", cost_bps=high)
    upd = _row(summary, period="update", weighting="VW", scope="never_flat", cost_bps=middle)
    orig = _row(summary, period="original", weighting="VW", scope="never_flat", cost_bps=middle)
    if not _is_fixture(metadata) and old is not None and new is not None and upd is not None and orig is not None:
        if old.positive_net_models / old.models > new.positive_net_models / new.models:
            decline = (
                f"At {middle:g} bps, {int(upd.models_net_declined)} of {int(upd.models)} "
                "have lower net means in the update. "
                if pd.notna(upd.models_net_declined) else ""
            )
            prose.append(
                f"Among never-flat models, positive mean returns after {high:g} bps fall from "
                f"{int(old.positive_net_models)}/{int(old.models)} in the original period to "
                f"{int(new.positive_net_models)}/{int(new.models)} in the update. "
                f"{decline}"
                "The decline in economic resilience persists without the affected models."
            )
        if (
            pd.notna(orig.nn_turnover_monotonic) and pd.notna(upd.nn_turnover_monotonic)
            and not bool(orig.nn_turnover_monotonic) and not bool(upd.nn_turnover_monotonic)
        ):
            prose.append("Within the retained neural networks, turnover remains nonmonotonic in depth in both periods.")
        if orig.nn4_net_premium > 0 and upd.nn4_net_premium > 0:
            prose.append(
                f"NN4's net advantage over OLS-3 remains positive at {middle:g} bps "
                f"({_fmt(orig.nn4_net_premium,3,100)} and {_fmt(upd.nn4_net_premium,3,100)} pp/month). "
                "Because both models are retained on the same dates, the pairwise estimates are unchanged."
            )
        if upd.nn4_gross_change < 0 and upd.nn4_cost_savings > 0 and upd.nn4_net_change < 0:
            prose.append(
                f"NN4's {_fmt(upd.nn4_net_change,3,100)} pp net decline at {middle:g} bps still reflects "
                f"{_fmt(upd.nn4_gross_change,3,100)} pp gross-return change, partly offset by {_fmt(upd.nn4_cost_savings,3,100)} pp cost savings."
            )

    attrition = []
    for row in calendar.itertuples(index=False):
        if pd.notna(row.all_nonflat_months):
            first = getattr(row, "first_all_nonflat_month", pd.NaT)
            last = getattr(row, "last_all_nonflat_month", pd.NaT)
            bounds = (
                f" ({pd.Timestamp(first):%Y-%m} to {pd.Timestamp(last):%Y-%m})"
                if pd.notna(first) and pd.notna(last) else ""
            )
            attrition.append(
                f"{row.period}: {int(row.all_nonflat_months)}/{int(row.common_months)}{bounds}"
            )
    if attrition and affected:
        prose.append(
            "Requiring every model to be known nonflat in the same month leaves "
            + "; ".join(attrition)
            + ". We prefer retaining the full date range to avoid concentrating the comparison in a few market environments."
        )

    periods = _periods(summary)
    period = "update" if "update" in periods else periods[-1] if periods else None
    detail_rows = []
    reversals = []
    flat = tables["flat_signal_performance"]
    diag = tables["flat_signal_diagnostic"]
    if period is not None:
        def fmt_pair(a, b, field, decimals=2, multiplier=100):
            def value(row):
                return _fmt(row[field], decimals, multiplier) if row is not None else "n.a."
            return f"{value(a)} / {value(b)}"

        for model in affected:
            all_mid = _row(conditional, period=period, weighting="VW", model=model, cost_bps=middle, condition="all")
            non_mid = _row(conditional, period=period, weighting="VW", model=model, cost_bps=middle, condition="nonflat")
            all_high = _row(conditional, period=period, weighting="VW", model=model, cost_bps=high, condition="all")
            non_high = _row(conditional, period=period, weighting="VW", model=model, cost_bps=high, condition="nonflat")
            flat_trade = _row(flat, period=period, weighting="VW", model=model, cost_bps=0, flat_signal=True)
            non_trade = _row(flat, period=period, weighting="VW", model=model, cost_bps=0, flat_signal=False)
            if all_mid is None:
                continue
            counts = {}
            for which in periods:
                d = _row(diag, period=which, weighting="VW", model=model)
                if d is not None:
                    counts[which.capitalize()[:4] + " flat"] = (
                        int(d.common_flat_signal_months)
                        if pd.notna(d.common_flat_signal_months) else "n.a."
                    )
            detail_rows.append(
                {
                    "Model": _label(model),
                    **counts,
                    "Turn: flat / nonflat": fmt_pair(flat_trade, non_trade, "mean_traded_fraction", 1),
                    f"Net {middle:g}: all / nonflat": fmt_pair(all_mid, non_mid, "mean_net", 3),
                    **(
                        {f"Net {high:g}: all / nonflat": fmt_pair(all_high, non_high, "mean_net", 3)}
                        if high != middle else {}
                    ),
                }
            )
            if non_mid is not None and all_mid.net_premium > 0 and non_mid.net_premium < 0:
                reversals.append(
                    f"{_label(model)} ({_fmt(all_mid.net_premium,3,100)} to {_fmt(non_mid.net_premium,3,100)} pp/month)"
                )
    if detail_rows:
        exhibits.append(
            (
                f"Table E5. Flat-signal sensitivity ({period}, value-weighted)",
                pd.DataFrame(detail_rows),
                "Flat counts refer to comparable months. Turnover is percent of reference capital; net returns are monthly percent. Conditional comparisons keep actual trades and use model-specific dates.",
            )
        )
        prose.append(
            "The nonflat comparison conditions on months with observed cross-sectional variation. Returns on flat months reflect deterministic tie-breaking; a low turnover estimate can therefore reflect a lack of ranking information. The restricted-month estimates use different dates across affected models and preserve the original transactions, including any transition from a prior flat month."
        )
        if not _is_fixture(metadata):
            if reversals:
                prose.append(
                    f"At {middle:g} bps, matched OLS-3 premiums reverse sign on nonflat months for "
                    + "; ".join(reversals)
                    + "."
                )
            g = _row(conditional, period=period, weighting="VW", model="GLM", cost_bps=high, condition="nonflat")
            p = _row(conditional, period=period, weighting="VW", model="GLM", cost_bps=high, condition="nonflat_with_nonflat_prior")
            if g is not None and p is not None and g.months > p.months > 0:
                prose.append(
                    f"At {high:g} bps, GLM's conditional mean net return changes from {_fmt(g.mean_net,3,100)} percent "
                    f"({int(g.months)} nonflat months) to {_fmt(p.mean_net,3,100)} percent ({int(p.months)} months) "
                    "when requiring the immediately preceding month to be nonflat as well. Its high-fee estimate is sensitive to transitions."
                )
    return prose, exhibits


def _latex(text):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in str(text))


def _paragraphs(parts):
    return "\n\n".join(_latex(part) for part in parts)


def _table_latex(table):
    """Use landscape width efficiently and preserve short numeric headers."""
    return "\n".join(
        [
            r"\begin{center}\small",
            r"\setlength{\tabcolsep}{5pt}",
            table.to_latex(index=False, escape=True, na_rep="--", float_format="%.2f"),
            r"\end{center}",
        ]
    )


def _page(title, content, *, section=False):
    heading = (r"\section{" if section else r"\subsection*{") + _latex(title) + "}"
    return "\n\n".join(
        [r"\begin{landscape}", r"\small", heading, *content, r"\end{landscape}"]
    )


def _picture(name, caption, height=".54"):
    return "\n".join(
        [
            r"\begin{center}",
            rf"\includegraphics[width=\linewidth,height={height}\textheight,keepaspectratio]{{transaction_costs/{name}.png}}",
            r"\end{center}",
            r"\noindent\small " + _latex(caption),
        ]
    )


def write_extension_results(output, tables, metadata):
    """Write paper-style exhibits, narrative and PNGs from one cost calculation."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = tables["cost_summary"]
    _, middle, high = _fees(summary)
    _turnover(output, tables, metadata)
    _sensitivity(output, tables, metadata)
    _benchmark(output, tables, metadata, middle, high)
    _decomposition(output, tables, metadata, middle)
    _wealth(output, tables, metadata, middle)
    _flat(output, tables, metadata)
    prose = _research_text(tables, metadata, middle, high)
    takeaways = _findings_takeaways(tables, metadata, middle, high)
    robust_prose, robust_exhibits = _robustness_exhibits(tables, metadata, middle, high)
    if robust_prose and not _is_fixture(metadata):
        narrative = next(
            (p for p in robust_prose if p.endswith("The decline in economic resilience persists without the affected models.")),
            None,
        )
        if narrative is not None:
            robust_data = tables["robustness_summary"]
            original = _row(robust_data, period="original", weighting="VW", scope="never_flat", cost_bps=middle)
            update = _row(robust_data, period="update", weighting="VW", scope="never_flat", cost_bps=middle)
            if (
                original is not None and update is not None
                and original.nn4_net_premium > 0 and update.nn4_net_premium > 0
                and pd.notna(original.nn_turnover_monotonic) and not bool(original.nn_turnover_monotonic)
                and pd.notna(update.nn_turnover_monotonic) and not bool(update.nn_turnover_monotonic)
                and update.nn4_gross_change < 0 and update.nn4_net_change < 0
                and update.nn4_cost_savings > 0
            ):
                takeaways["robustness"] = (
                    "The main conclusions survive the restriction to never-flat models.",
                    "The within-network turnover pattern, the deterioration of net performance in the update, and NN4's premium relative to OLS-3 remain in the restricted comparison.",
                )
    t1, t2, t3 = [
        _display_table(summary, middle, high, kind, tables["benchmark_comparison"])
        for kind in ("turnover", "stress", "benchmark")
    ]
    pages = [
        _page(
            "Transaction costs and the economic value of machine learning",
            [
                _paragraphs(prose["design"]),
                r"\subsection*{Table E1. Full turnover and gross performance}",
                _table_latex(t1),
                _latex(
                    "VW strategies. Full turnover and mean gross return are in percent; SR is annualized. Full EW and monthly results accompany the report. Within each period the same matched dates underlie every estimate."
                ),
            ],
            section=True,
        ),
        _page(
            "Model families, turnover and gross returns",
            [
                _picture(
                    "turnover_performance",
                    "Figure E1. Model families and within-network depth describe structure without imposing a single complexity ordering. Each point is one model on the common calendar.",
                    ".53",
                ),
                _paragraphs(prose["turnover"]),
            ],
        ),
        _page(
            "Net-of-cost portfolio performance",
            [
                r"\subsection*{Table E2. Net performance under trading costs}",
                _table_latex(t2),
                _latex(
                    f"VW strategies. Net is percent per month, SR is annualized and BE is the absolute arithmetic-mean break-even fee in bps. A dash denotes an unavailable break-even cost (e.g. negative gross mean). Displayed fee levels {middle:g} and {high:g} are selected from the documented full grid."
                ),
                _paragraphs(prose["stress"]),
            ],
        ),
        _page(
            "Net Sharpe under the full cost grid",
            [
                _picture(
                    "net_sharpe_sensitivity",
                    "Figure E2. Net Sharpe is recomputed from each monthly net series. Colors are centered on zero and share the same scale across periods and weighting conventions.",
                    ".73",
                ),
                _latex(
                    "The change in Sharpe depends on fees, gross-return volatility, and the covariance between turnover and returns. Mean net return cannot increase with the fee for fixed trades, but Sharpe need not be monotone."
                ),
            ],
        ),
        _page(
            "Incremental value relative to a simple benchmark",
            [
                r"\noindent Let $Q$ be full turnover and $c$ the decimal fee rate. The mean net premium relative to the same-cost OLS-3 benchmark is $\Delta\bar r^{\rm gross}-c\,\Delta\bar Q$. The relative crossing, when defined, is $10^4\Delta\bar r^{\rm gross}/\Delta\bar Q$ bps, the fee at which the two mean net returns are equal.",
                r"\subsection*{Table E3. Incremental monthly economic value}",
                _table_latex(t3),
                _latex(
                    f"VW strategies at {middle:g} bps. Premiums are percentage points per month, extra turnover is percent of reference capital, and crossing is in bps. Positive gross premium and extra turnover mean the advantage erodes with fees; if both differences are negative it emerges after the crossing."
                ),
                _paragraphs(prose["incremental"]),
            ],
        ),
        _page(
            "Uncertainty around incremental performance",
            [
                _picture(
                    "relative_economic_value",
                    "Figure E3. VW comparison. Points are paired monthly mean net premiums relative to OLS-3; bars are descriptive 95 percent HAC intervals when estimable.",
                    ".69",
                ),
                _latex(
                    "A positive estimate may be economically interesting even if the confidence interval includes zero. These are not multiple-testing-adjusted model selection results; bars are unavailable for short or interrupted samples."
                ),
            ],
        ),
    ]
    if len(tables["period_decomposition"]):
        pages.append(
            _page(
                "Economic value in the update",
                [
                    r"\noindent At the same fee, $\Delta\bar r^{\rm net}=\Delta\bar r^{\rm gross}+c(\bar Q_{\rm original}-\bar Q_{\rm update})$.",
                    _picture(
                        "period_decomposition",
                        f"Figure E4. {middle:g} bps decomposition of the change in monthly mean net returns. Bars isolate gross-return changes and cost savings; diamonds show their sum for each model.",
                        ".60",
                    ),
                    _paragraphs(prose["changes"]),
                ],
            )
        )
    if robust_prose:
        robust_content = [_paragraphs(robust_prose)]
        for name, table, note in robust_exhibits:
            robust_content.extend(
                [
                    r"\subsection*{" + _latex(name) + "}",
                    _table_latex(table),
                    _latex(note),
                ]
            )
        pages.append(_page("Robustness check: flat forecasts", robust_content))
    pages.append(
        "\n\n".join(
            [
                r"\clearpage",
                r"\subsection*{Path risk and forecast ties}",
                r"\small",
                _picture(
                    "cumulative_wealth",
                    f"Figure E5. Four models fixed using the paper's original Table 7 Sharpe ranking are illustrations at zero and {middle:g} bps, not selected using updated returns.",
                    ".21",
                ),
                _picture(
                    "flat_signal_performance",
                    "Figure E6. Conditional VW turnover by flat-signal status; labels show contributing month counts. The exercise does not change trades.",
                    ".16",
                ),
                _paragraphs(prose["risk"]),
                r"\subsection*{Interpretation and limitations}",
                _paragraphs(prose["limitations"]),
            ]
        )
    )
    (output / "extension_section.tex").write_text(
        "\n\n".join(pages) + "\n", encoding="utf-8"
    )
    title = "Transaction costs and the economic value of machine learning"
    md = ["# " + title, ""]
    sections = [
        ("Research design", "design", None, None),
        ("Turnover and complexity", "turnover", t1, "turnover_performance"),
        ("Net-of-cost performance", "stress", t2, "net_sharpe_sensitivity"),
        ("Incremental economic value", "incremental", t3, "relative_economic_value"),
        ("Changes over time", "changes", None, "period_decomposition"),
        *(
            [("Robustness check: flat forecasts", "robustness", None, None)]
            if robust_prose else []
        ),
        ("Path risk", "risk", None, "cumulative_wealth"),
        (
            "Interpretation and limitations",
            "limitations",
            None,
            "flat_signal_performance",
        ),
    ]
    html = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>"
        + escape(title)
        + "</title>",
        "<style>body{font:15px/1.5 system-ui,sans-serif;color:#203440;max-width:1100px;margin:3rem auto;padding:0 20px}table{border-collapse:collapse;font-size:12px}td,th{border-bottom:1px solid #ddd;padding:.5em;text-align:right}th{background:#edf3f5}img{max-width:100%}section{overflow:auto}figcaption{color:#52636d}a{color:#286d79}</style><h1>"
        + escape(title)
        + "</h1>",
    ]
    for name, key, table, chart in sections:
        md.extend(["## " + name, ""])
        html.append(f"<h2>{escape(name)}</h2>")
        if key in takeaways:
            heading, interpretation = takeaways[key]
            md.extend([f"**{heading}** {interpretation}", ""])
            html.append(f"<p><strong>{escape(heading)}</strong> {escape(interpretation)}</p>")
        paragraphs = robust_prose if key == "robustness" else prose[key]
        md.extend(sum(([p, ""] for p in paragraphs), []))
        html.extend(f"<p>{escape(p)}</p>" for p in paragraphs)
        exhibits = (
            robust_exhibits if key == "robustness"
            else [(None, table, None)] if table is not None
            else []
        )
        for exhibit_name, table, note in exhibits:
            if exhibit_name:
                md.extend(["### " + exhibit_name, ""])
                html.append(f"<h3>{escape(exhibit_name)}</h3>")
            rows = [
                "| " + " | ".join(table.columns) + " |",
                "| " + " | ".join(["---"] * len(table.columns)) + " |",
            ]
            for row in table.itertuples(index=False, name=None):
                rows.append(
                    "| "
                    + " | ".join(
                        _fmt(v) if isinstance(v, (float, np.floating)) else str(v)
                        for v in row
                    )
                    + " |"
                )
            md.extend([*rows, ""])
            html.extend(
                [
                    "<section>",
                    table.to_html(
                        index=False, border=0, float_format="%.2f", na_rep="n.a."
                    ),
                    "</section>",
                ]
            )
            if note:
                md.extend([note, ""])
                html.append(f"<p>{escape(note)}</p>")
        if chart:
            caption = CHARTS[chart][1]
            md.extend([f"![{caption}]({chart}.png)", caption, ""])
            html.append(
                f'<figure><img src="{chart}.png" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>'
            )
    links = ["cost_baseline.csv", *(f"{key}.csv" for key in tables), "run_summary.json"]
    md += [
        "## Machine-readable data",
        "",
        *(f"- [{name}]({name})" for name in links),
        "",
    ]
    html += [
        "<h2>Machine-readable data</h2><ul>",
        *(f'<li><a href="{name}">{name}</a></li>' for name in links),
        "</ul></html>",
    ]
    (output / "FINDINGS.md").write_text("\n".join(md), encoding="utf-8")
    (output / "RESULTS.html").write_text("\n".join(html), encoding="utf-8")
