"""Build coverage exhibits from pre-imputation stock counts."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from .style import _save


def _coverage(coverage, outdir):
    from ..features import FREQUENCIES

    features = [name for group in FREQUENCIES.values() for name in group]
    data = coverage.copy()
    year = pd.to_datetime(data["date"]).dt.year
    if data["date"].duplicated().any() or (data["stocks"] <= 0).any():
        raise ValueError(
            "Coverage requires one positive eligible-stock count per formation month."
        )
    counts = data[features + ["n_labels"]]
    if (
        counts.isna().any().any()
        or counts.lt(0).any().any()
        or counts.gt(data["stocks"], axis="index").any().any()
    ):
        raise ValueError(
            "An observed count falls outside the eligible stock-month universe."
        )
    sums = data.groupby(year, sort=True)[["stocks", *features]].sum()
    annual = sums[features].div(sums["stocks"], axis="index")
    annual.index.name = "formation_year"
    annual.to_csv(outdir / "figure_coverage.csv")

    fig = Figure(figsize=(8.5, 12), dpi=100)
    ax = fig.add_axes([0.17, 0.055, 0.71, 0.85])
    image = ax.imshow(
        annual.T,
        aspect="auto",
        origin="upper",
        interpolation="nearest",
        cmap="Blues",
        vmin=0,
        vmax=1,
    )
    ax.set_yticks(np.arange(len(features)), features, fontsize=6)
    positions = np.unique(
        np.linspace(0, len(annual) - 1, min(len(annual), 12), dtype=int)
    )
    ax.set_xticks(
        positions, annual.index[positions], rotation=40, ha="right", fontsize=9
    )
    offset = 0
    for group, members in FREQUENCIES.items():
        if offset:
            ax.axhline(offset - 0.5, color="#262626", lw=0.7)
        ax.text(
            1.025,
            1 - (offset + len(members) / 2) / len(features),
            group.capitalize(),
            transform=ax.transAxes,
            va="center",
            rotation=90,
            fontsize=9,
        )
        offset += len(members)
    ax.tick_params(length=0, pad=2)
    fig.text(
        0.17,
        0.964,
        "Characteristic availability before imputation",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.17,
        0.939,
        "Eligible stock-months with an observed value, by formation year",
        fontsize=11,
    )
    colorbar = fig.colorbar(
        image, cax=fig.add_axes([0.944, 0.40, 0.012, 0.24]), ticks=[0, 0.5, 1.0]
    )
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    _save(fig, outdir, "figure_coverage")

    summaries = []
    for decade, sample in data.groupby(year // 10 * 10):
        total = sample["stocks"].sum()
        securities = sample["n_securities_decade"].drop_duplicates()
        if len(securities) != 1 or pd.isna(securities.iloc[0]):
            raise ValueError(
                "Coverage requires the distinct eligible PERMNO count for each decade."
            )
        row = {
            "decade": int(decade),
            "stock_months": int(total),
            "unique_stocks": int(securities.iloc[0]),
            "label": sample["n_labels"].sum() / total,
        }
        for group, members in FREQUENCIES.items():
            row[group] = sample[list(members)].sum().sum() / (total * len(members))
        for name in ("mvel1", "bm", "mom12m"):
            row[name] = sample[name].sum() / total
        summaries.append(row)
    table = pd.DataFrame(summaries)
    table.to_csv(outdir / "table_coverage.csv", index=False)
    pretty = table.copy()
    for c in ("stock_months", "unique_stocks"):
        pretty[c] = pretty[c].map("{:,}".format)
    for c in table.columns[3:]:
        pretty[c] = pretty[c].map("{:.1%}".format)
    pretty.columns = [
        "Decade",
        "Stock-months",
        "Stocks",
        "Label",
        *[s.title() for s in FREQUENCIES],
        "mvel1",
        "bm",
        "mom12m",
    ]
    fig = Figure(figsize=(10.5, 1.8 + 0.34 * len(pretty)), dpi=100)
    ax = fig.add_axes([0.02, 0.22, 0.96, 0.52])
    ax.set_axis_off()
    tab = ax.table(
        cellText=pretty.values,
        colLabels=pretty.columns,
        loc="center",
        colLoc="right",
        cellLoc="right",
        bbox=[0, 0, 1, 1],
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (r, _), cell in tab.get_celld().items():
        cell.visible_edges = "BT" if r == 0 else "B" if r == len(pretty) else ""
        if r == 0:
            cell.get_text().set_weight("bold")
    fig.text(
        0.02,
        0.91,
        "Characteristic coverage by formation decade",
        weight="bold",
        fontsize=15,
    )
    fig.text(
        0.02,
        0.11,
        "Coverage is measured before imputation. Group rates pool eligible stock-months "
        "and all characteristics of that frequency.",
        fontsize=10,
    )
    fig.savefig(outdir / "table_coverage.pdf")
    fig.clear()
