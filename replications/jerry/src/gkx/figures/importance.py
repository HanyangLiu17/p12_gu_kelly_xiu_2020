"""Figures 4 and 5: aggregate signed ablations by model, then draw bars and ranks."""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .style import _caption, BAR_MODELS, LABELS, MODELS


def importance_statistics(importance):
    """Average raw losses for Fig. 4; average within-year ranks for Fig. 5."""
    stock = importance.loc[
        importance["kind"].eq("stock"), ["year", "model", "variable", "delta_r2"]
    ].copy()
    stock["variable"] = stock["variable"].replace({"ind": "sic2"})
    if stock.duplicated(["year", "model", "variable"]).any():
        raise ValueError(
            "Duplicate training-year/model/variable importance observation."
        )
    if not np.isfinite(stock["delta_r2"]).all():
        raise ValueError("Stock importance contains non-finite changes in R-squared.")
    annual = stock.pivot(index=["year", "model"], columns="variable", values="delta_r2")
    expected = pd.MultiIndex.from_product(
        [annual.index.get_level_values("year").unique(), MODELS],
        names=annual.index.names,
    )
    annual = annual.reindex(expected)
    if (
        annual.empty
        or annual.isna().any().any()
        or len(annual.columns) != 95
        or "sic2" not in annual
    ):
        raise ValueError(
            "Figures 4 and 5 require 94 stock characteristics and SIC2 for every model and fit year."
        )

    means = annual.groupby(level="model").mean().reindex(MODELS)
    # Negative drops identify improved fits after ablation. Preserve their actual
    # values for audit; only positive contributions form a share of improved fit.
    positive = means.clip(lower=0)
    shares = positive.div(positive.sum(axis=1).replace(0, np.nan), axis=0)
    bars = pd.concat(
        [
            means.stack().rename("mean_delta_r2"),
            shares.stack().rename("importance_share"),
        ],
        axis=1,
    ).reset_index()
    bars = bars.sort_values(
        ["model", "mean_delta_r2", "variable"], ascending=[True, False, True]
    )
    bars["within_model_order"] = bars.groupby("model").cumcount() + 1

    yearly_ranks = annual.rank(axis=1, ascending=False, method="average")
    ranks = yearly_ranks.groupby(level="model").mean().reindex(MODELS).T
    order = ranks.sum(axis=1).sort_values(kind="stable").index
    ranks = ranks.loc[order]
    span = ranks.max() - ranks.min()
    strength = (ranks.max() - ranks).div(span.replace(0, np.nan)).fillna(0)
    heat = pd.concat(
        [
            ranks.stack().rename("mean_annual_rank"),
            strength.stack().rename("color_strength"),
        ],
        axis=1,
    ).reset_index()
    heat["overall_order"] = heat["variable"].map(
        {var: n for n, var in enumerate(order, 1)}
    )
    return bars, heat


def _figure4(bars):
    fig = Figure(figsize=(9.82, 12.70), dpi=100)
    for i, model in enumerate(BAR_MODELS):
        top = (63 + 271 * (i // 2)) / 1270
        ax = fig.add_axes(
            [
                (168 if i % 2 == 0 else 582) / 982,
                1 - top - 224 / 1270,
                327 / 982,
                224 / 1270,
            ]
        )
        top20 = bars.loc[(bars["model"] == model) & (bars["within_model_order"] <= 20)]
        ax.barh(
            np.arange(len(top20)), top20["importance_share"], color="#2271b5", height=1
        )
        if top20["importance_share"].isna().all():
            ax.text(
                0.5,
                0.5,
                "No positive loss reduction",
                ha="center",
                transform=ax.transAxes,
            )
        else:
            highest = top20["importance_share"].max()
            ax.set_xlim(-0.05 * highest, 1.05 * highest)
        ax.set_yticks(np.arange(len(top20)), top20["variable"])
        ax.set_ylim(len(top20) - 0.5, -0.5)
        ax.set_title(LABELS.get(model, model), x=0.42, fontsize=13, pad=6)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(length=0, labelsize=9, pad=2, colors="#4a4a4a")
        for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            label.set_fontfamily("sans-serif")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linestyle=(0, (2, 2)), color="#bababa", linewidth=0.65)
    _caption(
        fig,
        77 / 982,
        1 - 1153 / 1270,
        22 / 1270,
        4,
        "Variable importance by model",
        [
            "Variable importance for the top-20 most influential variables in each model. Variable importance is an average",
            "over all training samples. Variable importance within each model is normalized to sum to one.",
        ],
    )
    return fig


def _figure5(heat):
    grid = heat.pivot(index="variable", columns="model", values="color_strength")
    rows = heat.drop_duplicates("overall_order").sort_values("overall_order")[
        "variable"
    ]
    grid = grid.loc[rows, list(MODELS)]
    height, width = grid.shape
    fig = Figure(figsize=(9.76, 12.88), dpi=100)
    ax = fig.add_axes([230 / 976, 1 - 1041 / 1288, 670 / 976, 999 / 1288])
    colors = LinearSegmentedColormap.from_list("rank_blue", ["#ffffff", "#497fb3"])
    ax.pcolormesh(
        np.arange(width + 1),
        np.arange(height + 1),
        grid.to_numpy(),
        cmap=colors,
        vmin=0,
        vmax=1,
        edgecolors="white",
        linewidth=0.5,
        antialiased=True,
    )
    ax.set_ylim(height, 0)
    ax.set_xticks(np.arange(width) + 0.5, [LABELS.get(m, m) for m in MODELS])
    ax.set_yticks(np.arange(height) + 0.5, grid.index)
    ax.tick_params(axis="both", labelsize=9, length=2.1, pad=1.25, colors="#454545")
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        label.set_fontfamily("sans-serif")
    ax.spines[:].set_visible(False)
    _caption(
        fig,
        69 / 976,
        1 - 1115 / 1288,
        22 / 1288,
        5,
        "Characteristic importance",
        [
            "Rankings of ninety-four stock-level characteristics and the industry dummy (sic2) in terms of overall model",
            "contribution. Characteristics are ordered based on the sum of their ranks over all models, with the most influential",
            "characteristics on the top and the least influential on the bottom. Columns correspond to the individual models,",
            "and the color gradients within each column indicate the most influential (dark blue) to the least influential (white)",
            "variables.",
        ],
    )
    return fig
