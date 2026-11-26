"""Paper Figures 4, 5 and 9 and the course's pre-imputation coverage exhibits.

The paper layouts use the supplied figure crops as their coordinate systems.
PDF text and lines remain vector objects. Each PNG has the crop's pixel dimensions.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

MODELS = ("PLS", "PCR", "ENet", "GLM", "RF", "GBRT", "NN1", "NN2", "NN3", "NN4", "NN5")
LABELS = {"OLS-3": "OLS-3+H", "ENet": "ENet+H", "GLM": "GLM+H", "GBRT": "GBRT+H"}
BAR_MODELS = ("PLS", "PCR", "ENet", "GLM", "RF", "GBRT", "NN2", "NN3")
PATH_COLORS = {
    "OLS-3": "#00bdbd",
    "PLS": "#008000",
    "PCR": "#0000ff",
    "ENet": "#bd00bd",
    "GLM": "#b4b700",
    "RF": "#bf5019",
    "GBRT": "#eba500",
    "NN4": "#ff0000",
}
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.6,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
}


def _caption(fig, x, top, step, number, title, lines):
    fig.text(x, top, f"Figure {number}", va="top", weight="bold", fontsize=14)
    fig.text(x, top - step, title, va="top", weight="bold", fontsize=14)
    fig.text(
        x, top - 2 * step, "\n".join(lines), va="top", linespacing=1.18, fontsize=14.2
    )


def _save(fig, outdir, name):
    fig.savefig(outdir / f"{name}.pdf", dpi=200)
    fig.savefig(outdir / f"{name}.png", dpi=100)
    fig.clear()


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


def cumulative_paths(legs, market):
    """Realized D10 and D1 excess returns with their original investment signs."""
    legs = legs.loc[
        (legs["weighting"] == "VW")
        & legs["model"].isin(PATH_COLORS)
        & legs["decile"].isin([1, 10]),
        ["date", "model", "decile", "realized"],
    ].copy()
    legs["date"] = pd.to_datetime(legs["date"]).dt.to_period("M")
    legs["series"] = legs["decile"].map({10: "long", 1: "short"})
    observed = legs.pivot(index="date", columns=["model", "series"], values="realized")
    if observed.empty:
        raise ValueError(
            "Figure 9 requires realized value-weighted top and bottom deciles."
        )
    dates = pd.period_range(
        observed.index.min(), observed.index.max(), freq="M", name="date"
    )
    columns = pd.MultiIndex.from_product(
        [PATH_COLORS, ["long", "short"]], names=["model", "series"]
    )
    observed = observed.reindex(index=dates, columns=columns)
    market = market.assign(
        date=pd.to_datetime(market["date"]).dt.to_period("M")
    ).set_index("date")
    market = market.reindex(dates)
    observed["SP500", "market"] = market["sp500_return"] - market["rf"]
    if np.isinf(observed).any().any() or not market["recession"].isin([0, 1]).all():
        raise ValueError(
            "Figure 9 requires finite observed returns and a known recession flag for every month."
        )
    if (observed <= -1).any().any():
        raise ValueError(
            "Monthly excess returns must exceed -100% to compute cumulative log returns."
        )
    # Once a month's investment return is unknown, subsequent cumulative wealth
    # is unidentified for that series. Keep other curves and monthly returns.
    log_paths = np.log1p(observed).cumsum(skipna=False)
    series = observed.columns.to_frame(index=False)
    frames = []
    for model, side in series.itertuples(index=False):
        frames.append(
            pd.DataFrame(
                {
                    "date": dates.to_timestamp(how="end").normalize(),
                    "model": model,
                    "series": side,
                    "monthly_excess_return": observed[model, side].to_numpy(),
                    "cumulative_log_return": log_paths[model, side].to_numpy(),
                    "recession": market["recession"].astype(int).to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _figure9(paths):
    fig = Figure(figsize=(9.58, 5.60), dpi=100)
    ax = fig.add_axes([106 / 958, 1 - 369 / 560, 753 / 958, 316 / 560])
    calendar = paths.loc[paths["series"] == "market"].sort_values("date")
    first = calendar["date"].iloc[0].to_period("M").start_time
    last = calendar["date"].iloc[-1]
    for _, run in calendar.groupby(calendar["recession"].diff().ne(0).cumsum()):
        if run["recession"].iloc[0]:
            ax.axvspan(
                run["date"].iloc[0].to_period("M").start_time,
                run["date"].iloc[-1] + pd.Timedelta(days=1),
                color="#ccc",
                lw=0,
            )
    handles = []
    for model, color in PATH_COLORS.items():
        for side in ("long", "short"):
            series = paths.loc[(paths["model"] == model) & (paths["series"] == side)]
            # Zero wealth change immediately before the first observed monthly return.
            (line,) = ax.plot(
                [first, *series["date"]],
                [0.0, *series["cumulative_log_return"]],
                color=color,
                lw=0.85,
                linestyle="-" if side == "long" else (0, (3, 3)),
            )
            if side == "long":
                handles.append(line)
    (benchmark,) = ax.plot(
        [first, *calendar["date"]],
        [0.0, *calendar["cumulative_log_return"]],
        color="black",
        lw=1.35,
    )
    ax.set_xlim(first, last)
    ax.axhline(0, color="#888", lw=0.65)
    ax.grid(color="#d1d1d1", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(direction="in", length=6, labelsize=9.5)
    ax.spines[["top", "right"]].set_color("#d5d5d5")
    # The original 1987–2016 crop has a -4…6 scale; preserve it for this window,
    # growing it only if an independently fitted path would otherwise be clipped.
    historical = (first.year, last.year) == (1987, 2016)
    if historical:
        ax.set_ylim(
            min(-4.0, np.floor(paths["cumulative_log_return"].min())),
            max(6.0, np.ceil(paths["cumulative_log_return"].max())),
        )
        years = [*range(1987, 2015, 3), 2016]
        ax.set_xticks([pd.Timestamp(y, 1, 1) for y in years[:-1]] + [last], years)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
    else:
        low, high = ax.get_ylim()
        ax.set_ylim(min(low, -0.18 * high), max(high, -0.18 * low))
        locator = mdates.AutoDateLocator(
            minticks=4, maxticks=10, interval_multiples=False
        )
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{abs(y):g}"))
    low, high = ax.get_ylim()
    zero = -low / (high - low)
    for text, y in (("Long Position", (1 + zero) / 2), ("Short Position", zero / 2)):
        ax.text(
            -0.027 if historical else -0.065,
            y,
            text,
            transform=ax.transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=9.5,
        )
    fig.legend(
        handles + [benchmark],
        [LABELS.get(m, m) for m in PATH_COLORS] + [r"SP500-$R_f$"],
        loc="center left",
        bbox_to_anchor=(0.142, 0.918),
        ncol=9,
        fontsize=8.2,
        frameon=False,
        handlelength=1.7,
        handletextpad=0.1,
        columnspacing=0.22,
        borderpad=0,
    )
    fig.text(
        0.69,
        0.92,
        "solid = long     dash = short",
        va="center",
        fontsize=8.3,
        bbox={"facecolor": "white", "edgecolor": "black", "linewidth": 0.6, "pad": 2},
    )
    _caption(
        fig,
        40 / 958,
        1 - 424 / 560,
        22 / 560,
        9,
        "Cumulative return of machine learning portfolios",
        [
            "The figure shows the cumulative log returns of portfolios sorted on out-of-sample machine learning return",
            "forecasts. The solid and dashed lines represent long (top decile) and short (bottom decile) positions, respectively.",
            "The shaded periods show NBER recession dates. All portfolios are value weighted.",
        ],
    )
    return fig


def _coverage(coverage, outdir):
    from .features import FREQUENCIES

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


def write_figures(outdir, importance, legs, market, coverage=None):
    """Write the three complete paper figures and their machine-readable plot values."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    bars, heat = importance_statistics(importance)
    paths = cumulative_paths(legs, market)
    with mpl.rc_context(STYLE):
        bars.to_csv(outdir / "figure_04.csv", index=False)
        heat.to_csv(outdir / "figure_05.csv", index=False)
        paths.to_csv(outdir / "figure_09.csv", index=False)
        _save(_figure4(bars), outdir, "figure_04")
        _save(_figure5(heat), outdir, "figure_05")
        _save(_figure9(paths), outdir, "figure_09")
        if coverage is not None:
            _coverage(coverage, outdir)
