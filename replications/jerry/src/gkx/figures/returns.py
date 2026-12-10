"""Figure 9: compound forecast-sorted portfolio returns and draw their paths."""

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .style import _caption, LABELS, PATH_COLORS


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
