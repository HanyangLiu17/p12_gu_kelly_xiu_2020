"""Stock-month-weighted availability before imputation, using aggregate counts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .characteristic_schema import ANNUAL, CHARACTERISTICS, MONTHLY, QUARTERLY

FREQUENCIES = {"annual": tuple(sorted(ANNUAL)), "quarterly": tuple(sorted(QUARTERLY)), "monthly": tuple(sorted(MONTHLY))}


def coverage_tables(monthly_counts, first_target, last_target):
    """Pool counts; never average monthly percentages with unequal populations.

    Coverage is the proportion of possible stock-characteristic observations.
    It is not the proportion of stocks with every characteristic observed.
    Formation counts include stocks with an unobserved following return.
    """
    frame = monthly_counts[["asof_month", "stocks", "labels", *CHARACTERISTICS]].copy()
    frame["target_month"] = (pd.PeriodIndex(frame.asof_month, freq="M")+1).astype(str)
    frame = frame.sort_values("target_month").reset_index(drop=True)
    expected = pd.period_range(first_target, last_target, freq="M").astype(str)
    if frame.target_month.tolist() != expected.tolist():
        raise ValueError("Coverage counts must contain each target month exactly once.")
    values = frame[["stocks", "labels", *CHARACTERISTICS]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
        raise ValueError("Coverage counts must be finite nonnegative integers.")
    if frame.stocks.le(0).any() or frame[["labels", *CHARACTERISTICS]].gt(frame.stocks, axis=0).any().any():
        raise ValueError("Coverage exceeds its formation-stock denominator or a month is empty.")
    numeric = ["stocks", "labels", *CHARACTERISTICS]
    frame[numeric] = frame[numeric].astype("int64")
    frame["target_year"] = pd.PeriodIndex(frame.target_month, freq="M").year

    def grouped_rates(counts):
        output = counts[["stocks", "labels"]].copy()
        output["observed_return_percent"] = 100*output.labels/output.stocks
        output["all_characteristics_percent"] = 100*counts[list(CHARACTERISTICS)].sum(axis=1)/(output.stocks*len(CHARACTERISTICS))
        for frequency, fields in FREQUENCIES.items():
            output[f"{frequency}_percent"] = 100*counts[list(fields)].sum(axis=1)/(output.stocks*len(fields))
        return output

    monthly = grouped_rates(frame).assign(target_month=frame.target_month).set_index("target_month").reset_index()
    yearly_counts = frame.groupby("target_year", sort=True)[numeric].sum()
    annual = grouped_rates(yearly_counts).reset_index()
    annual["months"] = frame.groupby("target_year").size().to_numpy()
    periods = [("full_panel", first_target, last_target), ("initial_training", first_target, "1974-12"),
               ("initial_validation", "1975-01", "1986-12"), ("original_test", "1987-01", "2016-12"),
               ("sample_update", "2017-01", last_target)]
    feature_frequency = {name: frequency for frequency, names in FREQUENCIES.items() for name in names}
    rows = []
    for period, start, end in periods:
        subset = frame.loc[frame.target_month.between(max(start, first_target), min(end, last_target))]
        if subset.empty:
            continue
        denominator = int(subset.stocks.sum())
        counts = subset[list(CHARACTERISTICS)].sum()
        for name in CHARACTERISTICS:
            rows.append({"period": period, "first_target_month": subset.target_month.iloc[0],
                         "last_target_month": subset.target_month.iloc[-1], "characteristic": name,
                         "frequency": feature_frequency[name], "observed_stock_months": int(counts[name]),
                         "possible_stock_months": denominator, "coverage_percent": 100*counts[name]/denominator,
                         "entirely_missing_months": int(subset[name].eq(0).sum()), "months": len(subset)})
    return {"monthly": monthly, "annual": annual, "characteristics": pd.DataFrame(rows)}


def plot_coverage(annual, png_stream, svg_stream, *, fixture_only=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.rc_context({"font.size": 10, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(9, 5.2))
        if fixture_only:
            fig.suptitle("ILLUSTRATIVE LAYOUT — SYNTHETIC FIXTURE", fontsize=11, color="#a54838", y=.98)
        ax.set_title("Availability before characteristic imputation", loc="left", fontsize=15, pad=18)
        styles = [("annual", "Annual (61)", "#264f73"), ("quarterly", "Quarterly (13)", "#b65a37"),
                  ("monthly", "Monthly (20)", "#3b846c")]
        years = annual.target_year.to_numpy()
        if years.min() <= 2016 and years.max() >= 1987:
            ax.axvspan(max(years.min(), 1987), min(years.max(), 2016.5), color="#dbe8f2", alpha=.45, linewidth=0)
        if years.max() >= 2017:
            ax.axvspan(max(years.min(), 2016.5), years.max(), color="#f4e3d5", alpha=.5, linewidth=0)
        for field, label, color in styles:
            ax.plot(years, annual[f"{field}_percent"], label=label, color=color, linewidth=2)
        ax.plot(years, annual.observed_return_percent, label="Observed next return", color="#747b83", linewidth=1.6, linestyle="--")
        ax.set(xlabel="Target return year", ylabel="Observed before imputation", ylim=(0, 105))
        if len(years) > 1:
            ax.set_xlim(years.min(), years.max())
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="y", color="#d9dfe5", linewidth=.6)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=4, frameon=False, fontsize=9)
        fig.text(.1, .045, "Stock-month weighted availability, before rank filling; dates denote target returns.\n"
                 "Shading marks the original test period (1987–2016) and sample update (2017–2024).", fontsize=8.5, color="#505b65")
        fig.subplots_adjust(left=.1, right=.97, top=.84, bottom=.28)
        fig.savefig(png_stream, format="png", dpi=180)
        fig.savefig(svg_stream, format="svg")
        plt.close(fig)
