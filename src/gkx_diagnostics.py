"""Summarize data coverage, ablation importance, and prespecified comparison checks."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from gkx_panel import CHARACTERISTICS, MACRO_PREDICTORS

matplotlib.use("Agg")
from matplotlib import pyplot as plt

# Original sample only. Values transcribed from published Tables 1, 3, 5, 7 and 8.
# Compare in displayed units. Limits are provisional before seeing historical estimates.
TABLE_1 = {
    "all": [
        -3.46,
        0.16,
        0.27,
        0.26,
        0.11,
        0.19,
        0.33,
        0.34,
        0.33,
        0.39,
        0.40,
        0.39,
        0.36,
    ],
    "top_1000": [
        -11.28,
        0.31,
        -0.14,
        0.06,
        0.25,
        0.14,
        0.63,
        0.52,
        0.49,
        0.62,
        0.70,
        0.67,
        0.64,
    ],
    "bottom_1000": [
        -1.30,
        0.17,
        0.42,
        0.34,
        0.20,
        0.30,
        0.35,
        0.32,
        0.38,
        0.46,
        0.45,
        0.47,
        0.42,
    ],
}
MODELS = (
    "OLS",
    "OLS-3",
    "PLS",
    "PCR",
    "ENet",
    "GLM",
    "RF",
    "GBRT",
    "NN1",
    "NN2",
    "NN3",
    "NN4",
    "NN5",
)
MACRO_MODEL_LABELS = {"ENet": "ENet+H", "GLM": "GLM+H", "GBRT": "GBRT+H"}
BENCHMARKS = {
    "S&P 500": 0.99,
    "SMB": 0.99,
    "HML": 0.97,
    "RMW": 0.95,
    "CMA": 0.99,
    "UMD": 0.96,
}
REFERENCE_FILE = (
    Path(__file__).resolve().parents[1] / "data_manual/gkx/published_cells.csv"
)
FIGURE_5_TOP_20 = frozenset(
    "mom1m mvel1 mom12m chmom maxret indmom retvol dolvol sp turn agr nincr "
    "rd_mve std_turn mom6m mom36m ep chcsho securedind idiovol".split()
)


def _check(name, observed, target, tolerance, *, floor=False):
    passed = np.isfinite(observed) and (
        observed >= target - tolerance if floor else abs(observed - target) <= tolerance
    )
    return {
        "check": name,
        "observed": observed,
        "reference": target,
        "tolerance": tolerance,
        "rule": "minimum" if floor else "absolute difference",
        "difference": observed - target,
        "status": (
            "pass"
            if passed
            else "outside tolerance" if np.isfinite(observed) else "missing"
        ),
    }


def validation(coverage, stage_counts, tables, *, historical, original):
    """Evaluate raw coverage and published reference checks with explicit denominators."""
    observed_names = set(coverage.characteristic.dropna().unique())
    exact_universe = len(observed_names & set(CHARACTERISTICS))
    checks = [
        _check("Number of characteristics", exact_universe, 94, 0),
        _check(
            "Characteristics with some raw data",
            coverage.loc[coverage.characteristic.isin(CHARACTERISTICS)]
            .groupby("characteristic")["observed"]
            .sum()
            .gt(0)
            .sum(),
            94,
            0,
        ),
    ]
    if stage_counts is not None:
        checks.append(_check("Return calendar gaps", stage_counts.calendar_gap.sum(), 0, 0))
    if historical:
        benchmark = (
            tables["table_05"].drop_duplicates("portfolio").set_index("portfolio")
        )
        for name, target in BENCHMARKS.items():
            actual = benchmark.reference_correlation.get(name, np.nan)
            checks.append(
                _check(f"{name} return correlation", actual, target, 0.05, floor=True)
            )
    if historical and original:
        t1 = tables["table_01"].set_index(["universe", "model"])
        for universe, targets in TABLE_1.items():
            for model, expected in zip(MODELS, targets, strict=True):
                tolerance = 2.0 if model == "OLS" else 0.25
                actual = t1.r2_oos_pct.get((universe, model), np.nan)
                checks.append(
                    _check(
                        f"Table 1 / {universe} / {model}", actual, expected, tolerance
                    )
                )
        references = pd.read_csv(REFERENCE_FILE, dtype={"row": str})
        for table, rows in references.groupby("exhibit", sort=False):
            keyname = rows.keyname.iloc[0]
            if table == "table_04":
                source = tables[table].set_index(tables[table].columns[0]).stack()
            else:
                column_model = "column_model" if table == "table_03" else "model"
                source = tables[table].set_index([keyname, column_model]).stack()
            for entry in rows.itertuples(index=False):
                key = (entry.row, entry.model)
                metric = entry.metric
                if table != "table_04":
                    key += (metric,)
                checks.append(
                    _check(
                        f"{table} / {entry.row} / {entry.model} / {metric}",
                        source.get(key, np.nan),
                        entry.published,
                        entry.tolerance,
                    )
                )
        figure5 = tables.get("figure_05")
        if figure5 is not None:
            observed = set(figure5.iloc[:20, 0])
            checks.append(
                _check(
                    "Figure 5 / top-20 overlap",
                    len(observed & FIGURE_5_TOP_20),
                    20,
                    8,
                    floor=True,
                )
            )
    return pd.DataFrame(checks)


def coverage_exhibits(coverage, outdir, label):
    """Export detailed and decade-level pre-imputation counts and a coverage plot."""
    coverage.to_csv(outdir / "coverage_yearly.csv", index=False)
    count = (
        coverage.assign(decade=coverage.year.floordiv(10).mul(10))
        .groupby(["decade", "frequency"], as_index=False)[["observed", "stock_months"]]
        .sum()
    )
    count["coverage_pct"] = count.observed.div(count.stock_months).mul(100)
    count.to_csv(outdir / "table_coverage.csv", index=False)
    yearly = coverage.groupby(["year", "frequency"])[["observed", "stock_months"]].sum()
    rate = yearly.observed.div(yearly.stock_months).mul(100).unstack("frequency")
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    for name in rate:
        ax.plot(rate.index, rate[name], marker="o", markersize=3, label=name.title())
    ax.set(
        xlabel="Formation year",
        ylabel="Observed characteristic cells (%)",
        ylim=(-3, 104),
        title=f"Pre-imputation coverage | {label}",
    )
    ax.legend(ncols=3)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(outdir / "figure_coverage.png", dpi=160)
    plt.close(fig)


def write_macro_importance_chart(csv_path, image_path, label=None):
    """Draw the grouped bar chart for Table 4 from exported percentage shares."""
    shares = pd.read_csv(csv_path, index_col="variable").reindex(MACRO_PREDICTORS)
    models = [name for name in MODELS[2:] if name in shares]
    colors = (
        "#ccd600",
        "#fac618",
        "#f8a329",
        "#9cbc44",
        "#49b76b",
        "#1eaa9a",
        "#1da4bd",
        "#168fd4",
        "#3569bf",
        "#384ca6",
        "#432f89",
    )
    fig, ax = plt.subplots(figsize=(11, 3.75), layout="constrained")
    if shares[models].count().any():
        positions = np.arange(len(shares))
        width = 0.84 / len(models)
        for index, (name, color) in enumerate(zip(models, colors, strict=False)):
            offset = (index - (len(models) - 1) / 2) * width
            ax.bar(
                positions + offset,
                shares[name].div(100),
                width,
                color=color,
                label=MACRO_MODEL_LABELS.get(name, name),
            )
        ax.set_xticks(positions, [name.removeprefix("macro_") for name in shares.index])
        ax.set_ylabel("Importance share (%)")
        title = "Table 4. Macro predictor importance shares"
        if label:
            title = f"{title} | {label}"
        ax.set_title(title, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(0, color="#424242", linewidth=0.8)
        values = shares[models].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size:
            lo = min(0.0, float(finite.min()) / 100.0)
            if lo > -0.002:
                lo = 0.0
            hi = max(0.05, float(finite.max()) / 100.0)
            pad = max(0.02, 0.08 * (hi - lo))
            ax.set_ylim(lo - (pad if lo < 0 else 0.0), hi + pad)
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.PercentFormatter(xmax=1.0, decimals=0)
        )
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, fontsize=8)
    else:
        ax.set_axis_off()
        ax.text(
            0.5, 0.5, "Macro predictor importance shares are unavailable.",
            ha="center", va="center", transform=ax.transAxes,
        )
    fig.savefig(image_path, dpi=160)
    plt.close(fig)


def importance_exhibits(observations, outdir, label):
    """Reproduce top-20 importance, across-model characteristic ranks and macro shares."""
    if observations.empty:
        raise ValueError("The report requires fitted-model ablation results")
    results = {}
    for category in ("characteristic", "macro"):
        sample = observations.loc[observations.kind.eq(category)]
        means = sample.groupby(["variable", "model"]).importance.mean().unstack("model")
        means = means.reindex(columns=[name for name in MODELS if name in means])
        denominator = means.sum(axis=0)
        results[category] = (
            means.div(denominator.where(denominator.abs().gt(1e-14))) * 100
        )
    chars, macro = results["characteristic"], results["macro"]
    macro_path = outdir / "table_04.csv"
    macro.reindex(MACRO_PREDICTORS).to_csv(macro_path)
    write_macro_importance_chart(macro_path, outdir / "table_04_chart.png", label=label)
    chars.to_csv(outdir / "figure_04_data.csv")

    paper_models = ("PLS", "PCR", "ENet", "GLM", "RF", "GBRT", "NN2", "NN3")
    shown = [model for model in paper_models if model in chars]
    if not shown:
        shown = list(chars.columns)
    nmodels = len(shown)
    fig, axes = plt.subplots(
        (nmodels + 3) // 4,
        4,
        figsize=(13, 3.6 * ((nmodels + 3) // 4)),
        squeeze=False,
        layout="constrained",
    )
    for ax, name in zip(axes.flat, shown, strict=False):
        top = chars[name].dropna().nlargest(20).sort_values()
        ax.barh(top.index, top, color="#17658a")
        ax.tick_params(axis="y", labelsize=6)
        ax.set(
            title=MACRO_MODEL_LABELS.get(name, name),
            xlabel="Importance share (%)",
        )
    for ax in list(axes.flat)[nmodels:]:
        ax.set_visible(False)
    fig.suptitle(f"Figure 4. Characteristic importance by model | {label}")
    fig.savefig(outdir / "figure_04.png", dpi=165)
    plt.close(fig)

    yearly = observations.loc[observations.kind.eq("characteristic")].copy()
    yearly["rank"] = yearly.groupby(["year", "model"]).importance.rank(
        ascending=False, method="max"
    )
    ranks = yearly.groupby(["variable", "model"])["rank"].mean().unstack("model")
    ranks = ranks.reindex(columns=chars.columns)
    order = ranks.sum(axis=1).sort_values(kind="stable").index
    ranks = ranks.reindex(order)
    ranks.to_csv(outdir / "figure_05_data.csv")
    fig, ax = plt.subplots(figsize=(8.2, max(4.5, len(ranks) * 0.175)), layout="constrained")
    colors = ax.imshow(
        ranks, cmap="Blues_r", aspect="auto", vmin=1.0, vmax=float(max(len(ranks), 1))
    )
    ax.set_xticks(
        range(len(ranks.columns)),
        [MACRO_MODEL_LABELS.get(c, c) for c in ranks.columns],
        rotation=45,
        ha="right",
    )
    ax.set_yticks(range(len(ranks)), ranks.index, fontsize=6)
    ax.set_title(f"Figure 5. Characteristic importance rank | {label}")
    colorbar = fig.colorbar(colors, ax=ax, label="Average annual rank (1 = highest)")
    colorbar.ax.invert_yaxis()
    fig.savefig(outdir / "figure_05.png", dpi=165)
    plt.close(fig)


def verify_replication(path, *, update=False):
    """Require the historical checks for the selected evaluation period."""
    checks = pd.read_csv(path)
    expected_rows = len(BENCHMARKS) + 3
    if not update:
        references = pd.read_csv(REFERENCE_FILE, dtype={"row": str})
        expected_rows += sum(map(len, TABLE_1.values())) + len(references) + 1
    if len(checks) != expected_rows or not checks.check.is_unique:
        period = "update" if update else "original"
        raise ValueError(
            f"Expected {expected_rows} distinct checks for the {period} historical sample"
        )
    expected_keys = {
        "Number of characteristics",
        "Characteristics with some raw data",
        "Return calendar gaps",
        *(f"{name} return correlation" for name in BENCHMARKS),
    }
    if not update:
        expected_keys.update(
            f"Table 1 / {universe} / {model}"
            for universe in TABLE_1
            for model in MODELS
        )
        expected_keys.update(
            f"{entry.exhibit} / {entry.row} / {entry.model} / {entry.metric}"
            for entry in references.itertuples(index=False)
        )
        expected_keys.add("Figure 5 / top-20 overlap")
    if set(checks.check) != expected_keys:
        raise ValueError("Validation file check names do not match expected schema")
    exhibit = checks.check.str.split(" / ", n=1).str[0]
    status = (
        checks.groupby([exhibit.rename("check"), "status"])
        .size()
        .unstack(fill_value=0)
    )
    print(status.to_string())
    return bool(checks.status.eq("pass").all())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=verify_replication.__doc__)
    parser.add_argument("validation_csv", type=Path)
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    raise SystemExit(0 if verify_replication(args.validation_csv, update=args.update) else 1)
