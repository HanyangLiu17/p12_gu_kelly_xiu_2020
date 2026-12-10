"""Run P12 on a local historical snapshot or on the reproducible offline fixture."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from gkx_costs import write_cost_exhibits
from gkx_diagnostics import coverage_exhibits, importance_exhibits, validation
from gkx_exhibits import generate_exhibits
from gkx_fixture import make_fixture
from gkx_inputs import public_coverage
from gkx_models import fit_predict
from gkx_panel import (
    CHARACTERISTICS,
    MACRO_PREDICTORS,
    coverage_by_year,
    panel_features,
    prepare_panel,
)
from settings import config

SOURCES = ("stocks", "annual", "quarterly", "links", "daily", "market")
ORIGINAL_END = "2016-12"
FIRST_TEST = 1987
FIRST_VALIDATION = 1975


def _read_snapshot(directory):
    directory = Path(directory)
    files = {name: directory / f"{name}.parquet" for name in SOURCES}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Local historical inputs needed: " + ", ".join(missing))
    inputs = {
        name: path if name == "daily" else pd.read_parquet(path)
        for name, path in files.items()
    }
    receipts = {}
    for name, path in files.items():
        with path.open("rb") as stream:
            receipts[name] = {
                "file": path.name,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            }
    delists_path = directory / "delists.parquet"
    if delists_path.is_file():
        inputs["delists"] = pd.read_parquet(delists_path)
        with delists_path.open("rb") as stream:
            receipts["delists"] = {
                "file": delists_path.name,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            }
    return inputs, receipts


def _calendar_counts(stocks, panel, start, end):
    dates = pd.period_range(start, end, freq="M").to_timestamp("M")
    # Input counts are indexed by formation month and shifted to the return calendar.
    eqty = (
        stocks["securitytype"].eq("EQTY")
        if "securitytype" in stocks
        else pd.Series(True, index=stocks.index)
    )
    source = stocks.assign(
        target_date=(pd.to_datetime(stocks.date).dt.to_period("M") + 1).dt.to_timestamp(
            "M"
        ),
        listing_ok=stocks.exchcd.isin((1, 2, 3)) & eqty,
        market_cap_ok=lambda df: df.listing_ok & df.market_cap.gt(0),
        formation_ok=lambda df: df.market_cap_ok
        & df.get("is_active", pd.Series(True, index=df.index)).fillna(False),
    )
    checks = source.groupby("target_date").agg(
        raw_stocks=("permno", "size"),
        listed_stocks=("listing_ok", "sum"),
        positive_cap_stocks=("market_cap_ok", "sum"),
        active_stocks=("formation_ok", "sum"),
    )
    observed = panel.groupby("target_date").agg(
        eligible=("permno", "size"), realized=("excess_return", "count")
    )
    counts = (
        checks.join(observed, how="outer")
        .reindex(dates, fill_value=0)
        .fillna(0)
        .astype("int64")
    )
    counts["calendar_gap"] = counts.realized.eq(0)
    return counts.rename_axis("target_date").reset_index()


def _select_period(predictions, importance, start, end):
    period = predictions.target_date.dt.to_period("M")
    selected = predictions.loc[
        period.between(pd.Period(start, "M"), pd.Period(end, "M"))
    ]
    years = selected.target_date.dt.year.unique()
    return selected, importance.loc[importance.year.isin(years)]


def write_period(
    predictions,
    importance,
    panel,
    monthly,
    coverage,
    counts,
    outdir,
    label,
    *,
    historical,
    original,
    prior_predictions=None,
):
    """Write one period's table, figure, and validation bundle."""
    outdir.mkdir(parents=True, exist_ok=True)
    paths = generate_exhibits(
        predictions,
        monthly,
        outdir,
        formation_panel=panel,
        size_count=1000 if historical else 12,
        plot_label=label,
        prior_predictions=prior_predictions,
    )
    importance_exhibits(importance, outdir, label)
    coverage_exhibits(coverage, outdir, label)
    write_cost_exhibits(
        pd.read_csv(paths["portfolio_monthly"], parse_dates=["target_date"]),
        pd.read_csv(paths["turnover_monthly"], parse_dates=["target_date"]),
        outdir,
        label,
    )
    counts.to_csv(outdir / "filter_counts.csv", index=False)
    tables = {
        name: pd.read_csv(path)
        for name, path in paths.items()
        if name.startswith("table_")
    }
    tables["table_04"] = pd.read_csv(outdir / "table_04.csv")
    tables["figure_05"] = pd.read_csv(outdir / "figure_05_data.csv")
    checks = validation(
        coverage, counts, tables, historical=historical, original=original
    )
    checks.to_csv(outdir / "validation.csv", index=False)
    t1 = tables["table_01"].query("universe == 'all'").set_index("model").r2_oos_pct
    return {
        "first_return": predictions.target_date.min().strftime("%Y-%m"),
        "last_return": predictions.target_date.max().strftime("%Y-%m"),
        "forecast_months": predictions.target_date.nunique(),
        "r2_oos_pct": {
            name: float(value) if pd.notna(value) else None
            for name, value in t1.items()
        },
        "validation": checks.status.value_counts().to_dict(),
    }


def run_study(
    output, *, snapshot=None, public=None, profile="course", device="cpu", jobs=1
):
    """Assemble, fit, and evaluate the original and update periods from local inputs."""
    output = Path(output)
    historical = snapshot is not None
    if historical:
        start = config("START_DATE").strftime("%Y-%m")
        end = config("END_DATE").strftime("%Y-%m")
        original_end, first_test, first_validation = (
            ORIGINAL_END,
            FIRST_TEST,
            FIRST_VALIDATION,
        )
        inputs, receipts = _read_snapshot(snapshot)
        public = Path(public)
        monthly = pd.read_parquet(public / "monthly.parquet")
        inputs["cpi"] = pd.read_parquet(public / "cpi.parquet")
        public_manifest = json.loads((public / "manifest.json").read_text())
        public_end = public_coverage(monthly, start, f"{first_test}-01")
        if public_end.to_period("M") < pd.Period(end, "M"):
            raise ValueError(
                f"Committed END_DATE exceeds public coverage through {public_end:%Y-%m}"
            )
        if pd.to_datetime(inputs["stocks"].date).max().to_period("M") < pd.Period(
            end, "M"
        ):
            raise ValueError(
                "Local monthly stock history does not cover the committed END_DATE"
            )
        label = "Historical sample"
    else:
        start, end = "2010-01", "2016-12"
        original_end, first_test, first_validation = "2014-12", 2013, 2011
        stocks, monthly = make_fixture(CHARACTERISTICS)
        inputs = {"stocks": stocks}
        receipts, public_manifest = {}, {}
        label, profile = "Synthetic test data", "smoke"

    output.mkdir(parents=True, exist_ok=True)
    stocks = inputs.pop("stocks")
    panel = prepare_panel(stocks, monthly, start=start, end=end, **inputs)
    for frequency, minimum_lag in (("annual", 6), ("quarterly", 4)):
        fiscal_date = pd.to_datetime(panel[f"{frequency}_datadate"])
        available_date = pd.to_datetime(panel[f"{frequency}_available_date"])
        first_allowed = (fiscal_date.dt.to_period("M") + minimum_lag).dt.to_timestamp(
            "M"
        )
        bad = fiscal_date.notna() & (
            available_date.isna()
            | available_date.lt(first_allowed)
            | available_date.gt(panel.date)
        )
        if bad.any():
            raise ValueError(
                f"{frequency.title()} accounting panel has {bad.sum()} lag violations"
            )
    for column in MACRO_PREDICTORS:
        if panel[column].isna().any():
            raise ValueError(f"Formation month missing public predictor {column}")
    counts = _calendar_counts(stocks, panel, start, end)
    if counts.calendar_gap.any():
        gap = counts.loc[counts.calendar_gap, "target_date"].iloc[0]
        raise ValueError(f"Panel has no realized returns in {gap:%Y-%m}")
    ranks = panel_features(panel)
    results = fit_predict(
        ranks,
        characteristics=CHARACTERISTICS,
        macros=MACRO_PREDICTORS,
        first_year=first_test,
        last_year=pd.Period(end, "M").year,
        first_validation_year=first_validation,
        profile=profile,
        device=device,
        jobs=jobs,
        importance=True,
    )
    results.selection.to_csv(output / "model_selection.csv", index=False)
    periods = {"original": (f"{first_test}-01", original_end)}
    if pd.Period(end, "M") > pd.Period(original_end, "M"):
        periods["update"] = (str(pd.Period(original_end, "M") + 1), end)
    summaries = {}
    for name, (first, last) in periods.items():
        forecast, importance = _select_period(
            results.predictions, results.importance, first, last
        )
        if forecast.empty:
            raise ValueError(f"No forecasts in {name} sample")
        coverage_first = start if name == "original" else first
        coverage_start = pd.Period(coverage_first, "M").to_timestamp("M")
        coverage_end = pd.Period(last, "M").to_timestamp("M")
        period_coverage = coverage_by_year(
            panel.loc[panel.target_date.between(coverage_start, coverage_end)]
        )
        period_counts = counts.loc[
            counts.target_date.between(coverage_start, coverage_end)
        ]
        summaries[name] = write_period(
            forecast,
            importance,
            panel,
            monthly,
            period_coverage,
            period_counts,
            output / name,
            f"{label} - {name}",
            historical=historical,
            original=name == "original",
            prior_predictions=(
                results.predictions.loc[
                    results.predictions.target_date.dt.to_period("M").eq(
                        pd.Period(first, "M") - 1
                    )
                ]
                if name == "update"
                else None
            ),
        )
    manifest = {
        "sample": label,
        "profile": profile,
        "first_training_return": start,
        "committed_end_return": end,
        "public_sources": public_manifest,
        "local_inputs": receipts,
        "periods": summaries,
    }
    (output / "run_summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    """Run the command-line study using the selected local inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--public", type=Path)
    parser.add_argument(
        "--profile", choices=("smoke", "course", "appendix"), default="course"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.snapshot is not None and args.public is None:
        parser.error("--snapshot requires --public")
    run_study(
        args.output,
        snapshot=args.snapshot,
        public=args.public,
        profile=args.profile,
        device=args.device,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
