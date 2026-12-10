"""Train and assemble restartable forecasts from a prepared GKX study bundle."""

import argparse
import errno
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from pyarrow import default_memory_pool
from pyarrow.parquet import ParquetFile

from gkx_exhibits import STOCK_FIELDS
from gkx_models import (
    BASELINE_FEATURES,
    DIAGNOSTIC_FIT_ROWS,
    KEYS,
    MODEL_NAMES,
    PROFILES,
    fit_predict,
)
from gkx_panel import CHARACTERISTICS, MACRO_PREDICTORS
from gkx_study import write_period

FORECAST_FIELDS = (*KEYS, "excess_return", "market_cap", "ret")
CHECKPOINT_FILES = ("predictions.parquet", "importance.parquet", "selection.json")


def _sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _run(prepared, output, profile):
    manifest_path = prepared / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    panel = prepared / "panel.parquet"
    stat = panel.stat()
    versions = {
        "prepared_sha256": _sha256(manifest_path),
        "panel_bytes": stat.st_size,
        "panel_revision": manifest.get("panel_sha256", stat.st_mtime_ns),
        "model_sha256": _sha256(Path(__file__).with_name("gkx_models.py")),
        "cuda_splines_sha256": _sha256(Path(__file__).with_name("gkx_cuda_splines.py")),
        "training_sha256": _sha256(Path(__file__)),
        "uv_lock_sha256": _sha256(Path(__file__).parents[1] / "uv.lock"),
        "nn_macro_scale": os.environ.get("GKX_NN_MACRO_SCALE") == "1",
        "checkpoint_version": 2,
        "profile": profile,
    }
    run_id = hashlib.sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest()
    return manifest, output / "checkpoints" / run_id[:20], versions


def _expected_years(manifest):
    end_year = pd.Period(manifest["committed_end_return"], "M").year
    return range(manifest["first_test"], end_year + 1)


def _checkpoint(run_dir, year, model):
    return run_dir / str(year) / model


def _is_complete(path):
    return all((path / filename).is_file() for filename in CHECKPOINT_FILES)


def _publish_checkpoint(staged, path):
    try:
        staged.rename(path)
    except OSError as exc:
        if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not _is_complete(path):
            raise


def _save_checkpoint(run_dir, result, device, jobs, elapsed_seconds=None):
    selection = result.selection.iloc[0].to_dict()
    year, model = selection["year"], selection["model"]
    path = _checkpoint(run_dir, year, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [field for field in FORECAST_FIELDS if field in result.predictions]
    with TemporaryDirectory(dir=path.parent, prefix=f".{model}-") as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        result.predictions[[*names, "prediction"]].to_parquet(
            staged / "predictions.parquet", index=False
        )
        result.importance.to_parquet(staged / "importance.parquet", index=False)
        selection |= {"device": device, "jobs": jobs}
        if elapsed_seconds is not None:
            selection["elapsed_seconds"] = round(float(elapsed_seconds), 3)
        (staged / "selection.json").write_text(
            json.dumps(selection, indent=2, allow_nan=False) + "\n"
        )
        _publish_checkpoint(staged, path)
    timing = f" ({elapsed_seconds:.1f}s)" if elapsed_seconds is not None else ""
    print(f"Saved {year} {model}{timing}", flush=True)


def train_checkpoints(
    prepared,
    output,
    profile,
    *,
    first_year=None,
    last_year=None,
    years_list=None,
    models,
    device,
    jobs,
):
    """Save each model-year forecast atomically, resuming completed results."""
    manifest, run_dir, _ = _run(prepared, output, profile)
    years = _expected_years(manifest)
    if years_list is not None:
        selected_years = sorted(set(years_list))
        if not selected_years or any(y not in years for y in selected_years):
            raise ValueError(f"Choose forecast years between {years[0]} and {years[-1]}")
    else:
        first_year = years[0] if first_year is None else first_year
        last_year = years[-1] if last_year is None else last_year
        if first_year not in years or last_year not in years or first_year > last_year:
            raise ValueError(f"Choose forecast years between {years[0]} and {years[-1]}")
        selected_years = list(range(first_year, last_year + 1))
    if len(set(models)) != len(models) or jobs < 1:
        raise ValueError("Choose distinct models and a positive job count")
    remaining = {
        year: tuple(
            model
            for model in models
            if not _is_complete(_checkpoint(run_dir, year, model))
        )
        for year in selected_years
    }
    remaining = {year: names for year, names in remaining.items() if names}
    if not remaining:
        print("Selected model-year forecasts are complete", flush=True)
        return
    sparse_only = all(names == ("OLS-3",) for names in remaining.values())
    predictors = BASELINE_FEATURES if sparse_only else CHARACTERISTICS
    if not sparse_only:
        predictors = (*predictors, *MACRO_PREDICTORS, "sic2")
    columns = list(dict.fromkeys((*FORECAST_FIELDS, *predictors)))
    dates = [("target_date", "<", pd.Timestamp(max(remaining) + 1, 1, 1))]
    panel = pd.read_parquet(
        prepared / "panel.parquet",
        columns=columns,
        filters=dates,
        use_threads=False,
        pre_buffer=False,
    )
    default_memory_pool().release_unused()
    if not panel.target_date.is_monotonic_increasing:
        panel.sort_values(["target_date", "permno"], ignore_index=True, inplace=True)

    last_tick = [time.monotonic()]

    def save(result):
        now = time.monotonic()
        elapsed = now - last_tick[0]
        last_tick[0] = now
        selection = result.selection.iloc[0]
        model_device = (
            device
            if selection.model.startswith("NN")
            else selection.parameters.get("device", "cpu")
        )
        _save_checkpoint(run_dir, result, model_device, jobs, elapsed_seconds=elapsed)
        if device == "cuda" and model_device == "cuda":
            import torch

            # The next model sizes its resident design from available VRAM.
            # Release unused cached blocks after the fit and its checkpoint.
            torch.cuda.empty_cache()

    for year, names in remaining.items():
        print(f"Training {year} ({', '.join(names)})", flush=True)
        last_tick[0] = time.monotonic()
        # The study-wide first year fixes the rolling validation window's width.
        yearly_panel = panel.iloc[
            : panel.target_date.searchsorted(pd.Timestamp(year + 1, 1, 1))
        ]
        fit_predict(
            yearly_panel,
            characteristics=CHARACTERISTICS,
            macros=MACRO_PREDICTORS,
            first_year=years[0],
            last_year=years[-1],
            first_validation_year=manifest["first_validation"],
            forecast_years=(year,),
            model_names=names,
            profile=profile,
            importance=True,
            device=device,
            jobs=jobs,
            on_result=save,
        )


def _paths_by_year(run_dir, years):
    return {
        year: {model: _checkpoint(run_dir, year, model) for model in MODEL_NAMES}
        for year in years
    }


def _missing(paths):
    return [
        f"{year}/{model}"
        for year, models in paths.items()
        for model, path in models.items()
        if not _is_complete(path)
    ]


def inherit_checkpoints(prepared, output, profile, prefix_prepared, prefix_output):
    """Reuse completed forecasts for the byte-verified original panel prefix."""
    manifest, run_dir, _ = _run(prepared, output, profile)
    prefix, prefix_run, prefix_versions = _run(prefix_prepared, prefix_output, profile)
    expected = manifest.get("prepared_prefix", {})
    if (
        expected.get("manifest_sha256") != prefix_versions["prepared_sha256"]
        or expected.get("panel_sha256") != prefix.get("panel_sha256")
        or any(
            manifest[key] != prefix[key]
            for key in ("first_training_return", "first_test", "first_validation")
        )
    ):
        raise ValueError("Extension preparation did not verify this original panel")
    copied = 0
    for year, models in _paths_by_year(prefix_run, _expected_years(prefix)).items():
        for model, source in models.items():
            destination = _checkpoint(run_dir, year, model)
            if not _is_complete(source) or _is_complete(destination):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=destination.parent, prefix=f".{model}-") as tmp:
                staged = Path(tmp) / "result"
                shutil.copytree(source, staged)
                _publish_checkpoint(staged, destination)
            copied += 1
    print(f"Inherited {copied} model-year forecasts", flush=True)


def _read_forecasts(paths, first, last):
    first = pd.Period(first, "M").to_timestamp("M")
    last = pd.Period(last, "M").to_timestamp("M")
    model_dtype = pd.CategoricalDtype(MODEL_NAMES, ordered=True)
    filters = [("target_date", ">=", first), ("target_date", "<=", last)]
    forecasts = []
    for year in range(first.year, last.year + 1):
        for model, path in paths[year].items():
            result = pd.read_parquet(path / "predictions.parquet", filters=filters)
            result["model"] = pd.Categorical.from_codes(
                [MODEL_NAMES.index(model)] * len(result), dtype=model_dtype
            )
            forecasts.append(result)
    return pd.concat(forecasts, ignore_index=True)


def _period_coverage(monthly_coverage, first, last):
    start = pd.Period(first, "M").to_timestamp("M")
    end = pd.Period(last, "M").to_timestamp("M")
    coverage = monthly_coverage.loc[monthly_coverage.target_date.between(start, end)]
    coverage = coverage.groupby(
        ["year", "characteristic", "frequency"], as_index=False
    ).agg(observed=("observed", "sum"), stock_months=("stock_months", "sum"))
    coverage["coverage"] = coverage.observed / coverage.stock_months
    return coverage


def _forecast_coverage(forecasts, counts, months):
    """Confirm complete finite predictions against independent panel counts."""
    finite_pred = np.isfinite(forecasts["prediction"].to_numpy(dtype=float, na_value=np.nan))
    finite_ret = np.isfinite(forecasts["excess_return"].to_numpy(dtype=float, na_value=np.nan))
    checked = forecasts.assign(_finite_pred=finite_pred, _finite_ret=finite_ret)
    coverage = checked.groupby(["target_date", "model"], observed=True).agg(
        forecast_rows=("prediction", "size"),
        finite_forecasts=("_finite_pred", "sum"),
        realized_returns=("_finite_ret", "sum"),
    )
    index = pd.MultiIndex.from_product(
        [months.to_timestamp("M"), MODEL_NAMES], names=["target_date", "model"]
    )
    coverage = coverage.reindex(index).reset_index()
    expected = counts[["target_date", "eligible", "realized"]]
    coverage = coverage.merge(expected, on="target_date", validate="m:1")
    if (
        len(coverage) != len(index)
        or not coverage.forecast_rows.eq(coverage.eligible).all()
        or not coverage.finite_forecasts.eq(coverage.eligible).all()
        or not coverage.realized_returns.eq(coverage.realized).all()
    ):
        raise ValueError(
            "Model-month forecast coverage differs from prepared panel counts"
        )
    return coverage


def assemble_checkpoints(prepared, output, profile, *, paths=None, provenance=None):
    """Require every model and year before writing the original and update exhibits."""
    manifest, run_dir, versions = _run(prepared, output, profile)
    if paths is None:
        paths = _paths_by_year(run_dir, _expected_years(manifest))
    if provenance is not None:
        versions = provenance
        manifest = {**manifest, "selection_policy": provenance}
    missing = _missing(paths)
    if missing:
        examples = ", ".join(missing[:8])
        raise ValueError(f"Missing {len(missing)} model-year checkpoints ({examples})")
    selection_rows, importance_rows = [], []
    for models in paths.values():
        for path in models.values():
            selection_rows.append(json.loads((path / "selection.json").read_text()))
            frame = pd.read_parquet(path / "importance.parquet")
            if not frame.empty:
                importance_rows.append(frame)
    selection = pd.DataFrame(selection_rows)
    selection.to_csv(output / "model_selection.csv", index=False)
    importance = pd.concat(importance_rows, ignore_index=True)
    monthly = pd.read_parquet(prepared / "monthly.parquet")
    counts = pd.read_parquet(prepared / "filter_counts.parquet")
    coverage = pd.read_parquet(prepared / "coverage.parquet")
    panel_path = prepared / "panel.parquet"
    if manifest.get("panel_sha256") and _sha256(panel_path) != manifest["panel_sha256"]:
        raise ValueError("Ranked panel checksum differs from preparation manifest")
    schema = ParquetFile(panel_path).schema_arrow.names
    panel = pd.read_parquet(
        panel_path,
        columns=[
            "date",
            "permno",
            *(field for field in STOCK_FIELDS if field in schema),
        ],
    )
    original_end = manifest["original_end"]
    end = manifest["committed_end_return"]
    periods = {"original": (f'{manifest["first_test"]}-01', original_end)}
    if pd.Period(end, "M") > pd.Period(original_end, "M"):
        periods["update"] = (str(pd.Period(original_end, "M") + 1), end)
    summaries = {}
    for name, (first, last) in periods.items():
        print(f"Assembling {name} exhibits", flush=True)
        forecast = _read_forecasts(paths, first, last)
        month_range = pd.period_range(first, last, freq="M")
        if (
            not pd.PeriodIndex(forecast.target_date, freq="M")
            .unique()
            .equals(month_range)
        ):
            # Forecasts are sorted within each year/model, and every year starts
            # with the first model, so each first occurrence must be chronological.
            raise ValueError(f"{name} forecasts have a return-calendar gap")
        forecast_coverage = _forecast_coverage(forecast, counts, month_range)
        first_year = month_range[0].year
        last_year = month_range[-1].year
        importance_period = importance.loc[
            importance.year.between(first_year, last_year)
        ]
        coverage_first = (
            manifest["first_training_return"] if name == "original" else first
        )
        coverage_start = pd.Period(coverage_first, "M").to_timestamp("M")
        coverage_end = month_range[-1].to_timestamp("M")
        prior = None
        if name == "update":
            previous_month = str(month_range[0] - 1)
            prior = _read_forecasts(paths, previous_month, previous_month)
        summaries[name] = write_period(
            forecast,
            importance_period,
            panel,
            monthly,
            _period_coverage(coverage, coverage_first, last),
            counts.loc[counts.target_date.between(coverage_start, coverage_end)],
            output / name,
            f'{manifest["sample"]} - {name}',
            historical=manifest.get("historical", True),
            original=name == "original",
            prior_predictions=prior,
        )
        forecast_coverage.to_csv(output / name / "forecast_counts.csv", index=False)
        del forecast
    summary = manifest | {
        "profile": profile,
        "forecast_inputs": versions,
        "training_code_sha256": _sha256(Path(__file__)),
        "periods": summaries,
    }
    if profile == "diagnostic":
        summary["diagnostic_configuration"] = {
            "description": (
                "Reduced fitting and validation run with full out-of-sample forecasts"
            ),
            "fit_and_validation_row_limit_each": DIAGNOSTIC_FIT_ROWS,
            "sampling": "Uniform without replacement, separate within each window",
            "sampling_seed": "32800 + forecast year",
            "hyperparameters": "Reduced grids, one member per neural ensemble",
            "neural_epoch_limit": 12,
            "neural_batch_size": 512,
        }
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    """Run training, read progress, or generate the exhibits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="course")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--first-year", type=int)
    train.add_argument("--last-year", type=int)
    train.add_argument(
        "--years",
        nargs="+",
        type=int,
        help="explicit list of forecast years for multi-server sharding",
    )
    train.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train.add_argument("--jobs", type=int, default=1)
    commands.add_parser("status")
    commands.add_parser("assemble")
    inherit = commands.add_parser("inherit")
    inherit.add_argument("--prefix-prepared", type=Path, required=True)
    inherit.add_argument("--prefix-output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train_checkpoints(
            args.prepared,
            args.output,
            args.profile,
            first_year=args.first_year,
            last_year=args.last_year,
            years_list=args.years,
            models=args.models,
            device=args.device,
            jobs=args.jobs,
        )
    elif args.command == "status":
        manifest, run_dir, _ = _run(args.prepared, args.output, args.profile)
        paths = _paths_by_year(run_dir, _expected_years(manifest))
        total = len(paths) * len(MODEL_NAMES)
        print(f"{total - len(_missing(paths))}/{total} model-year forecasts complete")
        for year, models in paths.items():
            complete = [model for model, path in models.items() if _is_complete(path)]
            if complete:
                print(f"{year} {', '.join(complete)}")
    elif args.command == "inherit":
        inherit_checkpoints(
            args.prepared,
            args.output,
            args.profile,
            args.prefix_prepared,
            args.prefix_output,
        )
    else:
        assemble_checkpoints(args.prepared, args.output, args.profile)


if __name__ == "__main__":
    main()
