"""Stage only aggregate exhibits from both periods of a historical run."""

import argparse
import csv
import json
import re
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from gkx_models import MODEL_NAMES
from gkx_report import DATAFRAMES, FIGURES, TABLES

PERIODS = ("original", "update")
PERIOD_FIELDS = (
    "first_return",
    "last_return",
    "forecast_months",
    "r2_oos_pct",
    "validation",
)
IDENTIFIERS = {"permno", "permco", "gvkey", "cusip", "ncusip"}


def _public_summary(manifest, profile):
    """Select and validate report metadata without copying the internal manifest."""
    if (
        manifest.get("sample") != "Historical sample"
        or manifest.get("profile") != profile
        or set(manifest.get("periods", {})) != set(PERIODS)
    ):
        raise ValueError(
            f"Publication requires a historical {profile} run with both periods"
        )
    periods = {
        period: {key: manifest["periods"][period][key] for key in PERIOD_FIELDS}
        for period in PERIODS
    }
    for period, first in zip(PERIODS, ("1987-01", "2017-01"), strict=True):
        info = periods[period]
        last = "2016-12" if period == "original" else manifest["committed_end_return"]
        if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", last) or last < first:
            raise ValueError(f"Invalid final month for {period}")
        months = len(pd.period_range(first, last, freq="M"))
        if (
            (info["first_return"], info["last_return"], info["forecast_months"])
            != (first, last, months)
            or set(info["r2_oos_pct"]) != set(MODEL_NAMES)
            or any(
                type(value) not in (int, float) for value in info["r2_oos_pct"].values()
            )
            or not set(info["validation"]).issubset(
                {"pass", "missing", "outside tolerance"}
            )
            or any(type(value) is not int for value in info["validation"].values())
        ):
            raise ValueError(f"Incomplete historical {profile} summary for {period}")
    return {
        "sample": "Historical sample",
        "profile": profile,
        "committed_end_return": periods["update"]["last_return"],
        "periods": periods,
        "snapshot_manifest": {"provider": "CRSP and Compustat via WRDS"},
        "public_providers": ["Welch–Goyal", "Kenneth French Data Library", "FRED"],
    }


def _validate_csv(path):
    """Reject empty tables and stock or firm identifiers."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        columns = {name.lower().strip() for name in (rows.fieldnames or ())}
        if not columns or columns & IDENTIFIERS or not (first := next(rows, None)):
            raise ValueError(f"Expected a populated aggregate table in {path}")
        if path.name == "table_01.csv":
            expected = {
                (universe, model)
                for universe in ("all", "top_1000", "bottom_1000")
                for model in MODEL_NAMES
            }
            keys = [(row["universe"], row["model"]) for row in [first, *rows]]
            if len(keys) != len(expected) or set(keys) != expected:
                raise ValueError(f"Incomplete forecast accuracy table in {path}")


def stage(source, output, profile="course"):
    """Copy recognized report inputs and produce a public run summary."""
    summary = _public_summary(
        json.loads((source / "run_summary.json").read_text()), profile
    )
    names = {
        *(f"{key}.csv" for key in TABLES),
        *(file for file, *_ in DATAFRAMES.values()),
        *(f"{key}.png" for key in FIGURES),
    }
    if output.exists():
        raise FileExistsError(f"Choose a new publication destination: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        for period in PERIODS:
            (staging / period).mkdir(parents=True)
            counts = source / period / "filter_counts.csv"
            period_names = names | ({"filter_counts.csv"} if counts.is_file() else set())
            for name in sorted(period_names):
                path = source / period / name
                if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
                    raise ValueError(f"Expected a regular exhibit file at {path}")
                if path.suffix == ".csv":
                    _validate_csv(path)
                elif not path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError(f"Expected a PNG exhibit at {path}")
                shutil.copyfile(path, staging / period / name)
        for name in ("component_grid_sensitivity.csv", "nn_ensemble_sensitivity.csv"):
            comparison = source / name
            if comparison.is_file():
                if comparison.is_symlink():
                    raise ValueError(f"Expected a regular comparison file at {comparison}")
                _validate_csv(comparison)
                shutil.copyfile(comparison, staging / name)
        (staging / "run_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--profile", choices=("course", "appendix", "diagnostic"), default="course"
    )
    args = parser.parse_args()
    stage(args.source, args.output, args.profile)
