"""Compare the course and appendix component grids on the first full forecast year."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx_models import (
    _component_fits,
    _crossproducts,
    _design,
    _macro_standardization,
    _validation_loss,
)  # noqa: E402
from gkx_panel import CHARACTERISTICS, MACRO_PREDICTORS  # noqa: E402
from gkx_training import _run  # noqa: E402


def _training_macro_stats(panel, selection):
    frame = panel.to_table(
        columns=["date", *MACRO_PREDICTORS], filter=selection, use_threads=False
    ).to_pandas()
    return _macro_standardization(frame, MACRO_PREDICTORS)


def _write_design(panel, selection, destination, codes, macro_stats=None):
    columns = ["excess_return", "sic2", *CHARACTERISTICS, *MACRO_PREDICTORS]
    width = len(CHARACTERISTICS) * (len(MACRO_PREDICTORS) + 1) + len(codes)
    size = panel.count_rows(filter=selection)
    design = np.memmap(destination, mode="w+", dtype="float32", shape=(size, width))
    returns = np.empty(size, dtype="float32")
    offset = 0
    for batch in panel.to_batches(
        columns=columns,
        filter=selection,
        batch_size=8192,
        use_threads=False,
        batch_readahead=1,
        fragment_readahead=1,
    ):
        data = batch.to_pandas()
        stop = offset + len(data)
        design[offset:stop] = _design(
            data, CHARACTERISTICS, MACRO_PREDICTORS, codes, macro_stats
        )
        returns[offset:stop] = data.excess_return
        offset = stop
    if offset != size:
        raise ValueError("Prepared panel changed while reading the forecast window")
    design.flush()
    return design, returns


def compare_grids(prepared, output):
    """Recompute first-year PLS and PCR with the two prespecified grids."""
    manifest, checkpoints, _ = _run(prepared, output, "course")
    first = manifest["first_test"]
    panel = ds.dataset(prepared / "panel.parquet")
    date = ds.field("target_date")
    realized = ds.field("excess_return").is_valid()
    start = pd.Timestamp(manifest["first_validation"], 1, 1)
    origin = pd.Timestamp(first, 1, 1)
    end = pd.Timestamp(first + 1, 1, 1)
    fit = (date < start) & realized
    valid = (date >= start) & (date < origin) & realized
    held_out = (date >= origin) & (date < end) & realized
    codes = {
        code
        for batch in panel.to_batches(columns=["sic2"], filter=fit, use_threads=False)
        for code in batch.column(0).drop_null().unique().to_pylist()
    }
    macro_stats = _training_macro_stats(panel, fit)
    with TemporaryDirectory(prefix=".component-grid-", dir=output) as scratch:
        x, y = _write_design(
            panel, fit, Path(scratch) / "fit", sorted(codes), macro_stats
        )
        vx, vy = _write_design(
            panel, valid, Path(scratch) / "validation", sorted(codes), macro_stats
        )
        tx, ty = _write_design(
            panel, held_out, Path(scratch) / "test", sorted(codes), macro_stats
        )
        covariance, correlation, mean_x, mean_y = _crossproducts(vx, vy)
        variance = vy.astype(float).var()
        denominator = np.square(ty.astype(float)).sum()
        course = {1, 3, 5, 10, 20, 35}
        appendix = set(range(1, 101))

        def score(candidate):
            _, model = candidate
            beta = model.beta
            offset = mean_x @ beta + model.intercept - mean_y
            return (
                variance + beta @ covariance @ beta - 2 * beta @ correlation + offset**2
            )

        rows = []
        for model in ("PLS", "PCR"):
            fits = list(_component_fits(x, y, model, appendix))
            checkpoint = checkpoints / str(first) / model
            recorded = json.loads((checkpoint / "selection.json").read_text())
            if (len(y), len(vy)) != (
                recorded["train_rows"],
                recorded["validation_rows"],
            ):
                raise ValueError(
                    "Grid comparison and saved forecast use different windows"
                )
            for label, grid in (("course", course), ("appendix", appendix)):
                components, fitted = min(
                    (candidate for candidate in fits if candidate[0] in grid), key=score
                )
                prediction = fitted.predict(tx)
                validation_mse = _validation_loss(vy, fitted.predict(vx))
                np.testing.assert_allclose(
                    validation_mse, score((components, fitted)), rtol=5e-7, atol=1e-8
                )
                if label == "course":
                    if components != recorded["parameters"]["components"]:
                        raise ValueError(
                            "Course grid selection differs from the saved fit"
                        )
                    saved = pd.read_parquet(checkpoint / "predictions.parquet")
                    observed = saved.loc[saved.excess_return.notna(), "prediction"]
                    np.testing.assert_allclose(
                        observed.to_numpy(), prediction, atol=3e-6, rtol=5e-5
                    )
                rows.append(
                    {
                        "model": model,
                        "first_test_year": first,
                        "grid": label,
                        "components": components,
                        "validation_mse": validation_mse,
                        "oos_r2_pct": 100
                        * (1 - np.square(ty - prediction).sum() / denominator),
                        "scored_returns": len(ty),
                    }
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare_grids(args.prepared, args.output)
    result.to_csv(args.output / "component_grid_sensitivity.csv", index=False)
    print(result.to_string(index=False))
