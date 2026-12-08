"""Compare nested three- and ten-member NN4 ensembles for the 1987 forecast."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch
from check_gkx_component_grid import _write_design
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx_models import (  # noqa: E402
    KEYS,
    NN_WIDTHS,
    _neural_member,
    _neural_training_arrays,
    _torch_predict,
    _validation_loss,
)
from gkx_panel import CHARACTERISTICS, MACRO_PREDICTORS  # noqa: E402
from gkx_training import _run  # noqa: E402


def compare_ensembles(prepared, output):
    """Vary member count at the course checkpoint's selected hyperparameters."""
    manifest, checkpoints, _ = _run(prepared, output, "course")
    first = manifest["first_test"]
    if first != 1987:
        raise ValueError("This comparison requires the 1987 historical forecast")
    checkpoint = checkpoints / str(first) / "NN4"
    recorded = json.loads((checkpoint / "selection.json").read_text())
    params = recorded["parameters"]
    course_size = params["ensemble"]
    if (recorded["year"], recorded["model"], recorded["profile"], course_size) != (
        first,
        "NN4",
        "course",
        3,
    ):
        raise ValueError("Expected the 1987 course NN4 checkpoint with three members")
    saved = pd.read_parquet(
        checkpoint / "predictions.parquet",
        columns=[*KEYS, "excess_return", "prediction"],
    )
    device = recorded["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Replay requires CUDA because the saved course fit used it")

    panel = ds.dataset(prepared / "panel.parquet")
    date = ds.field("target_date")
    realized = ds.field("excess_return").is_valid()
    start = pd.Timestamp(manifest["first_validation"], 1, 1)
    origin = pd.Timestamp(first, 1, 1)
    end = pd.Timestamp(first + 1, 1, 1)
    fit = (date < start) & realized
    valid = (date >= start) & (date < origin) & realized
    held_out = (date >= origin) & (date < end)
    codes = sorted(
        {
            code
            for batch in panel.to_batches(
                columns=["sic2"], filter=fit, use_threads=False
            )
            for code in batch.column(0).drop_null().unique().to_pylist()
        }
    )
    expected = (
        recorded["train_rows"],
        recorded["validation_rows"],
        recorded["forecast_rows"],
        recorded["industry_dummies"],
        recorded["first_validation_year"],
    )
    sizes = tuple(panel.count_rows(filter=window) for window in (fit, valid, held_out))
    if (*sizes, len(codes), start.year) != expected:
        raise ValueError("Prepared panel and checkpoint use different forecast windows")
    test_keys = panel.to_table(
        columns=KEYS, filter=held_out, use_threads=False
    ).to_pandas()
    pd.testing.assert_frame_equal(test_keys, saved[KEYS], check_dtype=False)

    width = len(CHARACTERISTICS) * (len(MACRO_PREDICTORS) + 1) + len(codes)
    scratch_bytes = sum(sizes) * width * np.dtype("float32").itemsize
    if shutil.disk_usage(output).free < scratch_bytes:
        raise OSError(
            f"NN4 design matrices require {scratch_bytes / 1024**3:.2f} GiB of disk"
        )

    with TemporaryDirectory(prefix=".nn-ensemble-", dir=output) as scratch:
        directory = Path(scratch)
        x, y = _write_design(panel, fit, directory / "fit", codes)
        vx, vy = _write_design(panel, valid, directory / "validation", codes)
        tx, ty = _write_design(panel, held_out, directory / "test", codes)
        if not np.isfinite(y).all() or not np.isfinite(vy).all() or np.isinf(ty).any():
            raise ValueError("Forecast windows contain invalid realized returns")
        np.testing.assert_array_equal(ty, saved.excess_return.to_numpy(np.float32))
        neural_x, neural_y, neural_vx = _neural_training_arrays(x, y, vx, device)
        threads = torch.get_num_threads()
        jobs = recorded["jobs"]
        if device == "cpu":
            torch.set_num_threads(jobs)
        try:
            with threadpool_limits(limits=jobs):
                rows = _fit_members(
                    neural_x,
                    neural_y,
                    neural_vx,
                    vy,
                    tx,
                    ty,
                    recorded,
                    saved.prediction.to_numpy(),
                )
        finally:
            if device == "cpu":
                torch.set_num_threads(threads)
    return pd.DataFrame(rows)


def _fit_members(x, y, vx, vy, tx, ty, recorded, saved):
    """Fit each seed once and include the course replay in the larger ensemble."""
    params = recorded["parameters"]
    year = recorded["year"]
    device = recorded["device"]
    course_size = params["ensemble"]
    scored = np.isfinite(ty)
    actual = ty[scored].astype("float64")
    denominator = np.square(actual).sum()
    if denominator == 0:
        raise ValueError("Out-of-sample R² requires nonzero realized returns")
    # This is the initial member seed used by fit_predict for every 1987 candidate.
    first_seed = 32_800 + year * 100
    forecasts, validation, best_epochs, rows = [], [], [], []
    for member in range(10):
        seed = first_seed + member
        model, epoch = _neural_member(
            x,
            y,
            vx,
            vy,
            NN_WIDTHS[:4],
            params["learning_rate"],
            params["penalty"],
            params["epochs_cap"],
            params["batch_size"],
            seed,
            device,
        )
        best_epochs.append(epoch)
        forecasts.append(_torch_predict(model, tx, device))
        validation.append(_torch_predict(model, vx, device))
        print(f"Fitted 1987 NN4 member {member + 1}/10 (seed {seed})", flush=True)
        size = member + 1
        if size not in (course_size, 10):
            continue
        prediction = np.mean(forecasts, axis=0)
        validation_mse = _validation_loss(vy, np.mean(validation, axis=0))
        if not np.isfinite(prediction).all() or not np.isfinite(validation_mse):
            raise ValueError(
                f"The {size}-member ensemble produced non-finite predictions"
            )
        if size == course_size:
            if best_epochs != params["best_epochs"]:
                raise ValueError("Replayed course members selected different epochs")
            np.testing.assert_allclose(prediction, saved, rtol=5e-5, atol=3e-6)
            np.testing.assert_allclose(
                validation_mse, recorded["validation_mse"], rtol=5e-7, atol=1e-8
            )
        r2 = 100 * (1 - np.square(actual - prediction[scored]).sum() / denominator)
        rows.append(
            {
                "model": "NN4",
                "first_test_year": year,
                "ensemble_members": size,
                "learning_rate": params["learning_rate"],
                "penalty": params["penalty"],
                "batch_size": params["batch_size"],
                "epochs_cap": params["epochs_cap"],
                "seed_start": first_seed,
                "seed_end": seed,
                "best_epochs": json.dumps(best_epochs),
                "validation_mse": validation_mse,
                "oos_r2_pct": r2,
                "oos_r2_change_pp": 0.0 if not rows else r2 - rows[0]["oos_r2_pct"],
                "scored_returns": len(actual),
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare_ensembles(args.prepared, args.output)
    with TemporaryDirectory(prefix=".nn-results-", dir=args.output) as scratch:
        destination = args.output / "nn_ensemble_sensitivity.csv"
        staged = Path(scratch) / destination.name
        result.to_csv(staged, index=False)
        # Keep the existing result intact until the complete CSV is available.
        staged.replace(destination)
    print(result.to_string(index=False))
