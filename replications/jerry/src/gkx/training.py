"""Fit one forecast year per task; checkpoints regenerate the stock forecasts and ablations."""

from __future__ import annotations

import json
import logging
import os
import pickle
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


from .models import (
    DEBUG_BATCH_SIZE,
    DEBUG_EPOCHS,
    MODEL_NAMES,
    LinearFit,
    fit_best,
    model_grid,
    spline_basis,
)

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Design:
    characteristics: tuple
    macros: tuple
    industries: tuple

    @property
    def width(self):
        return len(self.characteristics) * (1 + len(self.macros)) + len(self.industries)

    def matrix(self, frame):
        signals = frame.loc[:, list(self.characteristics)].to_numpy(dtype="float32")
        states = frame.loc[:, list(self.macros)].to_numpy(dtype="float32")
        if not np.isfinite(signals).all() or not np.isfinite(states).all():
            raise ValueError(
                "Model inputs contain missing values. Check characteristic imputation and macro availability."
            )
        x = np.empty((len(frame), self.width), dtype="float32")
        n = signals.shape[1]
        x[:, :n] = signals
        for j in range(len(self.macros)):
            lo = (1 + j) * n
            np.multiply(signals, states[:, j : j + 1], out=x[:, lo : lo + n])
        sic = pd.to_numeric(frame["sic2"], errors="raise").to_numpy(
            dtype=float, na_value=np.nan
        )
        for j, code in enumerate(self.industries, start=n * (1 + len(self.macros))):
            x[:, j] = sic == code
        return x

    def groups(self):
        n = len(self.characteristics)
        end = n * (1 + len(self.macros))
        for j, char in enumerate(self.characteristics):
            yield "stock", char, np.arange(j, end, n)
        yield "stock", "ind", np.arange(end, self.width)
        for j, macro in enumerate(self.macros, start=1):
            yield "macro", macro, np.arange(j * n, (j + 1) * n)


def split(panel, year, validation_years, start):
    target_date = pd.to_datetime(panel.target_date)
    formation = pd.to_datetime(panel.date)
    if not ((formation.dt.to_period("M") + 1) == target_date.dt.to_period("M")).all():
        raise ValueError(
            "Each target_date must be the month immediately after formation date."
        )
    if panel.duplicated(["permno", "target_date"]).any():
        raise ValueError("Expected unique stock/return-month rows")
    target_year = target_date.dt.year
    observed = np.isfinite(pd.to_numeric(panel.excess_return))
    tr = panel.loc[observed & target_year.between(start, year - validation_years - 1)]
    va = panel.loc[observed & target_year.between(year - validation_years, year - 1)]
    te = panel.loc[target_year.eq(year)]
    for name, frame in (("training", tr), ("validation", va), ("test", te)):
        if frame.empty:
            raise ValueError(f"No {name} observations for return year {year}")
    return tr, va, te


def model_artifacts(folder, fit, design, xt, yt, test, year, name):
    if name == "OLS-3" and isinstance(fit, LinearFit) and fit.columns is not None:
        columns = [design.characteristics[i] for i in fit.columns]
        predict = fit.intercept + test[columns].to_numpy(dtype="float32") @ fit.beta
    else:
        predict = np.concatenate(
            [fit.predict(design.matrix(test.iloc[i:i + 8192])) for i in range(0, len(test), 8192)]
        )
    rows = pd.DataFrame(
        {
            "date": pd.to_datetime(test.target_date),
            "permno": test.permno,
            "model": name,
            "prediction": predict,
        }
    ).sort_values(["date", "permno"])
    if not np.isfinite(predict).all():
        raise FloatingPointError(f"{name} generated nonfinite test predictions")
    rows.to_csv(folder / "predictions.csv", index=False)
    records = []
    if name not in ("OLS", "OLS-3"):
        groups = list(design.groups())
        delta_sse = np.zeros(len(groups))
        for i in range(0, len(yt), 4096):
            block = xt[i : i + 4096]
            y = yt[i : i + 4096].astype(float)
            base = fit.predict(block).astype(float)
            residual = y - base
            if isinstance(fit, LinearFit):
                if fit.knots is None:
                    contributions = block * fit.beta
                else:
                    basis = spline_basis(block, fit.knots)
                    contributions = (
                        (basis * fit.beta).reshape(len(y), design.width, -1).sum(axis=2)
                    )
            else:
                masked = block.copy()
            for j, (_, _, cols) in enumerate(groups):
                if isinstance(fit, LinearFit):
                    removed = contributions[:, cols].sum(axis=1)
                else:
                    masked[:, cols] = 0.0
                    removed = base - fit.predict(masked)
                    masked[:, cols] = block[:, cols]
                # (y - f_mask)^2 - (y - f)^2; signed training-sample R² drop.
                delta_sse[j] += removed @ (2 * residual + removed)
        denom = np.square(yt.astype(float)).sum()
        if denom == 0:
            raise ValueError(
                "Cannot compute R² importance for an all-zero training target"
            )
        records = [
            (year, name, k, v, float(d / denom))
            for (k, v, _), d in zip(groups, delta_sse)
        ]
    pd.DataFrame(
        records, columns=["year", "model", "kind", "variable", "delta_r2"]
    ).to_csv(folder / "importance.csv", index=False)


def train_year(
    panel,
    *,
    year,
    characteristics=None,
    macros=None,
    profile="midway",
    debug=True,
    output,
    seed=32800,
    models=MODEL_NAMES,
    industry_codes=None,
    device="cpu",
    validation_years=None,
    grid=None,
    start_year=None,
):
    """Write output/<return-year>/<model>/{fit.json,checkpoint.pkl,predictions.csv,importance.csv}.

    All inputs must already be observable on formation date; targets refer to the
    following month. Missing test labels do not stop forecasts. A partial final
    year is allowed. No parameter is estimated using test predictors or labels.
    """
    from .features import CHARS, MACROS

    if profile not in {"strict", "midway"}:
        raise ValueError("profile must be strict or midway")
    models = tuple(models)
    if not models or set(models).difference(MODEL_NAMES):
        raise ValueError("Unknown or empty model selection")
    if grid is not None and (
        not isinstance(grid, dict) or set(grid).difference(MODEL_NAMES)
    ):
        raise ValueError("grid must be a mapping keyed by recognized models")
    width = (1 if debug else 12) if validation_years is None else validation_years
    if not isinstance(width, int) or width <= 0:
        raise ValueError("validation_years must be a positive integer")
    if start_year is None and not debug:
        from settings import START_DATE

        start_year = START_DATE.year
    start = int(start_year or pd.to_datetime(panel.target_date).dt.year.min())
    year = int(year)
    tr, va, te = split(panel, year, width, start)
    industries = (
        sorted(pd.to_numeric(tr.sic2).dropna().unique())
        if industry_codes is None
        else industry_codes
    )
    design = Design(
        tuple(CHARS if characteristics is None else characteristics),
        tuple(MACROS if macros is None else macros),
        tuple(map(int, industries)),
    )
    three = (
        tuple(design.characteristics.index(s) for s in ("mvel1", "bm", "mom12m"))
        if "OLS-3" in models
        else ()
    )
    reduced = models == ("OLS-3",)
    if reduced:
        columns = [design.characteristics[i] for i in three]
        xt, xv = (f[columns].to_numpy(dtype="float32") for f in (tr, va))
    else:
        xt, xv = design.matrix(tr), design.matrix(va)
    yt, yv = [f.excess_return.to_numpy(dtype="float32") for f in (tr, va)]
    threads = max(
        1, int(os.getenv("GKX_THREADS", os.getenv("SLURM_CPUS_PER_TASK", "1")))
    )
    if any(n.startswith("NN") for n in models):
        import torch

        torch.set_num_threads(threads)
    with threadpool_limits(limits=threads):
        for name in models:
            candidates = grid[name] if grid and name in grid else model_grid(name, profile, debug)
            folder = Path(output) / str(year) / name
            folder.mkdir(parents=True, exist_ok=True)
            LOG.info(
                "Year %s: fitting %s on %s rows, %s grid candidates",
                year,
                name,
                len(tr),
                len(candidates),
            )
            run_seed = (seed + 97 * year + MODEL_NAMES.index(name) * 1009) % (2**31)
            fit, selected, scores = fit_best(
                name,
                xt,
                yt,
                xv,
                yv,
                candidates,
                (0, 1, 2) if reduced else three,
                profile,
                debug,
                run_seed,
                device,
            )
            if reduced:
                # Stored checkpoints predict on the standard full design during replay.
                fit = replace(fit, columns=three)
            model_artifacts(folder, fit, design, xt, yt, te, year, name)
            meta = {
                "year": year,
                "model": name,
                "profile": profile,
                "debug": bool(debug),
                "train_start_year": start,
                "validation_years": width,
                "train_months": [str(tr.target_date.min()), str(tr.target_date.max())],
                "validation_months": [
                    str(va.target_date.min()),
                    str(va.target_date.max()),
                ],
                "test_months": [str(te.target_date.min()), str(te.target_date.max())],
                "train_rows": len(tr),
                "validation_rows": len(va),
                "test_rows": len(te),
                "features": design.width,
                "characteristics": list(design.characteristics),
                "macros": list(design.macros),
                "sic2": list(design.industries),
                "selected": selected,
                "validation_scores": scores,
                "seed": run_seed,
                "ensemble_size": len(fit.members) if name.startswith("NN") else 1,
            }
            if isinstance(fit, LinearFit) and fit.optimizer is not None:
                meta["optimizer"] = fit.optimizer
            if name.startswith("NN"):
                meta["member_histories"] = fit.histories
                meta["network"] = {
                    "widths": [32, 16, 8, 4, 2][: int(name[2:])],
                    "batch_size": min(len(tr), DEBUG_BATCH_SIZE if debug else 10000),
                    "max_epochs": DEBUG_EPOCHS if debug else 100,
                    "patience": 5,
                    "optimizer": "Adam",
                    "hidden_layer": "linear, ReLU, batch normalization",
                }
            with (folder / "checkpoint.pkl").open("wb") as file:
                pickle.dump((design, fit, meta), file, protocol=pickle.HIGHEST_PROTOCOL)
            (folder / "fit.json").write_text(
                json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8"
            )


def replay_year(panel, *, year, output, models=MODEL_NAMES):
    """Recompute predictions and grouped training R² from *trusted local* fit files."""
    for name in models:
        folder = Path(output) / str(year) / name
        with (folder / "checkpoint.pkl").open("rb") as file:
            design, fit, meta = pickle.load(file)
        if (meta["model"], meta["year"]) != (name, year):
            raise ValueError(f"Checkpoint belongs to a different model/year: {folder}")
        tr, _, te = split(
            panel, year, meta["validation_years"], meta["train_start_year"]
        )
        with threadpool_limits(limits=max(1, int(os.getenv("GKX_THREADS", "1")))):
            model_artifacts(
                folder,
                fit,
                design,
                design.matrix(tr),
                tr.excess_return.to_numpy(dtype="float32"),
                te,
                year,
                name,
            )
