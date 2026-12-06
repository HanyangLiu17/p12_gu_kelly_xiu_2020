"""Train-only annual fits and validation selection for all 13 GKX models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .characteristic_schema import CHARACTERISTICS
from .linear_models import component_paths, fit_huber
from .nonlinear_models import fit_candidates
from .spline_design import SplineState, WithIntercept


class ColumnView:
    def __init__(self, values, columns):
        self.values, self.columns = values, np.asarray(columns, dtype=int)
        self.shape, self.ndim, self.dtype = (values.shape[0], len(columns)), 2, values.dtype

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        return self.values[rows][..., self.columns]


@dataclass
class ScaleState:
    means: np.ndarray
    scales: np.ndarray
    continuous: int

    @classmethod
    def fit(cls, training, continuous, batch_size=32768):
        continuous = min(continuous, training.shape[1])
        count, mean, m2 = 0, np.zeros(continuous), np.zeros(continuous)
        for lo in range(0, training.shape[0], batch_size):
            block = np.asarray(training[lo:lo+batch_size], dtype=float)[:, :continuous]
            n, current = len(block), block.mean(axis=0)
            delta = current-mean
            m2 += ((block-current)**2).sum(axis=0)+delta**2*count*n/(count+n)
            mean += delta*n/(count+n)
            count += n
        if count < 2:
            raise ValueError("At least two training rows required for scaling.")
        scales = np.sqrt(np.maximum(m2/(count-1), 0))
        scales[scales == 0] = 1
        return cls(mean, scales, continuous)

    def transform(self, values):
        return ScaledMatrix(values, self)


class ScaledMatrix:
    def __init__(self, values, state):
        self.values, self.state = values, state
        self.shape, self.ndim, self.dtype = values.shape, 2, np.dtype("float32")

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        block = np.array(self.values[rows], dtype="float32", copy=True)
        k = self.state.continuous
        block[..., :k] = (block[..., :k]-self.state.means)/self.state.scales
        return block


@dataclass
class ForecastFit:
    estimator: object
    columns: object = None
    scale: object = None
    spline: object = None
    explicit_intercept: bool = False

    def design(self, raw):
        values = ColumnView(raw, self.columns) if self.columns is not None else raw
        if self.scale is not None:
            values = self.scale.transform(values)
        if self.spline is not None:
            values = self.spline.transform(values)
        return WithIntercept(values) if self.explicit_intercept else values

    def predict(self, raw, batch_size=8192):
        values = self.design(raw)
        predicted = np.concatenate([self.estimator.predict(values[lo:lo+batch_size])
                                    for lo in range(0, values.shape[0], batch_size)])
        if predicted.shape != (values.shape[0],) or not np.isfinite(predicted).all():
            raise ValueError("Invalid annual-model forecasts.")
        return predicted


def fit_annual_model(name, xt, yt, xv, yv, protocol, *, seed, threads=1, device="cpu", progress=lambda _: None):
    """No test arrays or test targets are accepted by this interface.

    Explicit discretizations/Huber calibration are recorded in the committed
    protocol. A validation-selected fit remains a training-only estimator; no
    final pooling with validation is performed. Formal NN calls use 10 members.
    """
    fixed = {"rf_trees": 300, "rf_depths": [1, 2, 3, 4, 5, 6],
             "rf_features": [3, 5, 10, 20, 30, 50, 100, 150, 200],
             "boosting_depths": [1, 2], "boosting_learning_rates": [.01, .1],
             "boosting_tree_count_min": 1, "boosting_tree_count_max": 1000,
             "neural_ensemble_members": 10, "neural_epochs": 100, "neural_batch_size": 10000,
             "neural_patience": 5, "neural_penalty_log10_start": -5, "neural_penalty_log10_end": -3,
             "neural_penalty_points": 5, "neural_learning_rates": [.001, .01]}
    if any(protocol.get(key) != value for key, value in fixed.items()):
        raise ValueError("Protocol differs from the implemented strict nonlinear grid; review before fitting.")
    if not np.allclose(protocol["spline_knots"], [0., 1/3, 2/3]) or protocol["huber_delta_quantile"] != .999:
        raise ValueError("Protocol differs from the implemented spline/Huber conventions.")
    yt, yv = np.asarray(yt, dtype=float), np.asarray(yv, dtype=float)
    if (yt.shape != (xt.shape[0],) or yv.shape != (xv.shape[0],) or xt.shape[1] != xv.shape[1]
            or len(yt) < 2 or not len(yv) or not np.isfinite(yt).all() or not np.isfinite(yv).all()):
        raise ValueError("Invalid annual train/validation samples.")
    scores, best, best_parameters, best_mse = [], None, None, np.inf
    delta = float(np.quantile(np.abs(yt), protocol["huber_delta_quantile"]))
    delta = max(delta, np.finfo(float).eps)

    def consider(parameters, fitted):
        nonlocal best, best_parameters, best_mse
        prediction = fitted.predict(xv)
        mse = float(np.mean((prediction-yv)**2))
        result = {"parameters": parameters, "validation_mse": mse}
        if hasattr(fitted.estimator, "stationarity"):
            result.update(stationarity=float(fitted.estimator.stationarity), iterations=int(fitted.estimator.iterations))
        scores.append(result)
        if mse < best_mse:
            best, best_parameters, best_mse = fitted, parameters, mse
        progress({"model": name, **result})

    if name in ["PCR", "PLS"]:
        counts = [k for k in protocol["component_counts"] if k <= min(xt.shape[1], len(yt)-1)]
        paths = component_paths(xt, yt, max(counts), method=name)
        for k in counts:
            if k in paths:
                consider({"components": k}, ForecastFit(paths[k]))
    elif name in ["OLS+H", "OLS-3+H", "ENet+H", "GLM+H"]:
        columns = [CHARACTERISTICS.index(column) for column in ["mvel1", "bm", "mom12m"]] if name == "OLS-3+H" else None
        train = ColumnView(xt, columns) if columns is not None else xt
        spline, scale, groups = None, None, None
        if name == "GLM+H":
            spline = SplineState.fit(train, knot_count=3)
            matrix = WithIntercept(spline.transform(train))
            groups = np.r_[0, spline.groups+1]
        else:
            scale = ScaleState.fit(train, 3 if columns is not None else min(846, train.shape[1]))
            matrix = WithIntercept(scale.transform(train))
        penalties = (np.logspace(protocol["penalty_log10_start"], protocol["penalty_log10_end"],
                                  protocol["penalty_points"])[::-1] if name in ["ENet+H", "GLM+H"] else [0.])
        initial = None
        for penalty in penalties:
            fitted = fit_huber(matrix, yt, delta=delta, lam=float(penalty), rho=protocol["elastic_net_rho"],
                               groups=groups, unpenalized=[0], initial=initial,
                               max_iter=protocol["huber_max_iterations"], tolerance=protocol["huber_stationarity_tolerance"])
            initial = fitted.coef.copy()
            consider({"lambda": float(penalty), "huber_delta": delta},
                     ForecastFit(fitted, columns, scale, spline, explicit_intercept=True))
    elif name in ["RF", "GBRT+H", "NN1", "NN2", "NN3", "NN4", "NN5"]:
        scale = ScaleState.fit(xt, min(846, xt.shape[1])) if name.startswith("NN") else None
        train, validation = (scale.transform(xt), scale.transform(xv)) if scale else (xt, xv)
        if name.startswith("NN"):
            import torch
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        fitted, best_parameters, scores = fit_candidates(name, train, yt, validation, yv, seed=seed, threads=threads, device=device)
        best = ForecastFit(fitted, scale=scale)
        best_mse = min(item["validation_mse"] for item in scores)
    else:
        raise ValueError(f"Unknown paper model: {name}")
    if best is None:
        raise RuntimeError(f"No identifiable annual fit for {name}.")
    return best, {"model": name, "selected_parameters": best_parameters, "validation_mse": best_mse,
                  "candidates": scores, "train_rows": len(yt), "validation_rows": len(yv),
                  "test_data_used_for_selection": False, "validation_refitted_into_training": False}
