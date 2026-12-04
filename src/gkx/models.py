"""GKX estimators and validation grids (Sections 1–2 and Appendix Table A.5).

All estimators accept decimal excess returns. The validation sample chooses one
specification each year. The test sample is never passed to the fitting code.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

MODEL_NAMES = (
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
HIDDEN = (32, 16, 8, 4, 2)
DEBUG_EPOCHS = 20
DEBUG_BATCH_SIZE = 64


def model_grid(model, profile="midway", debug=True):
    """Explicit discretization of paper ranges; RF feature counts continue by 50s."""
    if model not in MODEL_NAMES or profile not in {"strict", "midway"}:
        raise ValueError(f"Unknown model/profile: {model}/{profile}")
    small = profile == "midway"
    if model in {"OLS", "OLS-3"}:
        return [{}]
    if model in {"PCR", "PLS"}:
        counts = [1, 3] if debug else ([1, 5, 15, 30] if small else range(1, 101))
        return [{"components": int(k)} for k in counts]
    if model in {"ENet", "GLM"}:
        penalties = [0.001] if debug else np.geomspace(1e-4, 1e-1, 3 if small else 10)
        return [{"penalty": float(p)} for p in penalties]
    if model == "RF":
        depths = [2] if debug else ([2, 4] if small else range(1, 7))
        features = (
            [5]
            if debug
            else ([5, 30] if small else [3, 5, 10, 20, 30, 50, 100, 150, 200])
        )
        trees = 6 if debug else (100 if small else 300)
        return [
            {"depth": d, "features": f, "trees": trees}
            for d, f in itertools.product(depths, features)
        ]
    if model == "GBRT":
        depths = [1] if debug else [1, 2]
        rates = [0.1] if debug or small else [0.01, 0.1]
        counts = [3, 6] if debug else ([25, 100, 250] if small else range(1, 1001))
        return [
            dict(depth=d, learning_rate=r, trees=k)
            for d, r, k in itertools.product(depths, rates, counts)
        ]
    penalties = [1e-5] if debug else np.geomspace(1e-5, 1e-3, 2 if small else 5)
    rates = [0.001] if debug or small else [0.001, 0.01]
    return [
        dict(l1=float(p), learning_rate=r)
        for p, r in itertools.product(penalties, rates)
    ]


def check_candidates(name, candidates):
    keys = set(model_grid(name)[0])
    if not isinstance(candidates, list) or not candidates:
        raise ValueError(f"{name}: provide a nonempty list of candidate dictionaries")
    integers = {"components", "depth", "features", "trees"}
    for p in candidates:
        if not isinstance(p, dict) or set(p) != keys:
            raise ValueError(f"{name}: candidate requires exactly {sorted(keys)}")
        for key, value in p.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not np.isfinite(value)
            ):
                raise ValueError(f"{name}: invalid {key}={value!r}")
            if value <= 0 or (key in integers and not isinstance(value, int)):
                raise ValueError(
                    f"{name}: expected a positive {'integer' if key in integers else 'number'} for {key}"
                )


@dataclass
class LinearFit:
    beta: np.ndarray
    intercept: float
    columns: tuple | None = None
    knots: np.ndarray | None = None
    optimizer: dict | None = None

    def predict(self, x):
        if self.columns is not None:
            x = x[:, self.columns]
        if self.knots is not None:
            x = spline_basis(x, self.knots)
        return self.intercept + x @ self.beta


def moments(x, y, weights=None):
    """Centered X'WX and X'Wy, accumulating double precision without a full float64 copy."""
    p = x.shape[1]
    gram = np.zeros((p, p))
    product = np.zeros(p)
    sumx = np.zeros(p)
    sumy = 0.0
    total = 0.0
    for start in range(0, len(y), 8192):
        end = start + 8192
        block = x[start:end].astype(float, copy=False)
        target = y[start:end]
        w = np.ones(len(target)) if weights is None else weights[start:end]
        weighted = block * w[:, None]
        gram += block.T @ weighted
        product += weighted.T @ target
        sumx += weighted.sum(axis=0)
        sumy += w @ target
        total += w.sum()
    return (
        gram - np.outer(sumx, sumx) / total,
        product - sumx * sumy / total,
        sumx / total,
        sumy / total,
    )


def huber_ols(x, y, columns=None):
    if columns is not None:
        x = x[:, columns]
    weights = None
    last = None
    delta = max(np.quantile(np.abs(y - np.median(y)), 0.999), 1e-10)
    for _ in range(100):
        gram, xy, mean, ybar = moments(x, y, weights)
        eig, vectors = eigh(gram)
        keep = eig > max(eig[-1] * 1e-12, 1e-15)
        beta = vectors[:, keep] @ ((vectors[:, keep].T @ xy) / eig[keep])
        fit = LinearFit(beta, ybar - mean @ beta, columns)
        residual = y - (fit.intercept + x @ beta)
        weights = np.minimum(1.0, delta / np.maximum(np.abs(residual), 1e-15))
        if (weights == 1).all() or (
            last is not None and np.max(np.abs(last - weights)) < 1e-7
        ):
            return fit
        last = weights.copy()
    raise RuntimeError("Huber IRLS did not converge")


def component_path(name, train, y, candidates):
    """PCR and single-target PLS paths from centered training sufficient statistics."""
    gram, xy, mean, ybar = moments(train, y)
    requested = {p["components"] for p in candidates}
    limit = min(max(requested), len(y) - 1, train.shape[1])
    if name == "PCR":
        vals, vecs = eigh(gram, subset_by_index=(len(mean) - limit, len(mean) - 1))
        vals, vecs = vals[::-1], vecs[:, ::-1]
        positive = vals > max(1e-15, vals[0] * 1e-12)
        beta_path = np.cumsum(
            vecs[:, positive] * ((vecs[:, positive].T @ xy) / vals[positive]), axis=1
        )
        for k in sorted(requested):
            if k <= beta_path.shape[1]:
                beta = beta_path[:, k - 1]
                yield {"components": k}, LinearFit(beta, ybar - mean @ beta)
        return
    # Deflation in predictor coordinates. R maps each new score back to
    # original X; this retains the same predictions as PLS1/NIPALS.
    beta = np.zeros(len(mean))
    directions, loadings = [], []
    for k in range(1, limit + 1):
        norm = np.linalg.norm(xy)
        if norm < 1e-14:
            break
        w = xy / norm
        gw = gram @ w
        score_ss = w @ gw
        if score_ss <= 1e-14:
            break
        loading = gw / score_ss
        response_loading = w @ xy / score_ss
        direction = w.copy()
        for old_r, old_p in zip(directions, loadings):
            direction -= old_r * (old_p @ w)
        directions.append(direction)
        loadings.append(loading)
        beta += direction * response_loading
        if k in requested:
            yield {"components": k}, LinearFit(beta.copy(), ybar - mean @ beta)
        gram -= np.outer(gw, gw) / score_ss
        xy -= gw * response_loading


def spline_basis(x, knots):
    # Truncated quadratic splines anchored at zero, with one common intercept.
    terms = np.empty((len(x), x.shape[1], 1 + len(knots)), dtype="float32")
    terms[:, :, 0] = x
    for i, knot in enumerate(knots, 1):
        terms[:, :, i] = np.maximum(x - knot, 0.0) ** 2 - np.maximum(-knot, 0.0) ** 2
    return terms.reshape(len(x), -1)


def proximal_fit(x, y, penalty, knots, debug):
    """Accelerated proximal descent for Huber + elastic net/group lasso.

    A single intercept is unpenalized; GLM coefficients shrink jointly within
    each input's spline basis. Backtracking enforces the smooth upper bound.
    """
    delta = max(float(np.quantile(np.abs(y - np.median(y)), 0.999)), 1e-10)
    width = 1 if knots is None else 1 + len(knots)
    l2 = 0.5 * penalty if knots is None else 0.0
    l1 = 0.5 * penalty if knots is None else penalty

    def smooth(p, gradient=False):
        residual = x @ p[1:] + p[0] - y
        clipped = np.clip(residual, -delta, delta)
        value = np.mean(residual * clipped - 0.5 * clipped**2) + 0.5 * l2 * (
            p[1:] @ p[1:]
        )
        if gradient:
            grad = np.r_[clipped.mean(), x.T @ (clipped / len(y)) + l2 * p[1:]]
            return value, grad
        return value

    p = np.zeros(x.shape[1] + 1, dtype=x.dtype)
    p[0] = y.mean()
    z, step, momentum = p.copy(), 1.0, 1.0
    converged = False
    for iterations in range(1, (32 if debug else 1000) + 1):
        value, grad = smooth(z, True)
        while True:
            new = z - step * grad
            groups = new[1:].reshape(-1, width)
            norms = np.linalg.norm(groups, axis=1, keepdims=True)
            groups *= np.maximum(1.0 - step * l1 / np.maximum(norms, 1e-30), 0.0)
            change = new - z
            majorant = value + grad @ change + (change @ change) / (2 * step)
            if smooth(new) <= majorant + 1e-12 or step < 1e-12:
                break
            step *= 0.5
        if np.max(np.abs(new - p)) < 2e-7:
            p = new
            converged = True
            break
        next_momentum = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * momentum**2))
        z = new + (momentum - 1.0) / next_momentum * (new - p)
        p, momentum = new, next_momentum
    return LinearFit(
        p[1:],
        p[0],
        knots=knots,
        optimizer={
            "iterations": iterations,
            "converged": converged,
            "huber_delta": delta,
            "coefficient_tolerance": 2e-7,
        },
    )


@dataclass
class NeuralEnsemble:
    """Portable weights plus running batch-norm moments; inference needs only NumPy."""

    members: list
    histories: list

    def predict(self, x):
        result = np.zeros(len(x), dtype="float64")
        for layers in self.members:
            h = x
            for weight, bias in layers[:-1]:
                h = np.maximum(h @ weight + bias, 0.0)
            weight, bias = layers[-1]
            result += (h @ weight + bias).reshape(-1)
        return result / len(self.members)


def train_network(name, p, xt, yt, xv, yv, seed, profile, debug, device):
    import torch
    from torch import nn

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"} or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError(f"PyTorch device unavailable: {device}")
    count = 1 if debug else (2 if profile == "midway" else 10)
    epochs = DEBUG_EPOCHS if debug else 100
    batch_size = min(len(yt), DEBUG_BATCH_SIZE if debug else 10000)
    if batch_size < 2:
        raise ValueError("BatchNorm requires at least two training observations.")
    width = [xt.shape[1], *HIDDEN[: int(name[2:])]]
    members, histories = [], []
    for member in range(count):
        run_seed = seed + member
        torch.manual_seed(run_seed)
        generator = np.random.default_rng(run_seed)
        layers = []
        for a, b in zip(width, width[1:]):
            layers.extend((nn.Linear(a, b), nn.ReLU(), nn.BatchNorm1d(b)))
        layers.append(nn.Linear(width[-1], 1))
        if debug:
            # Start the small synthetic run at the intercept-only forecast.
            # Random hidden weights still distinguish features and depths.
            with torch.no_grad():
                layers[-1].weight.zero_()
                layers[-1].bias.fill_(float(np.mean(yt)))
        net = nn.Sequential(*layers).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=p["learning_rate"])
        best, best_state, stale = math.inf, None, 0
        losses = []
        for epoch in range(1, epochs + 1):
            net.train()
            order = generator.permutation(len(yt))
            # Split the final singleton together with its predecessor for BN.
            starts = list(range(0, len(yt), batch_size))
            if len(starts) > 1 and len(yt) - starts[-1] == 1:
                starts.pop()
            for lo, hi in zip(starts, starts[1:] + [len(yt)]):
                idx = order[lo:hi]
                xb = torch.from_numpy(xt[idx]).to(device)
                yb = torch.from_numpy(yt[idx]).to(device)
                prediction = net(xb).flatten()
                loss = (prediction - yb).square().mean()
                loss += p["l1"] * sum(
                    layer.weight.abs().sum()
                    for layer in net
                    if isinstance(layer, nn.Linear)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            net.eval()
            val_sse = 0.0
            with torch.no_grad():
                for lo in range(0, len(yv), batch_size):
                    xb = torch.from_numpy(xv[lo : lo + batch_size]).to(device)
                    err = net(xb).flatten().cpu().numpy() - yv[lo : lo + batch_size]
                    val_sse += float(err.astype(float) @ err)
            losses.append(val_sse / len(yv))
            if val_sse < best:
                best, stale = val_sse, 0
                best_state = copy.deepcopy(net.state_dict())
                best_epoch = epoch
            else:
                stale += 1
                if stale >= 5:
                    break
        if best_state is None:
            raise FloatingPointError("Nonfinite neural validation loss")
        net.load_state_dict(best_state)
        net.cpu().eval()
        # Appendix B.3 applies BN *after* ReLU. At inference its affine
        # transformation can therefore be folded into the next linear layer.
        affine = []
        for k in range(0, len(layers), 3):
            layer = layers[k]
            w, b = layer.weight.detach().T, layer.bias.detach()
            if k:
                bn = layers[k - 1]
                scale = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
                shift = bn.bias.detach() - bn.running_mean * scale
                b = b + shift @ w
                w = scale[:, None] * w
            affine.append((w.numpy().copy(), b.numpy().copy()))
        members.append(affine)
        histories.append(
            {"seed": run_seed, "selected_epoch": best_epoch, "validation_mse": losses}
        )
        # Verify the checkpoint's portable representation against PyTorch.
        probe = xv[:32]
        with torch.no_grad():
            expected = net(torch.from_numpy(probe)).numpy().ravel()
        np.testing.assert_allclose(
            NeuralEnsemble([affine], []).predict(probe), expected, rtol=2e-5, atol=2e-6
        )
    return NeuralEnsemble(members, histories)


def fit_best(name, xt, yt, xv, yv, candidates, three, profile, debug, seed, device):
    """Select by original decimal validation MSE. Never refit on validation rows."""
    check_candidates(name, candidates)
    scores, best, best_p, best_loss = [], None, None, math.inf

    def consider(p, fit, prediction=None):
        nonlocal best, best_p, best_loss
        if prediction is None:
            prediction = np.concatenate(
                [fit.predict(xv[n : n + 8192]) for n in range(0, len(xv), 8192)]
            )
        mse = float(np.mean((prediction.astype(float) - yv) ** 2))
        if not np.isfinite(mse):
            raise FloatingPointError(f"Nonfinite validation MSE for {name}, {p}")
        scores.append({"params": p, "validation_mse": mse})
        if mse < best_loss:
            best, best_p, best_loss = fit, p, mse

    if name in {"OLS", "OLS-3"}:
        consider({}, huber_ols(xt, yt, three if name == "OLS-3" else None))
    elif name in {"PCR", "PLS"}:
        for p, fit in component_path(name, xt, yt, candidates):
            consider(p, fit)
    elif name == "GBRT":
        # Nested boosting stages share one fit per (depth, rate).
        specs = sorted({(p["depth"], p["learning_rate"]) for p in candidates})
        for depth, rate in specs:
            counts = {
                p["trees"]
                for p in candidates
                if p["depth"] == depth and p["learning_rate"] == rate
            }
            fit = GradientBoostingRegressor(
                loss="huber",
                alpha=0.999,
                max_depth=depth,
                n_estimators=max(counts),
                learning_rate=rate,
                random_state=seed,
            ).fit(xt, yt)
            for step, prediction in enumerate(fit.staged_predict(xv), 1):
                if step in counts:
                    consider(
                        dict(depth=depth, learning_rate=rate, trees=step),
                        fit,
                        prediction,
                    )
        # The winning tree prefix is the model scored on validation.
        best = copy.copy(best)
        best.estimators_ = best.estimators_[: best_p["trees"]].copy()
        best.n_estimators = best.n_estimators_ = best_p["trees"]
    else:
        knots = (
            np.quantile(xt, [0.25, 0.5, 0.75], axis=0).astype("float32")
            if name == "GLM"
            else None
        )
        features = spline_basis(xt, knots) if knots is not None else xt
        for p in candidates:
            if name in {"ENet", "GLM"}:
                fit = proximal_fit(features, yt, p["penalty"], knots, debug)
            elif name == "RF":
                fit = RandomForestRegressor(
                    n_estimators=p["trees"],
                    max_depth=p["depth"],
                    max_features=min(p["features"], xt.shape[1]),
                    n_jobs=-1,
                    random_state=seed,
                ).fit(xt, yt)
            else:
                fit = train_network(
                    name, p, xt, yt, xv, yv, seed, profile, debug, device
                )
            consider(p, fit)
    if best is None:
        raise ValueError(
            f"No identifiable {name} candidate in this training fold. Reduce component counts or check data."
        )
    return best, best_p, scores
