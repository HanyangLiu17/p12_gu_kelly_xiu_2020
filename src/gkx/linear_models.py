"""B estimation kernels: exact paper-form Huber/penalty and component regressions.

The Huber objective is mean(H), not half-mean(H), plus the displayed penalty in
GKX equations (6)-(8). No residual-scale parameter or hidden ridge penalty is
estimated. Huber delta, design/intercept conventions, and tuning grids must be
set explicitly by the annual runner. These kernels do not choose a sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinearFit:
    coef: np.ndarray
    intercept: float = 0.0
    iterations: int = 0
    objective: float = np.nan
    stationarity: float = np.nan

    def predict(self, x, batch_size=32_768):
        if not hasattr(x, "shape"):
            x = np.asarray(x)
        if len(x.shape) != 2 or x.shape[1] != len(self.coef) or batch_size < 1:
            raise ValueError("Prediction design dimension or batch size is invalid.")
        predicted = np.empty(x.shape[0])
        for start in range(0, x.shape[0], batch_size):
            predicted[start:start + batch_size] = (
                np.asarray(x[start:start + batch_size]) @ self.coef + self.intercept)
        if not np.isfinite(predicted).all():
            raise ValueError("Nonfinite model forecasts.")
        return predicted


def validate_xy(x, y):
    # Keep lazy spline matrices/memmaps lazy; only individual batches become dense.
    if not hasattr(x, "shape") or not hasattr(x, "__getitem__"):
        x = np.asanyarray(x)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != len(y) or not len(y):
        raise ValueError("Require a nonempty N-by-P design and matching target vector.")
    if x.shape[1] == 0 or not np.isfinite(y).all():
        raise ValueError("Empty design or nonfinite targets.")
    return x, y


def huber_value_gradient(x, y, coef, delta, batch_size=32_768):
    """Evaluate mean H and its gradient in bounded batches (also accepts memmaps)."""
    if delta <= 0 or not np.isfinite(delta) or batch_size < 1:
        raise ValueError("Huber delta must be positive/finite, and batch_size positive.")
    value, gradient = 0.0, np.zeros(x.shape[1], dtype=float)
    for start in range(0, len(y), batch_size):
        block = np.asarray(x[start:start + batch_size], dtype=float)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite design values; resolve preprocessing before estimation.")
        error = block @ coef - y[start:start + batch_size]
        absolute = np.abs(error)
        value += np.where(absolute <= delta, error**2, 2 * delta * absolute - delta**2).sum()
        gradient += 2 * block.T @ np.clip(error, -delta, delta)
    return float(value / len(y)), gradient / len(y)


def penalty_and_prox(p, lam, rho, groups, unpenalized):
    if lam < 0 or not np.isfinite(lam) or not 0 <= rho <= 1:
        raise ValueError("Require finite lambda >= 0 and rho in [0,1].")
    mask = np.ones(p, dtype=bool)
    if unpenalized is not None:
        indices = np.asarray(unpenalized, dtype=int)
        if np.any(indices < 0) or np.any(indices >= p):
            raise ValueError("Unpenalized coefficient index outside the design.")
        mask[indices] = False
    if groups is not None:
        groups = np.asarray(groups)
        if groups.ndim != 1 or len(groups) != p or np.any(groups < 0):
            raise ValueError("Require one nonnegative group identifier per coefficient.")
        if unpenalized is not None and np.any(mask) and np.any(~mask):
            for group in np.unique(groups):
                flags = mask[groups == group]
                if flags.any() and not flags.all():
                    raise ValueError("A penalty group cannot mix penalized/unpenalized terms.")
        group_indices = [np.flatnonzero((groups == group) & mask) for group in np.unique(groups)]

        def penalty(coef):
            return lam * sum(np.linalg.norm(coef[index]) for index in group_indices)

        def prox(coef, step):
            result = coef.copy()
            for index in group_indices:
                norm = np.linalg.norm(result[index])
                if norm:
                    result[index] *= max(0.0, 1 - step * lam / norm)
            return result
    else:
        def penalty(coef):
            return lam * ((1 - rho) * np.abs(coef[mask]).sum() + 0.5 * rho * (coef[mask] @ coef[mask]))

        def prox(coef, step):
            result = coef.copy()
            values = result[mask]
            result[mask] = (np.sign(values) * np.maximum(np.abs(values) - step * lam * (1 - rho), 0)
                            / (1 + step * lam * rho))
            return result
    return penalty, prox


def fit_huber(x, y, *, delta, lam=0.0, rho=0.5, groups=None, unpenalized=None,
              initial=None, max_iter=3000, tolerance=1e-7, batch_size=32_768):
    """Accelerated proximal gradient with backtracking and a stationarity check.

    An intercept, if desired, must be a design column with its index explicitly
    listed as unpenalized. Group lasso uses lambda*sum(||beta_g||_2), without a
    sqrt(group-size) multiplier. Nonconvergence raises; it is never labeled a fit.
    """
    x, y = validate_xy(x, y)
    if max_iter < 1 or tolerance <= 0:
        raise ValueError("max_iter and tolerance must be positive.")
    p = x.shape[1]
    penalty, prox = penalty_and_prox(p, lam, rho, groups, unpenalized)
    coef = np.zeros(p) if initial is None else np.asarray(initial, dtype=float).copy()
    if coef.shape != (p,) or not np.isfinite(coef).all():
        raise ValueError("Invalid initial coefficient vector.")
    momentum, acceleration, lipschitz = coef.copy(), 1.0, 1.0
    value_at_coef, _ = huber_value_gradient(x, y, coef, delta, batch_size)
    old_objective = value_at_coef + penalty(coef)
    for iteration in range(1, max_iter + 1):
        value, gradient = huber_value_gradient(x, y, momentum, delta, batch_size)
        for _ in range(60):
            candidate = prox(momentum - gradient / lipschitz, 1 / lipschitz)
            candidate_value, candidate_gradient = huber_value_gradient(x, y, candidate, delta, batch_size)
            change = candidate - momentum
            bound = value + gradient @ change + 0.5 * lipschitz * (change @ change)
            if candidate_value <= bound + 1e-14 * max(1.0, abs(value)):
                break
            lipschitz *= 2
        else:
            raise RuntimeError("Huber line search failed; inspect design scaling.")
        objective = candidate_value + penalty(candidate)
        stationarity = lipschitz * np.linalg.norm(
            candidate - prox(candidate - candidate_gradient / lipschitz, 1 / lipschitz), ord=np.inf)
        if stationarity <= tolerance:
            return LinearFit(candidate, iterations=iteration, objective=objective,
                             stationarity=float(stationarity))
        next_acceleration = (1 + np.sqrt(1 + 4 * acceleration**2)) / 2
        if objective > old_objective:
            # Adaptive restart damps momentum on an ill-conditioned design.
            momentum, next_acceleration = candidate.copy(), 1.0
        else:
            momentum = candidate + (acceleration - 1) / next_acceleration * (candidate - coef)
        coef, acceleration, old_objective = candidate, next_acceleration, objective
    raise RuntimeError(f"Huber fit did not converge in {max_iter} iterations; stationarity={stationarity:.3g}.")


def component_paths(x, y, max_components, *, method, batch_size=32_768):
    """PCR or SIMPLS paths using training-only means/scales and sufficient stats.

    Only a P-by-P matrix and batches are materialized. All returned coefficients
    apply to the original input scale. The validation sample later selects K;
    neither validation nor test observations enter these moments/components.
    """
    x, y = validate_xy(x, y)
    n, p = x.shape
    if method not in ("PCR", "PLS") or not 1 <= max_components <= min(p, n - 1):
        raise ValueError("Require method PCR/PLS and a feasible positive component count.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    # Stable blockwise Chan covariance; avoids subtracting two large raw moments.
    count, mean_x, mean_y = 0, np.zeros(p), 0.0
    gram, cross = np.zeros((p, p)), np.zeros(p)
    for start in range(0, n, batch_size):
        block, target = np.asarray(x[start:start + batch_size], dtype=float), y[start:start + batch_size]
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite design values.")
        size, block_mean_x, block_mean_y = len(block), block.mean(axis=0), float(target.mean())
        dx, dy = block_mean_x - mean_x, block_mean_y - mean_y
        centered_x, centered_y = block - block_mean_x, target - block_mean_y
        gram += centered_x.T @ centered_x + np.outer(dx, dx) * count * size / (count + size)
        cross += centered_x.T @ centered_y + dx * dy * count * size / (count + size)
        mean_x += dx * size / (count + size)
        mean_y += dy * size / (count + size)
        count += size
    scale = np.sqrt(np.maximum(np.diag(gram), 0) / (n - 1))
    scale[scale == 0] = 1
    gram = gram / np.outer(scale, scale)
    cross = cross / scale
    paths = {}

    def save(k, beta):
        coef = beta / scale
        paths[k] = LinearFit(coef, float(mean_y - mean_x @ coef))

    if method == "PCR":
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
        threshold = np.finfo(float).eps * p * max(float(eigenvalues[0]), 1e-30)
        rank = int((eigenvalues > threshold).sum())
        beta = np.zeros(p)
        for k in range(1, min(max_components, rank) + 1):
            vector = eigenvectors[:, k - 1]
            beta += vector * (vector @ cross) / eigenvalues[k - 1]
            save(k, beta.copy())
    else:
        s, basis, beta = cross.copy(), [], np.zeros(p)
        threshold = np.finfo(float).eps * max(np.linalg.norm(cross), 1e-30) * p
        for k in range(1, max_components + 1):
            norm_s = np.linalg.norm(s)
            if norm_s <= threshold:
                break
            direction = s / norm_s
            norm_t = np.sqrt(max(float(direction @ gram @ direction), 0.0))
            if norm_t <= np.finfo(float).eps:
                break
            direction /= norm_t
            loading, q = gram @ direction, float(cross @ direction)
            v = loading.copy()
            # Two passes control loss of orthogonality in later components.
            for _ in range(2):
                for previous in basis:
                    v -= previous * (previous @ v)
            norm_v = np.linalg.norm(v)
            if norm_v <= np.finfo(float).eps * max(np.linalg.norm(loading), 1e-30):
                break
            v /= norm_v
            basis.append(v)
            s -= v * (v @ s)
            beta += direction * q
            save(k, beta.copy())
    if not paths:
        raise ValueError("No identifiable predictive component in the training design.")
    return paths
