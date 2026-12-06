"""Exact Huber sufficient statistics with conservative residual screening.

H(r) = r**2 - max(abs(r)-delta, 0)**2. The quadratic part is
evaluated from training Gram moments; only potentially nonquadratic rows need
another matrix product. Cauchy-Schwarz bounds include every possible outlier.
The original batched loss/gradient independently certify every returned fit.
No observation is removed from the loss or from hyperparameter selection.
"""

from __future__ import annotations

import numpy as np

from .linear_models import LinearFit, huber_value_gradient, penalty_and_prox, validate_xy


class HuberMoments:
    def __init__(self, x, y, delta, batch_size=8192, progress=lambda _: None):
        self.x, self.y = validate_xy(x, y)
        if delta <= 0 or not np.isfinite(delta) or batch_size < 1:
            raise ValueError("Positive finite Huber delta and positive batch size required.")
        self.delta, self.batch_size = float(delta), batch_size
        n, p = self.x.shape
        self.gram, self.cross = np.zeros((p, p)), np.zeros(p)
        self.row_norm = np.empty(n)
        for lo in range(0, n, batch_size):
            block = np.asarray(self.x[lo:lo+batch_size], dtype=float)
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite training design.")
            self.gram += block.T @ block
            self.cross += block.T @ self.y[lo:lo+batch_size]
            self.row_norm[lo:lo+len(block)] = np.linalg.norm(block, axis=1)
            if lo == 0 or lo+batch_size >= n or lo//batch_size % 16 == 0:
                progress({"phase": "huber_training_moments", "rows": min(lo+batch_size, n), "total_rows": n})
        self.gram /= n
        self.cross /= n
        self.target_square = float(self.y @ self.y/n)
        self.anchor = np.zeros(p)
        self.anchor_residual = -self.y.copy()
        self.full_refreshes, self.residual_rows = 0, 0

    def value_gradient(self, coef):
        coef = np.asarray(coef, dtype=float)
        if coef.shape != self.anchor.shape or not np.isfinite(coef).all():
            raise ValueError("Invalid Huber coefficient vector.")
        n = len(self.y)
        radius = np.linalg.norm(coef-self.anchor)
        bound = np.abs(self.anchor_residual)+self.row_norm*radius
        magnitude = self.row_norm*(np.linalg.norm(coef)+np.linalg.norm(self.anchor))
        margin = 64*np.finfo(float).eps*(len(coef)+1)*(1+bound+self.delta+magnitude)
        possible = np.flatnonzero(bound >= self.delta-margin)
        refreshed = len(possible) > max(1, n//5)
        if refreshed:
            residual = np.empty(n)
            for lo in range(0, n, self.batch_size):
                block = np.asarray(self.x[lo:lo+self.batch_size], dtype=float)
                residual[lo:lo+len(block)] = block @ coef-self.y[lo:lo+len(block)]
            self.anchor, self.anchor_residual = coef.copy(), residual
            possible = np.flatnonzero(np.abs(residual) >= self.delta)
            self.full_refreshes += 1
            self.residual_rows += n
        gram_coef = self.gram @ coef
        value = float(coef @ gram_coef-2*self.cross @ coef+self.target_square)
        gradient = 2*(gram_coef-self.cross)
        correction = 0.0
        for lo in range(0, len(possible), self.batch_size):
            rows = possible[lo:lo+self.batch_size]
            block = np.asarray(self.x[rows], dtype=float)
            error = self.anchor_residual[rows] if refreshed else block @ coef-self.y[rows]
            excess = np.maximum(np.abs(error)-self.delta, 0)
            correction += float(excess @ excess)
            gradient -= 2/n*(block.T @ (np.sign(error)*excess))
        if not refreshed:
            self.residual_rows += len(possible)
        return value-correction/n, gradient


def fit_huber_cached(moments, *, lam=0., rho=.5, groups=None, unpenalized=None,
                     initial=None, max_iter=3000, tolerance=1e-7, progress=lambda _: None):
    """Same proximal-gradient objective/grid/tolerance; certify with full rows."""
    if max_iter < 1 or tolerance <= 0:
        raise ValueError("max_iter and tolerance must be positive.")
    p = moments.x.shape[1]
    penalty, prox = penalty_and_prox(p, lam, rho, groups, unpenalized)
    coef = np.zeros(p) if initial is None else np.asarray(initial, dtype=float).copy()
    if coef.shape != (p,) or not np.isfinite(coef).all():
        raise ValueError("Invalid initial coefficient vector.")
    momentum, acceleration, lipschitz = coef.copy(), 1., 1.
    old_objective = moments.value_gradient(coef)[0]+penalty(coef)
    for iteration in range(1, max_iter+1):
        value, gradient = moments.value_gradient(momentum)
        for _ in range(60):
            candidate = prox(momentum-gradient/lipschitz, 1/lipschitz)
            candidate_value, candidate_gradient = moments.value_gradient(candidate)
            change = candidate-momentum
            bound = value+gradient @ change+.5*lipschitz*(change @ change)
            if candidate_value <= bound+1e-14*max(1., abs(value)):
                break
            lipschitz *= 2
        else:
            raise RuntimeError("Cached Huber line search failed.")
        objective = candidate_value+penalty(candidate)
        stationarity = lipschitz*np.linalg.norm(candidate-prox(candidate-candidate_gradient/lipschitz, 1/lipschitz), ord=np.inf)
        if iteration == 1 or iteration % 250 == 0:
            progress({"phase": "huber_iterations", "lambda": lam, "iterations": iteration,
                      "stationarity": float(stationarity), "full_residual_refreshes": moments.full_refreshes})
        if stationarity <= tolerance:
            direct_value, direct_gradient = huber_value_gradient(moments.x, moments.y, candidate, moments.delta, moments.batch_size)
            certificate = lipschitz*np.linalg.norm(candidate-prox(candidate-direct_gradient/lipschitz, 1/lipschitz), ord=np.inf)
            if abs(direct_value-candidate_value) > 1e-10*max(1., abs(direct_value)):
                raise RuntimeError("Cached and original full-row Huber objectives disagree.")
            if certificate <= tolerance:
                return LinearFit(candidate, iterations=iteration, objective=direct_value+penalty(candidate), stationarity=float(certificate))
        next_acceleration = (1+np.sqrt(1+4*acceleration**2))/2
        if objective > old_objective:
            momentum, next_acceleration = candidate.copy(), 1.
        else:
            momentum = candidate+(acceleration-1)/next_acceleration*(candidate-coef)
        coef, acceleration, old_objective = candidate, next_acceleration, objective
    raise RuntimeError(f"Cached Huber fit did not converge in {max_iter} iterations; stationarity={stationarity:.3g}.")
