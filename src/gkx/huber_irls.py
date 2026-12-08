"""Candidate unpenalized Huber solver; not connected to formal annual runs.

IRLS solves the same convex Huber objective using weights
min(1, delta/abs(residual)). No ridge penalty is introduced. Every accepted
solution satisfies the original full-row gradient tolerance. This alternative
must be explicitly versioned/reviewed before replacing the formal APG solver.
"""

from __future__ import annotations

import numpy as np

from .linear_models import LinearFit, huber_value_gradient


def fit_unpenalized_irls(moments, *, max_iter=10000, tolerance=1e-7, progress=lambda _: None):
    if max_iter < 1 or tolerance <= 0:
        raise ValueError("Positive iteration cap and stationarity tolerance required.")
    x, y, delta, batch = moments.x, moments.y, moments.delta, moments.batch_size
    n, p = x.shape
    coef = np.zeros(p)
    value, gradient = huber_value_gradient(x, y, coef, delta, batch)
    history = []
    for iteration in range(1, max_iter+1):
        score = float(np.linalg.norm(gradient, ord=np.inf))
        if score <= tolerance:
            return LinearFit(coef, iterations=iteration-1, objective=value, stationarity=score), history
        gram, cross = moments.gram.copy(), moments.cross.copy()
        tail_count = 0
        # The weight equals one outside the Huber tail; sufficient-statistic
        # corrections below still retain every training observation.
        for lo in range(0, n, batch):
            block = np.asarray(x[lo:lo+batch], dtype=float)
            target = y[lo:lo+len(block)]
            residual = block @ coef-target
            tail = np.abs(residual) > delta
            if tail.any():
                selected = block[tail]
                correction = 1-delta/np.abs(residual[tail])
                gram -= selected.T @ (correction[:, None]*selected)/n
                cross -= selected.T @ (correction*target[tail])/n
                tail_count += int(tail.sum())
        candidate, _, rank, _ = np.linalg.lstsq(gram, cross, rcond=None)
        direction = candidate-coef
        directional_derivative = float(gradient @ direction)
        if not np.isfinite(candidate).all() or directional_derivative >= 0:
            # Finite precision in an ill-conditioned normal system can spoil
            # its descent direction. A gradient step is a penalty-free fallback.
            direction = -gradient/max(1., 2*np.linalg.norm(moments.gram, ord=np.inf))
            directional_derivative = float(gradient @ direction)
        step = 1.
        for _ in range(60):
            candidate = coef+step*direction
            candidate_value, candidate_gradient = huber_value_gradient(x, y, candidate, delta, batch)
            if candidate_value <= value+1e-4*step*directional_derivative+1e-14*max(1., abs(value)):
                break
            step *= .5
        else:
            raise RuntimeError("Unpenalized Huber IRLS line search failed.")
        coef, value, gradient = candidate, candidate_value, candidate_gradient
        record = {"iteration": iteration, "stationarity": float(np.linalg.norm(gradient, ord=np.inf)),
                  "weighted_system_numerical_rank": int(rank), "columns": p,
                  "huber_tail_rows": tail_count, "step": step, "full_row_certificate": True}
        history.append(record)
        progress(record)
        if record["stationarity"] <= tolerance:
            return LinearFit(coef, iterations=iteration, objective=value, stationarity=record["stationarity"]), history
    raise RuntimeError(f"Unpenalized Huber IRLS did not converge in {max_iter} iterations; stationarity={record['stationarity']:.3g}.")
