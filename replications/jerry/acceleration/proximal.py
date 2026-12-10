"""Working-set solver for Jerry's Huber elastic net and grouped spline penalty."""

from __future__ import annotations

import math
import time

import numpy as np


class SplineDesign:
    """Represent the four-column GLM basis without allocating a full spline matrix."""

    def __init__(self, x, knots, basis):
        self.x, self.knots, self.basis = x, knots, basis
        self.shape = (len(x), 4 * x.shape[1])

    def __len__(self):
        return len(self.x)

    def block(self, lo, hi, columns):
        if columns is None:
            return self.basis(self.x[lo:hi], self.knots)
        # Each working-set group contains the complete, consecutive four-term basis.
        groups = columns[::4] // 4
        return self.basis(self.x[lo:hi, groups], self.knots[:, groups])


class Matrix:
    """Use double accumulation; cap the extra dense double cache per worker."""

    def __init__(self, x, columns, budget, gpu=None):
        self.x = x
        self.cols = columns
        width = x.shape[1] if columns is None else len(columns)
        self.step = max(1, min(len(x), (32 * 2**20) // max(8, 12 * width)))
        self.cache = None
        self.device = gpu.matrix(x, columns, self.step, self.block) if gpu else None
        if self.device is None and width and len(x) * width * 8 <= budget:
            self.cache = np.empty((len(x), width), dtype="f8")
            for lo in range(0, len(x), self.step):
                self.cache[lo : lo + self.step] = self.block(lo)

    def block(self, lo):
        if isinstance(self.x, SplineDesign):
            return np.asarray(
                self.x.block(lo, lo + self.step, self.cols), dtype="f8", order="C"
            )
        part = self.x[lo : lo + self.step]
        return np.asarray(
            part if self.cols is None else part[:, self.cols], dtype="f8", order="C"
        )

    def close(self):
        if self.device:
            self.device.close()
            self.device = None

    def __del__(self):
        if getattr(self, "device", None):
            self.close()

    def product(self, b):
        if self.device:
            return self.device.product(b)
        if self.cache is not None:
            return self.cache @ b
        out = np.empty(len(self.x))
        for lo in range(0, len(out), self.step):
            out[lo : lo + self.step] = self.block(lo) @ b
        return out

    def transpose(self, r):
        if self.device:
            return self.device.product(r, True)
        if self.cache is not None:
            return self.cache.T @ r
        width = self.x.shape[1] if self.cols is None else len(self.cols)
        out = np.zeros(width)
        for lo in range(0, len(r), self.step):
            out += self.block(lo).T @ r[lo : lo + self.step]
        return out


def stationarity(beta, gradient, l1):
    norms = np.linalg.norm(beta, axis=1)
    out = np.maximum(0.0, np.linalg.norm(gradient, axis=1) - l1)
    nonzero = norms > 0
    out[nonzero] = np.linalg.norm(
        gradient[nonzero] + l1 * beta[nonzero] / norms[nonzero, None], axis=1
    )
    return out


def solve(
    x,
    y,
    penalty,
    knots,
    max_iter,
    budget,
    log,
    *,
    tolerance=1e-7,
    resume=None,
    save=None,
    gpu=None,
):
    """Certify all groups and the intercept, including features outside the working set."""
    from gkx.models import LinearFit

    # Preserve the baseline training-only quantile calculation on its original float32 targets.
    delta = max(float(np.quantile(np.abs(y - np.median(y)), 0.999)), 1e-10)
    y = np.asarray(y, dtype="f8")
    n = len(y)
    width = 1 if knots is None else 1 + len(knots)
    groups = x.shape[1] // width
    l1 = penalty / 2 if knots is None else penalty
    l2 = penalty / 2 if knots is None else 0.0
    full = Matrix(x, None, 0, gpu)
    beta = np.zeros((groups, width))
    intercept = float(np.mean(y))
    active = np.empty(0, dtype=int)
    steps = 0
    started = time.monotonic()
    last = started
    rate = 1.0
    if resume is not None:
        beta, intercept, active, steps, rate = resume
    # Recompute the residual from the full persisted coefficients after a restart.
    residual = (
        full.product(beta.ravel()) + intercept - y if beta.any() else intercept - y
    )
    while True:
        clipped = np.clip(residual, -delta, delta)
        grad = full.transpose(clipped / n).reshape(groups, width) + l2 * beta
        violations = stationarity(beta, grad, l1)
        kkt = max(abs(float(clipped.mean())), float(violations.max(initial=0)))
        if kkt <= tolerance or steps >= max_iter:
            break
        candidates = np.setdiff1d(
            np.flatnonzero(violations > tolerance), active, assume_unique=True
        )
        if len(candidates):
            take = candidates[
                np.argsort(-violations[candidates], kind="stable")[
                    : max(8, len(active))
                ]
            ]
            active = np.union1d(active, take)
        columns = (active[:, None] * width + np.arange(width)).ravel()
        design = Matrix(x, columns, budget, gpu)
        p = np.r_[intercept, beta[active].ravel()]
        z = p.copy()
        momentum = 1.0

        def smooth(a):
            r = design.product(a[1:]) + a[0] - y
            c = np.clip(r, -delta, delta)
            value = (c @ (r - 0.5 * c)) / n + 0.5 * l2 * (a[1:] @ a[1:])
            return r, c, value

        for _ in range(min(200, max_iter - steps)):
            _, c, value = smooth(z)
            g = np.r_[c.mean(), design.transpose(c / n) + l2 * z[1:]]
            trial = min(rate * 1.05, 1e4)
            for _ls in range(80):
                updated = z - trial * g
                b = updated[1:].reshape(-1, width)
                b *= np.maximum(
                    0.0,
                    1.0
                    - trial
                    * l1
                    / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-300),
                )
                d = updated - z
                residual, _, new_value = smooth(updated)
                if new_value <= value + g @ d + (d @ d) / (2 * trial) + 1e-15:
                    break
                trial *= 0.5
            else:
                raise FloatingPointError("Huber line search failed")
            rate = trial
            steps += 1
            move = updated - p
            if (z - updated) @ move > 0:
                momentum = 1.0
                z = updated.copy()
            else:
                next_m = (1 + math.sqrt(1 + 4 * momentum**2)) / 2
                z = updated + (momentum - 1) / next_m * move
                momentum = next_m
            p = updated
            if np.max(np.abs(d)) / rate <= tolerance / (4 * math.sqrt(width)):
                break
        intercept = float(p[0])
        beta[active] = p[1:].reshape(-1, width)
        design.close()
        del design
        if time.monotonic() - last >= 45 or steps >= max_iter:
            log(
                f"penalty={penalty:.5g} steps={steps}/{max_iter} active={len(active)}/{groups} preceding_full_KKT={kkt:.3g} elapsed_s={time.monotonic() - started:.0f}"
            )
            if save:
                save((beta, intercept, active, steps, rate))
            last = time.monotonic()
    full.close()
    if gpu and gpu.used:
        cpu = Matrix(x, None, 0)
        residual = cpu.product(beta.ravel()) + intercept - y
        clipped = np.clip(residual, -delta, delta)
        gradient = cpu.transpose(clipped / n).reshape(groups, width) + l2 * beta
        kkt = max(
            abs(float(clipped.mean())),
            float(stationarity(beta, gradient, l1).max(initial=0)),
        )
        log(f"ENet independent CPU KKT={kkt:.3g} tolerance={tolerance:.3g}")
    clipped = np.clip(residual, -delta, delta)
    objective = float(
        clipped @ (residual - 0.5 * clipped) / n
        + 0.5 * l2 * np.sum(beta**2)
        + l1 * np.linalg.norm(beta, axis=1).sum()
    )
    if not np.isfinite(kkt + objective):
        raise FloatingPointError("Nonfinite recovery solution")
    return LinearFit(
        beta.ravel(),
        intercept,
        knots=knots,
        optimizer=dict(
            iterations=steps,
            converged=bool(kkt <= tolerance),
            kkt_residual=kkt,
            kkt_tolerance=tolerance,
            huber_delta=delta,
            objective=objective,
            active_groups=int(np.count_nonzero(np.linalg.norm(beta, axis=1))),
            solver="fp64-working-set",
        ),
    )
