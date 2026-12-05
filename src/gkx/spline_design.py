"""Training-fitted quadratic spline groups, expanded only when a batch is read.

Basis structure follows the authors' cut_knots_degree2 simulation routine:
x, (x-c0)^2, (x-c1)_+^2, ... . Empirical Table A.5 specifies three knots;
we use training quantiles 0, 1/3, 2/3 and freeze training means/scales. The
quantile positions/centering convention are explicit implementation choices,
not an assertion that all unpublished empirical-code details are known.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def expand(x, knots):
    block = np.asarray(x, dtype=float)
    if block.ndim != 2 or block.shape[1] != knots.shape[1] or not np.isfinite(block).all():
        raise ValueError("Spline input must be a finite matrix with the fitted number of columns.")
    terms = [block, (block - knots[0])**2]
    terms += [np.maximum(block - knot, 0)**2 for knot in knots[1:]]
    return np.stack(terms, axis=2).reshape(len(block), -1)


@dataclass(frozen=True)
class SplineState:
    knots: np.ndarray
    means: np.ndarray
    scales: np.ndarray

    @classmethod
    def fit(cls, training, knot_count=3, batch_size=8192):
        if len(training.shape) != 2 or training.shape[0] < 2 or training.shape[1] < 1:
            raise ValueError("At least two training observations and one column are required.")
        if not isinstance(knot_count, (int, np.integer)) or knot_count < 1 or batch_size < 1:
            raise ValueError("Positive integer knot_count/batch_size required.")
        knots = np.empty((knot_count, training.shape[1]))
        quantiles = np.arange(knot_count) / knot_count
        # One raw column at a time avoids a full dense training-data copy.
        for j in range(training.shape[1]):
            values = np.asarray(training[:, j], dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite training values before spline fitting.")
            knots[:, j] = np.quantile(values, quantiles)
        p = training.shape[1] * (knot_count + 1)
        count, means, m2 = 0, np.zeros(p), np.zeros(p)
        for start in range(0, training.shape[0], batch_size):
            block = expand(training[start:start + batch_size], knots)
            size, block_mean = len(block), block.mean(axis=0)
            difference = block_mean - means
            m2 += ((block - block_mean)**2).sum(axis=0) + difference**2 * count * size / (count + size)
            means += difference * size / (count + size)
            count += size
        scales = np.sqrt(np.maximum(m2 / (count - 1), 0))
        scales[scales == 0] = 1
        return cls(knots, means, scales)

    def transform(self, values):
        return SplineMatrix(values, self)

    @property
    def groups(self):
        return np.repeat(np.arange(self.knots.shape[1]), self.knots.shape[0] + 1)


class SplineMatrix:
    """Small matrix protocol used by B solvers; no dense full expanded matrix."""
    def __init__(self, values, state):
        if len(values.shape) != 2 or values.shape[1] != state.knots.shape[1]:
            raise ValueError("Spline transform input dimension differs from training.")
        self.values, self.state = values, state
        self.shape = (values.shape[0], len(state.means))
        self.ndim = 2

    def __getitem__(self, rows):
        if isinstance(rows, tuple):
            raise TypeError("Spline matrices support row batches, not column slicing.")
        block = self.values[rows]
        single = np.ndim(block) == 1
        if single:
            block = np.asarray(block)[None, :]
        result = (expand(block, self.state.knots) - self.state.means) / self.state.scales
        return result[0] if single else result


class WithIntercept:
    """Add an explicit constant; callers mark coefficient zero as unpenalized."""
    def __init__(self, values):
        self.values = values
        self.shape, self.ndim = (values.shape[0], values.shape[1] + 1), 2

    def __getitem__(self, rows):
        block = np.asarray(self.values[rows])
        if block.ndim == 1:
            return np.r_[1., block]
        return np.column_stack([np.ones(len(block)), block])
