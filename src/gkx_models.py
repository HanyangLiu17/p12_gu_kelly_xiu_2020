"""Fit the 13 GKX return models with annual, chronological forecast origins.

Method references are GKX (2020), sections 1 and 2, and Internet Appendix B, D
and E. All inputs and predictions are decimal returns. Fits use training
observations and use the following validation window to select complexity.
"""

import os
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np
import pandas as pd
from scipy.linalg import eigh, lstsq
from scipy.sparse.linalg import LinearOperator
from sklearn._loss.loss import HalfSquaredError
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from threadpoolctl import threadpool_limits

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
PROFILES = ("smoke", "diagnostic", "course", "appendix")
BASELINE_FEATURES = ("mvel1", "bm", "mom12m")
KEYS = ["permno", "date", "target_date"]
PREDICTION_COLUMNS = [
    "market_cap",
    "exchcd",
    "sp500",
    "sort_bm",
    "sort_op",
    "sort_inv",
    "sort_mom",
    "ret",
    "rf",
]
IMPORTANCE_COLUMNS = ["year", "model", "kind", "variable", "importance"]
HUBER_MODELS = {"OLS", "OLS-3", "ENet", "GLM", "GBRT"}
MACRO_SCALED_MODELS = frozenset(("OLS", "PLS", "PCR", "ENet", "GLM"))
NN_WIDTHS = (32, 16, 8, 4, 2)
CHUNK_ROWS = 16_384
MAX_DENSE_SPLINE_BYTES = 512 * 1024**2
DIAGNOSTIC_FIT_ROWS = 12_000
NEURAL_CUDA_WORKSPACE = 1024**3


@dataclass(frozen=True)
class ModelResults:
    """Individual forecasts, selected annual parameters and optional importance."""

    predictions: pd.DataFrame
    selection: pd.DataFrame
    importance: pd.DataFrame


@dataclass(frozen=True)
class _Linear:
    beta: np.ndarray
    intercept: float

    def predict(self, x):
        """Apply the fitted coefficients to a design matrix."""
        if len(x) <= CHUNK_ROWS:
            return x @ self.beta + self.intercept
        return np.concatenate(
            [
                x[start : start + CHUNK_ROWS] @ self.beta + self.intercept
                for start in range(0, len(x), CHUNK_ROWS)
            ]
        )


@dataclass(frozen=True)
class _Spline:
    knots: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    fit: _Linear

    def predict(self, x):
        """Evaluate the basis at new inputs using training parameters."""
        estimates = []
        for start in range(0, len(x), CHUNK_ROWS):
            basis = _splines(x[start : start + CHUNK_ROWS], self.knots)
            estimates.append(self.fit.predict((basis - self.mean) / self.scale))
        return np.concatenate(estimates)


class _HuberTreeGradient(HalfSquaredError):
    """Use the clipped Huber gradient and fit its mean in each terminal node."""

    def __init__(self, delta):
        super().__init__()
        self.delta = delta

    def fit_intercept_only(self, y_true, sample_weight=None):
        return np.float64(0)

    def gradient(
        self, y_true, raw_prediction, sample_weight=None, gradient_out=None, n_threads=1
    ):
        result = super().gradient(
            y_true, raw_prediction, sample_weight, gradient_out, n_threads
        )
        np.multiply(result, 2, out=result)
        np.clip(result, -2 * self.delta, 2 * self.delta, out=result)
        return result


@dataclass(frozen=True)
class _Neural:
    members: tuple
    device: str

    def predict(self, x):
        """Average the best checkpoint of each ensemble member."""
        return np.mean(
            [_torch_predict(net, x, self.device) for net in self.members], axis=0
        )


def _month_end(values):
    return pd.to_datetime(values).dt.to_period("M").dt.to_timestamp("M")


def _macro_standardization(frame, macros):
    """Compute training-month maximum absolute values to map macros onto [-1, 1]."""
    if not macros:
        return np.zeros(0, dtype=np.float64), np.ones(0, dtype=np.float64)
    monthly = frame.drop_duplicates("date")[list(macros)].to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    mean = np.zeros(len(macros), dtype=np.float64)
    scale = np.max(np.abs(monthly), axis=0)
    scale[scale < 1e-12] = 1.0
    return mean, scale


def _design(frame, characteristics, macros, industry_codes, macro_stats=None):
    """Apply equation (21) using the ordered SIC levels of this forecast origin."""
    n = len(frame)
    width = len(characteristics)
    base = frame[list(characteristics)].to_numpy(dtype=np.float32, na_value=np.nan)
    macro = frame[list(macros)].to_numpy(dtype=np.float64, na_value=np.nan)
    if macro_stats is not None and len(macros):
        macro_mean, macro_scale = macro_stats
        macro = (macro - macro_mean) / macro_scale
    macro = macro.astype(np.float32)
    x = np.empty((n, width * (1 + len(macros)) + len(industry_codes)), dtype=np.float32)
    x[:, :width] = base
    for index in range(len(macros)):
        start = width * (1 + index)
        np.multiply(base, macro[:, index, None], out=x[:, start : start + width])
    if industry_codes:
        sic = frame["sic2"].to_numpy(dtype=np.float64, na_value=np.nan)
        for index, code in enumerate(industry_codes, width * (1 + len(macros))):
            x[:, index] = sic == code
    for start in range(0, n, CHUNK_ROWS):
        if not np.isfinite(x[start : start + CHUNK_ROWS]).all():
            raise ValueError("Model predictors must be finite after panel construction")
    return x


def _disk_design(frame, characteristics, macros, levels, scratch, macro_stats=None):
    """Write contiguous predictor chunks to a temporary file-backed array."""
    shape = len(frame), len(characteristics) * (1 + len(macros)) + len(levels)
    with TemporaryFile(dir=scratch) as backing:
        for start in range(0, len(frame), CHUNK_ROWS):
            rows = frame.iloc[start : start + CHUNK_ROWS]
            block = _design(rows, characteristics, macros, levels, macro_stats)
            backing.write(memoryview(block).cast("B"))
        backing.flush()
        return np.memmap(backing, mode="c", dtype=np.float32, shape=shape)


def _compact_predictor_parts(
    frame, characteristics, macros, levels, macro_stats=None
):
    """Store the inputs to the interaction groups and the SIC column indices."""
    macro_values = np.ones((len(frame), 1 + len(macros)), dtype=np.float32)
    if macros:
        raw_macro = frame[list(macros)].to_numpy(dtype=np.float64, na_value=np.nan)
        if macro_stats is not None:
            macro_mean, macro_scale = macro_stats
            raw_macro = (raw_macro - macro_mean) / macro_scale
        macro_values[:, 1:] = raw_macro.astype(np.float32)
    industry_index = pd.Index(levels).get_indexer(frame.sic2).astype(np.int32)
    return len(characteristics), macro_values, industry_index


def _glm_knots(x, parts):
    """Compute the same training quantiles without strided disk scans."""
    quantiles = (0.25, 0.5, 0.75)
    if not isinstance(x, np.memmap) or parts is None:
        return np.column_stack([np.quantile(col, quantiles) for col in x.T]).astype(
            np.float32
        )
    width, macros, industries = parts
    raw = np.empty((len(x), width), dtype=np.float32, order="F")
    for start in range(0, len(x), CHUNK_ROWS):
        rows = slice(start, start + CHUNK_ROWS)
        raw[rows] = x[rows, :width]
    knots = np.empty((3, x.shape[1]), dtype=np.float32)
    for group, macro in enumerate(macros.T):
        for index, characteristic in enumerate(raw.T):
            column = characteristic if group == 0 else characteristic * macro
            knots[:, group * width + index] = np.quantile(column, quantiles)
    for index in range(width * macros.shape[1], x.shape[1]):
        column = (industries == index - width * macros.shape[1]).astype(np.float32)
        knots[:, index] = np.quantile(column, quantiles)
    return knots


def _crossproducts(x, y, weights=None):
    """Accumulate centered sufficient statistics in float64 with bounded workspace."""
    n, p = x.shape
    sum_x = np.zeros(p)
    sum_y = 0.0
    cross_x = np.zeros((p, p))
    cross_y = np.zeros(p)
    total = float(n if weights is None else weights.sum())
    for start in range(0, n, CHUNK_ROWS):
        index = slice(start, start + CHUNK_ROWS)
        block = x[index].astype(np.float64)
        target = y[index]
        if weights is None:
            weighted = block
        else:
            weight = weights[index]
            weighted = weight[:, None] * block
            target = weight * target
        sum_x += weighted.sum(axis=0)
        sum_y += target.sum()
        cross_x += block.T @ weighted
        cross_y += block.T @ target
    mean_x = sum_x / total
    mean_y = sum_y / total
    return (
        cross_x / total - np.outer(mean_x, mean_x),
        cross_y / total - mean_x * mean_y,
        mean_x,
        mean_y,
    )


def _weighted_means(x, y, weights=None):
    """Compute weighted training means in float64 using bounded chunk memory."""
    n, p = x.shape
    sum_x = np.zeros(p, dtype=np.float64)
    sum_y = 0.0
    total = float(n if weights is None else np.sum(weights, dtype=np.float64))
    for start in range(0, n, CHUNK_ROWS):
        index = slice(start, start + CHUNK_ROWS)
        block = x[index].astype(np.float64)
        target = y[index].astype(np.float64)
        if weights is None:
            sum_x += block.sum(axis=0)
            sum_y += target.sum()
        else:
            weight = weights[index].astype(np.float64)
            sum_x += (weight[:, None] * block).sum(axis=0)
            sum_y += float(weight @ target)
    return sum_x / total, sum_y / total


def _blocked_wls(x, y, weights=None, cond=1e-10, device="cpu"):
    """Solve centered weighted least squares via streaming QR without squaring cond(X)."""
    n, p = x.shape
    mean_x, mean_y = _weighted_means(x, y, weights)
    use_cuda = device == "cuda" and p > 16
    if use_cuda:
        import torch

        r_cuda = None
        for start in range(0, n, CHUNK_ROWS):
            index = slice(start, start + CHUNK_ROWS)
            block = x[index].astype(np.float64) - mean_x
            target = y[index].astype(np.float64) - mean_y
            if weights is not None:
                root_w = np.sqrt(weights[index].astype(np.float64))
                block *= root_w[:, None]
                target *= root_w
            augmented = torch.from_numpy(np.column_stack((block, target))).to("cuda")
            stacked = augmented if r_cuda is None else torch.vstack((r_cuda, augmented))
            r_cuda = torch.linalg.qr(stacked, mode="r").R
        r_factor = None if r_cuda is None else r_cuda.cpu().numpy()
    else:
        r_factor = None
        for start in range(0, n, CHUNK_ROWS):
            index = slice(start, start + CHUNK_ROWS)
            block = x[index].astype(np.float64) - mean_x
            target = y[index].astype(np.float64) - mean_y
            if weights is not None:
                root_w = np.sqrt(weights[index].astype(np.float64))
                block *= root_w[:, None]
                target *= root_w
            augmented = np.column_stack((block, target))
            stacked = augmented if r_factor is None else np.vstack((r_factor, augmented))
            r_factor = np.linalg.qr(stacked, mode="r")
    if r_factor is None:
        raise ValueError("Weighted least squares requires at least one row")
    k = min(r_factor.shape[0], p)
    lhs = r_factor[:k, :p]
    rhs = r_factor[:k, p]
    beta, _, rank, singular = lstsq(lhs, rhs, cond=cond, lapack_driver="gelsd")
    condition = (
        float(singular[0] / singular[rank - 1])
        if rank > 0 and singular[rank - 1] > 0
        else float("inf")
    )
    return _Linear(beta, float(mean_y - mean_x @ beta)), int(rank), condition


def _gram_wls_from_cov(covariance, rhs, mean_x, mean_y, cond=1e-10):
    """Solve centered WLS from covariance only when strictly full-rank and well-conditioned."""
    covariance = 0.5 * (covariance + covariance.T)
    values, vectors = eigh(covariance)
    largest = max(float(values[-1]), 0.0)
    if largest <= 0.0:
        return None
    # Gram squaring squares cond(X); accept only strictly full-rank systems with
    # cond(X) <= 1e5 and strictly above any caller cutoff, otherwise fall back to QR.
    effective_cond = max(float(cond), 1e-5)
    if float(values[0]) <= largest * (effective_cond**2):
        return None
    beta = vectors @ ((vectors.T @ rhs) / values)
    condition = float(np.sqrt(largest / float(values[0])))
    return _Linear(beta, float(mean_y - mean_x @ beta)), int(len(values)), condition


def _gram_wls_from_sums(total, sum_x, sum_y, cross_x, cross_y, cond=1e-10):
    """Form centered covariance from Gram sums and solve if strictly well-conditioned."""
    if total <= 0.0:
        return None
    mean_x = sum_x / total
    mean_y = sum_y / total
    covariance = cross_x / total - np.outer(mean_x, mean_x)
    rhs = cross_y / total - mean_x * mean_y
    return _gram_wls_from_cov(covariance, rhs, mean_x, mean_y, cond=cond)


def _linear_fit(x, y, delta, steps, device="cpu", cond=1e-10):
    """Fit Huber regression by IRLS using fast Gram updates with streaming QR fallback."""
    n, p = x.shape
    use_gram = p > 16 and float(cond) <= 1e-5
    base_sum_x = base_sum_y = base_cross_x = base_cross_y = base_diag = None
    if use_gram:
        base_sum_x = np.zeros(p, dtype=np.float64)
        base_sum_y = 0.0
        base_cross_x = np.zeros((p, p), dtype=np.float64)
        base_cross_y = np.zeros(p, dtype=np.float64)
        for start in range(0, n, CHUNK_ROWS):
            index = slice(start, start + CHUNK_ROWS)
            block = x[index].astype(np.float64)
            target = y[index].astype(np.float64)
            base_sum_x += block.sum(axis=0)
            base_sum_y += float(target.sum())
            base_cross_x += block.T @ block
            base_cross_y += block.T @ target
        base_diag = np.diag(base_cross_x).copy()
    weights = None
    fitted = np.full(n, float(np.mean(y, dtype=np.float64)), dtype=np.float64)
    converged = False
    iterations = 0
    rank = 0
    condition = float("nan")
    solver = "qr"
    for step in range(1, steps + 1):
        iterations = step
        solved = None
        if use_gram:
            if weights is None:
                solved = _gram_wls_from_sums(
                    float(n),
                    base_sum_x,
                    base_sum_y,
                    base_cross_x,
                    base_cross_y,
                    cond=cond,
                )
            else:
                down = np.flatnonzero(weights < 1.0)
                if len(down) <= n // 4:
                    delta_w = 1.0 - weights[down].astype(np.float64)
                    w_tot = float(n) - float(delta_w.sum())
                    w_sx = base_sum_x.copy()
                    w_sy = base_sum_y
                    w_xx = base_cross_x.copy()
                    w_xy = base_cross_y.copy()
                    for start in range(0, len(down), CHUNK_ROWS):
                        sel = down[start : start + CHUNK_ROWS]
                        dw = delta_w[start : start + CHUNK_ROWS]
                        block = x[sel].astype(np.float64)
                        target = y[sel].astype(np.float64)
                        weighted = dw[:, None] * block
                        w_sx -= weighted.sum(axis=0)
                        w_sy -= float(dw @ target)
                        w_xx -= block.T @ weighted
                        w_xy -= block.T @ (dw * target)
                    # Reject subtraction if any active column lost >99% of its unweighted
                    # energy, avoiding catastrophic cancellation on tiny weights.
                    sub_diag = np.diag(w_xx)
                    if w_tot > 0.0 and not np.any(
                        (base_diag > 0.0) & (sub_diag <= 1e-2 * base_diag)
                    ):
                        solved = _gram_wls_from_sums(
                            w_tot, w_sx, w_sy, w_xx, w_xy, cond=cond
                        )
                else:
                    cov, rhs, mean_x, mean_y = _crossproducts(x, y, weights)
                    solved = _gram_wls_from_cov(cov, rhs, mean_x, mean_y, cond=cond)
            if solved is None:
                use_gram = False
        if solved is not None:
            fit, rank, condition = solved
            solver = "gram"
        else:
            fit, rank, condition = _blocked_wls(
                x, y, weights, cond=cond, device=device
            )
            solver = "qr"
        previous = fitted
        fitted = fit.predict(x).astype(np.float64)
        rms_change = float(np.sqrt(np.mean(np.square(previous - fitted))))
        if rms_change <= 1e-7:
            converged = True
            break
        residual = np.maximum(np.abs(y.astype(np.float64) - fitted), np.finfo(float).tiny)
        weights = np.minimum(1.0, delta / residual)
    return fit, {
        "iterations": iterations,
        "converged": converged,
        "effective_rank": rank,
        "condition_number": condition if np.isfinite(condition) else None,
        "solver": solver,
    }


def _component_fits(x, y, model, counts):
    """Yield nested PCR or SIMPLS regressions fitted from one training covariance."""
    covariance, correlation, mean_x, mean_y = _crossproducts(x, y)
    count_set = set(counts)
    max_count = max(counts)
    beta = np.zeros_like(correlation)
    if 0 in count_set:
        yield 0, _Linear(beta.copy(), float(mean_y))
    if max_count == 0:
        return
    if model == "PCR":
        values, vectors = eigh(covariance)
        threshold = max(values[-1], 0) * 1e-11
        for components, (value, vector) in enumerate(
            zip(values[::-1], vectors.T[::-1]), 1
        ):
            if value > threshold:
                beta += (vector @ correlation) / value * vector
            if components in count_set:
                yield components, _Linear(beta.copy(), mean_y - mean_x @ beta)
            if components == max_count:
                break
        return

    direction = correlation.copy()
    orthogonal = []
    epsilon = np.finfo(float).eps
    for components in range(1, max_count + 1):
        weight = direction.copy()
        norm = float(weight @ covariance @ weight)
        if norm > epsilon * float(correlation @ correlation):
            weight /= np.sqrt(norm)
            loading = covariance @ weight
            beta += float(correlation @ weight) * weight
            for vector in orthogonal:
                loading -= float(vector @ loading) * vector
            length = np.linalg.norm(loading)
            if length > epsilon:
                loading /= length
                orthogonal.append(loading)
                direction -= float(direction @ loading) * loading
        if components in count_set:
            yield components, _Linear(beta.copy(), mean_y - mean_x @ beta)


def _splines(x, knots):
    """Expand each predictor into a linear term, square and three quadratic hinges."""
    basis = np.empty((len(x), x.shape[1], len(knots) + 2), dtype=np.float32)
    basis[:, :, 0] = x
    basis[:, :, 1] = x * x
    for term, knot in enumerate(knots, 2):
        np.square(np.maximum(x - knot, 0), out=basis[:, :, term])
    return basis.reshape(len(x), -1)


def _standardization(n, p, blocks):
    """Compute training means and scales without keeping a second feature matrix."""
    sums = np.zeros(p)
    squares = np.zeros(p)
    for _, block in blocks():
        block = block.astype(np.float64)
        sums += block.sum(axis=0)
        squares += np.einsum("ij,ij->j", block, block)
    mean = sums / n
    variance = np.maximum(0, squares / n - mean**2)
    scale = np.sqrt(variance)
    scale[scale < 1e-12] = 1
    return mean.astype(np.float32), scale.astype(np.float32)


def _gpu_products(x, knots, mean, scale):
    """Reuse the design on CUDA and expand large spline matrices in blocks."""
    import torch

    capacity, _ = torch.cuda.mem_get_info()
    workspace = 1024**3
    if x.nbytes + workspace > capacity:
        return None
    try:
        resident = torch.as_tensor(x, device="cuda")
        location = torch.as_tensor(mean, device="cuda")
        spread = torch.as_tensor(scale, device="cuda")
        cutoffs = None if knots is None else torch.as_tensor(knots, device="cuda")
    except torch.OutOfMemoryError:
        return None

    def basis(rows):
        return torch.stack(
            (
                rows,
                rows.square(),
                *((rows - cutoff).clamp_min(0).square() for cutoff in cutoffs),
            ),
            dim=2,
        ).flatten(1)

    if (
        cutoffs is not None
        and 2 * len(x) * len(mean) * x.itemsize + workspace <= capacity - x.nbytes
    ):
        resident = basis(resident)
        cutoffs = None

    def forward(weights):
        weights = torch.as_tensor(weights, device="cuda", dtype=resident.dtype) / spread
        shift = location @ weights
        if cutoffs is None:
            return (resident @ weights - shift).cpu().numpy()
        return (
            torch.cat(
                [basis(block) @ weights - shift for block in resident.split(CHUNK_ROWS)]
            )
            .cpu()
            .numpy()
        )

    def transpose(values):
        values = torch.as_tensor(values, device="cuda", dtype=resident.dtype)
        if cutoffs is None:
            product = resident.T @ values
        else:
            product = torch.zeros_like(location)
            for start in range(0, len(values), CHUNK_ROWS):
                index = slice(start, start + CHUNK_ROWS)
                product += basis(resident[index]).T @ values[index]
        return ((product - location * values.sum()) / spread).cpu().numpy()

    return forward, transpose


def _compact_gpu_linear_products(x, mean, scale, parts):
    """Evaluate the CUDA ENet operator from compact resident predictors."""
    import torch

    width, macros, industries = parts
    rows_per_block = 2 * CHUNK_ROWS
    resident_bytes = len(x) * width * x.itemsize + macros.nbytes + industries.nbytes
    scratch = min(rows_per_block, len(x)) * x.shape[1] * x.itemsize
    required = resident_bytes + scratch * 2 + NEURAL_CUDA_WORKSPACE
    if required > torch.cuda.mem_get_info()[0]:
        return None
    try:
        resident = _CompactCudaNeuralInput(x, parts)
        location = torch.as_tensor(mean, device="cuda")
        spread = torch.as_tensor(scale, device="cuda")
    except torch.OutOfMemoryError:
        return None

    def row_blocks():
        for start in range(0, len(x), rows_per_block):
            yield slice(start, start + rows_per_block)

    def matvec(weights):
        weights = torch.as_tensor(weights, device="cuda", dtype=torch.float32) / spread
        shift = location @ weights
        product = torch.empty(len(x), device="cuda", dtype=weights.dtype)
        for rows in row_blocks():
            product[rows] = resident[rows] @ weights - shift
        return product.cpu().numpy()

    def rmatvec(values):
        values = torch.as_tensor(values, device="cuda", dtype=torch.float32)
        product = torch.zeros_like(location)
        for rows in row_blocks():
            product += resident[rows].T @ values[rows]
        return ((product - location * values.sum()) / spread).cpu().numpy()

    return matvec, rmatvec


def _standardized_design(
    x, knots, *, scale_columns=True, device="cpu", spline_parts=None, linear_parts=None
):
    """Build a fixed standardized design and bound the RAM cost of splines."""
    n, p = x.shape
    if knots is not None:
        p *= len(knots) + 2
        if n * p * x.dtype.itemsize <= MAX_DENSE_SPLINE_BYTES:
            x = _splines(x, knots)
            knots = None

    def blocks():
        for start in range(0, n, CHUNK_ROWS):
            index = slice(start, start + CHUNK_ROWS)
            block = x[index]
            yield index, _splines(block, knots) if knots is not None else block

    if scale_columns:
        mean, scale = _standardization(n, p, blocks)
    else:
        mean, scale = np.zeros(p, dtype=np.float32), np.ones(p, dtype=np.float32)
    if x.shape[1] == p:
        # Standardization can be applied algebraically to each matrix product.
        disk_backed = isinstance(x, np.memmap)

        def matvec(weights):
            weights = weights / scale
            shift = mean @ weights
            if not disk_backed or weights.dtype == x.dtype:
                return x @ weights - shift
            # NumPy upcasts large-window solver coefficients to float64. Cast
            # only the active rows of a memory-mapped float32 design.
            product = np.empty(n, dtype=np.result_type(x.dtype, weights.dtype))
            for rows, block in blocks():
                product[rows] = block @ weights
            return product - shift

        def rmatvec(values):
            if not disk_backed or values.dtype == x.dtype:
                product = x.T @ values
            else:
                product = np.zeros(p, dtype=np.result_type(x.dtype, values.dtype))
                for rows, block in blocks():
                    product += block.T @ values[rows]
            return (product - mean * values.sum()) / scale

    else:
        # The full spline matrix may exceed the memory of a compute node.
        def matvec(weights):
            output = np.empty(n, dtype=np.float32)
            weights = weights / scale
            shift = mean @ weights
            for index, block in blocks():
                output[index] = block @ weights - shift
            return output

        def rmatvec(values):
            result = np.zeros(p, dtype=np.float64)
            for index, block in blocks():
                result += block.T @ values[index]
            return ((result - mean * values.sum()) / scale).astype(np.float32)

    fused = None
    if (
        device == "cuda"
        and knots is not None
        and len(knots) == 3
        and spline_parts is not None
    ):
        try:
            from gkx_cuda_splines import spline_products
        except ImportError:
            pass
        else:
            fused = spline_products(x, knots, mean, scale, spline_parts, CHUNK_ROWS)
    gpu = fused
    if gpu is None and device == "cuda":
        gpu = _gpu_products(x, knots, mean, scale)
    compact = None
    if gpu is None and device == "cuda" and linear_parts is not None:
        compact = _compact_gpu_linear_products(x, mean, scale, linear_parts)
        gpu = compact
    if gpu is not None:
        matvec, rmatvec = gpu
    design = LinearOperator(
        (n, p),
        matvec=lambda vector: matvec(vector.ravel()),
        rmatvec=lambda vector: rmatvec(vector.ravel()),
        dtype=np.float32,
    )
    design.computation_device = "cuda" if gpu is not None else "cpu"
    design.computation_backend = "reference"
    if fused is not None:
        design.computation_backend = "triton_fused"
    elif compact is not None:
        design.computation_backend = "compact_cuda"
    return design, mean, scale


def _kkt_residual(beta, grad, intercept_grad, penalty, group_width):
    """Compute the maximum KKT stationarity violation for intercept and slopes."""
    intercept_err = abs(float(intercept_grad))
    if group_width:
        g_beta = beta.reshape(-1, group_width).astype(np.float64)
        g_grad = grad.reshape(-1, group_width).astype(np.float64)
        norms = np.linalg.norm(g_beta, axis=1)
        active = norms > 1e-12
        err = np.zeros(len(norms), dtype=np.float64)
        if active.any():
            err[active] = np.linalg.norm(
                g_grad[active] + penalty * g_beta[active] / norms[active, None], axis=1
            )
        if (~active).any():
            err[~active] = np.maximum(
                0.0, np.linalg.norm(g_grad[~active], axis=1) - penalty
            )
        slope_err = float(err.max()) if len(err) else 0.0
    else:
        b = beta.astype(np.float64)
        g = grad.astype(np.float64)
        l1 = 0.5 * penalty
        l2 = 0.5 * penalty
        active = np.abs(b) > 1e-12
        err = np.zeros_like(b)
        if active.any():
            err[active] = np.abs(g[active] + l2 * b[active] + l1 * np.sign(b[active]))
        if (~active).any():
            err[~active] = np.maximum(0.0, np.abs(g[~active]) - l1)
        slope_err = float(err.max()) if len(err) else 0.0
    return max(intercept_err, slope_err)


def _estimate_lipschitz(x, n):
    """Estimate leading curvature of (1/n) X^T X via power iteration."""
    p = x.shape[1]
    rng = np.random.default_rng(174)
    vector = rng.normal(size=p).astype(np.float32)
    norm = 1.0
    for _ in range(20):
        vector = x.T @ (x @ vector) / n
        norm = float(np.linalg.norm(vector))
        if norm <= np.finfo(np.float32).tiny:
            break
        vector /= norm
    return max(norm, 1.0)


def _proximal_fit(
    x,
    y,
    delta,
    penalty,
    steps,
    *,
    group_width,
    lipschitz=None,
    init_beta=None,
    init_intercept=None,
    kkt_tol=1e-5,
):
    """Minimize the Huber objective with elastic-net or group shrinkage and KKT check."""
    p = x.shape[1]
    n = len(y)
    if lipschitz is None:
        lipschitz = _estimate_lipschitz(x, n)
    # Huber gradient has curvature <= 2 * lambda_max((1/n) X^T X) on centered X.
    step = 1.0 / (2.05 * lipschitz)
    solution = (
        np.zeros(p, dtype=np.float32)
        if init_beta is None
        else np.array(init_beta, dtype=np.float32, copy=True)
    )
    extrapolated = solution.copy()
    intercept = intercept_extrapolated = (
        float(np.mean(y, dtype=np.float64))
        if init_intercept is None
        else float(init_intercept)
    )

    def loss(resid):
        absolute = np.abs(resid)
        return float(
            np.mean(
                np.where(
                    absolute <= delta, absolute**2, delta * (2 * absolute - delta)
                ),
                dtype=np.float64,
            )
        )

    x_sol = x @ solution if np.any(solution) else np.zeros(n, dtype=np.float32)
    x_ext = x_sol.copy()
    converged = False
    iterations = 0
    kkt = float("inf")
    restart_k = 0
    for iteration in range(steps):
        iterations = iteration + 1
        if iteration > 0 and iteration % 50 == 0:
            x_ext = x @ extrapolated
        residual = x_ext + intercept_extrapolated - y
        grad_residual = 2 * np.clip(residual, -delta, delta)
        grad = x.T @ grad_residual / n
        intercept_grad = float(np.mean(grad_residual, dtype=np.float64))
        value = loss(residual)
        x_new = None
        for _ in range(25):
            update = extrapolated - step * grad
            new_intercept = intercept_extrapolated - step * intercept_grad
            if group_width:
                groups = update.reshape(-1, group_width)
                lengths = np.linalg.norm(groups, axis=1, keepdims=True)
                groups *= np.maximum(0, 1 - step * penalty / np.maximum(lengths, 1e-20))
            else:
                update = np.sign(update) * np.maximum(
                    np.abs(update) - step * 0.5 * penalty, 0
                )
                update /= 1 + step * 0.5 * penalty
            movement = update - extrapolated
            intercept_movement = new_intercept - intercept_extrapolated
            bound = value + float(grad @ movement) + intercept_grad * intercept_movement
            bound += (float(movement @ movement) + intercept_movement**2) / (2 * step)
            x_new = x @ update
            if loss(x_new + new_intercept - y) <= bound + 1e-7 * (1.0 + value):
                break
            step *= 0.5
        else:
            raise RuntimeError("Huber optimization failed to find a valid step")
        change = float(np.linalg.norm(update - solution) + abs(new_intercept - intercept))
        if change <= 1e-6 or iterations % 25 == 0 or iterations == steps:
            sol_resid = x_new + new_intercept - y
            sol_grad_r = 2 * np.clip(sol_resid, -delta, delta)
            sol_grad = x.T @ sol_grad_r / n
            sol_igrad = float(np.mean(sol_grad_r, dtype=np.float64))
            kkt = _kkt_residual(update, sol_grad, sol_igrad, penalty, group_width)
            if kkt <= kkt_tol or change == 0.0:
                converged = kkt <= kkt_tol
                return _Linear(update, new_intercept), {
                    "iterations": iterations,
                    "kkt_residual": kkt,
                    "converged": converged,
                }
        # Adaptive FISTA restart when momentum opposes descent.
        if (
            float((extrapolated - update) @ (update - solution))
            + (intercept_extrapolated - new_intercept) * (new_intercept - intercept)
            > 0
        ):
            restart_k = 0
        else:
            restart_k += 1
        momentum = restart_k / (restart_k + 3)
        extrapolated = update + momentum * (update - solution)
        intercept_extrapolated = new_intercept + momentum * (new_intercept - intercept)
        x_ext = x_new + momentum * (x_new - x_sol)
        solution, intercept, x_sol = update, new_intercept, x_new
    return _Linear(solution, intercept), {
        "iterations": iterations,
        "kkt_residual": kkt,
        "converged": converged,
    }


def _validation_loss(y, prediction):
    return float(np.mean(np.square(y - prediction), dtype=np.float64))


def _batch_linear_validation_losses(fits, x, y):
    """Score multiple linear candidates in one chunked BLAS-3 pass over x."""
    betas = np.column_stack([fit.beta for fit in fits]).astype(np.float64)
    intercepts = np.array([fit.intercept for fit in fits], dtype=np.float64)
    sse = np.zeros(len(fits), dtype=np.float64)
    for start in range(0, len(y), CHUNK_ROWS):
        index = slice(start, start + CHUNK_ROWS)
        predictions = x[index].astype(np.float64) @ betas + intercepts
        diff = predictions - y[index].astype(np.float64)[:, None]
        sse += np.sum(diff * diff, axis=0)
    return sse / len(y)


def _batch_spline_validation_losses(fits, x, y):
    """Score multiple GLM spline candidates sharing knots/mean/scale in one pass."""
    knots, mean, scale = fits[0].knots, fits[0].mean, fits[0].scale
    scaled_betas = np.column_stack(
        [fit.fit.beta / scale for fit in fits]
    ).astype(np.float32)
    shifts = np.array(
        [
            float(fit.fit.intercept)
            - float(
                mean.astype(np.float64)
                @ (fit.fit.beta.astype(np.float64) / scale.astype(np.float64))
            )
            for fit in fits
        ],
        dtype=np.float64,
    )
    sse = np.zeros(len(fits), dtype=np.float64)
    for start in range(0, len(y), CHUNK_ROWS):
        index = slice(start, start + CHUNK_ROWS)
        basis = _splines(x[index], knots)
        predictions = (basis @ scaled_betas).astype(np.float64) + shifts
        diff = predictions - y[index].astype(np.float64)[:, None]
        sse += np.sum(diff * diff, axis=0)
    return sse / len(y)


def _torch_predict(network, x, device):
    import torch

    network.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(x), CHUNK_ROWS):
            batch = torch.as_tensor(x[start : start + CHUNK_ROWS], device=device)
            prediction = network(batch).flatten()
            output.append(prediction if device == "cuda" else prediction.numpy())
    if device == "cuda":
        predictions = output[0] if len(output) == 1 else torch.cat(output)
        return predictions.cpu().numpy()
    return np.concatenate(output)


def _neural_member(
    x, y, vx, vy, widths, learning_rate, penalty, epochs, batch_size, seed, device
):
    """Train one Appendix B.3 network and restore its best validation epoch."""
    import torch
    from torch import nn

    layers = []
    for width, next_width in zip((x.shape[1], *widths[:-1]), widths):
        layers.extend(
            (nn.Linear(width, next_width), nn.ReLU(), nn.BatchNorm1d(next_width))
        )
    layers.append(nn.Linear(widths[-1], 1))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        network = nn.Sequential(*layers)
        for layer in network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
    network = network.to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    weights = [layer.weight for layer in network if isinstance(layer, nn.Linear)]
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    gpu_training_data = isinstance(x, _CompactCudaNeuralInput) or (
        isinstance(x, torch.Tensor) and x.is_cuda
    )
    for epoch in range(1, epochs + 1):
        network.train()
        order = rng.permutation(len(y))
        if gpu_training_data:
            order = torch.as_tensor(order, device=device)
        start = 0
        while start < len(order):
            stop = min(start + batch_size, len(order))
            # Batch normalization requires at least two training rows.
            if len(order) - stop == 1:
                stop += 1
            indexes = order[start:stop]
            start = stop
            inputs = torch.as_tensor(x[indexes], device=device)
            target = torch.as_tensor(y[indexes], device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = network(inputs).flatten()
            loss = (prediction - target).square().mean() + penalty * sum(
                w.abs().sum() for w in weights
            )
            loss.backward()
            optimizer.step()
        score = _validation_loss(vy, _torch_predict(network, vx, device))
        if score < best_loss:
            best_loss = score
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in network.state_dict().items()
            }
        elif epoch - best_epoch >= 5:
            break
    if best_state is None:
        raise RuntimeError(
            "Neural network training produced a non-finite validation forecast"
        )
    network.load_state_dict(best_state)
    return network, best_epoch


class _CompactCudaNeuralInput:
    """Reconstruct contiguous float32 predictor batches from GPU-resident inputs."""

    def __init__(self, design, parts):
        import torch

        width, macros, industries = parts
        self.shape = design.shape
        self.characteristics = torch.as_tensor(
            design[:, :width], device="cuda"
        ).contiguous()
        self.macros = torch.as_tensor(macros, device="cuda").contiguous()
        self.industries = torch.as_tensor(industries, device="cuda")
        self.interaction_width = width * macros.shape[1]
        self.industry_columns = torch.arange(
            design.shape[1] - self.interaction_width, device="cuda", dtype=torch.int32
        )

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        import torch

        characteristics = self.characteristics[rows]
        macros = self.macros[rows]
        batch = characteristics.new_empty((len(characteristics), self.shape[1]))
        interactions = batch[:, : self.interaction_width].view(
            len(characteristics), macros.shape[1], characteristics.shape[1]
        )
        torch.mul(characteristics[:, None, :], macros[:, :, None], out=interactions)
        batch[:, self.interaction_width :] = (
            self.industries[rows, None] == self.industry_columns
        )
        return batch


def _neural_training_arrays(x, y, vx, device, compact_parts=None):
    """Reuse the fit and validation inputs on the GPU when they fit in memory."""
    if device == "cuda":
        import torch

        free_bytes, _ = torch.cuda.mem_get_info()
        if x.nbytes + y.nbytes + vx.nbytes <= free_bytes - NEURAL_CUDA_WORKSPACE:
            try:
                return tuple(
                    torch.as_tensor(array, device=device) for array in (x, y, vx)
                )
            except torch.OutOfMemoryError:
                # Concurrent applications may have allocated memory after the check.
                pass
        if compact_parts is not None:
            training, validation = compact_parts
            compact_bytes = sum(
                len(matrix) * parts[0] * matrix.itemsize
                + parts[1].nbytes
                + parts[2].nbytes
                for matrix, parts in ((x, training), (vx, validation))
            )
            free_bytes, _ = torch.cuda.mem_get_info()
            if compact_bytes + y.nbytes <= free_bytes - NEURAL_CUDA_WORKSPACE:
                try:
                    return (
                        _CompactCudaNeuralInput(x, training),
                        torch.as_tensor(y, device=device),
                        _CompactCudaNeuralInput(vx, validation),
                    )
                except torch.OutOfMemoryError:
                    pass
    return x, y, vx


@contextmanager
def _gbrt_matrices(x, vx):
    """Provide float64 fitting inputs on disk when GBRT scratch is configured."""
    scratch = os.environ.get("GKX_GBRT_SCRATCH")
    if scratch is None:
        yield x, vx
        return

    with TemporaryDirectory(dir=scratch, prefix=".gkx-gbrt-") as directory:
        matrices = []
        for name, source in (("train", x), ("validation", vx)):
            mapped = np.memmap(
                Path(directory) / name,
                mode="w+",
                dtype=np.float64,
                shape=source.shape,
            )
            for start in range(0, len(source), CHUNK_ROWS):
                index = slice(start, start + CHUNK_ROWS)
                np.copyto(mapped[index], source[index])
            mapped.flush()
            matrices.append(mapped)
        yield tuple(matrices)


class _SharedBinsGBRT(HistGradientBoostingRegressor):
    """Reuse one disk-backed training bin matrix for the same-seed candidates."""

    _training_bins = None

    def _bin_data(self, X, is_training_data):
        cache = self._training_bins
        if not is_training_data or cache is None:
            return super()._bin_data(X, is_training_data)
        if "matrix" in cache:
            self._bin_mapper = cache["mapper"]
            return cache["matrix"]

        mapper = self._bin_mapper.fit(X)
        matrix = np.memmap(
            cache["path"], mode="w+", dtype=np.uint8, shape=X.shape, order="F"
        )
        for start in range(0, len(X), CHUNK_ROWS):
            rows = slice(start, start + CHUNK_ROWS)
            matrix[rows] = mapper.transform(X[rows])
        matrix.flush()
        cache.update(mapper=mapper, matrix=matrix)
        return matrix


def _predict(fit, x):
    """Keep GBRT's float64 prediction conversion within a single row block."""
    if isinstance(fit, HistGradientBoostingRegressor) and len(x) > CHUNK_ROWS:
        return np.concatenate(
            [
                fit.predict(x[start : start + CHUNK_ROWS])
                for start in range(0, len(x), CHUNK_ROWS)
            ]
        )
    return fit.predict(x)


def _fit_candidates(
    model,
    x,
    y,
    vx,
    vy,
    profile,
    seed,
    jobs,
    device,
    *,
    spline_parts=None,
    linear_parts=None,
    neural_parts=None,
):
    """Yield training fits together with the candidate parameters used."""
    smoke = profile in {"smoke", "diagnostic"}
    appendix = profile == "appendix"
    if model in HUBER_MODELS:
        # Appendix Table A.5 gives the 99.9% quantile. Use absolute
        # mean-centered training returns for the threshold.
        delta = max(float(np.quantile(np.abs(y - y.mean()), 0.999)), 1e-7)

    if model in {"OLS", "OLS-3"}:
        fitted, stats = _linear_fit(x, y, delta, 10 if smoke else 50, device=device)
        yield fitted, {"huber_delta": delta, **stats}
    elif model in {"PLS", "PCR"}:
        maximum = min(x.shape[1], len(y) - 1)
        candidates = (
            (0, 1, 2) if smoke else range(0, 101)
        )
        counts = sorted({min(k, maximum) for k in candidates})
        for components, fitted in _component_fits(x, y, model, counts):
            yield fitted, {"components": components}
    elif model in {"ENet", "GLM"}:
        if smoke:
            penalties = [0.001]
        elif model == "ENet":
            penalties = np.geomspace(1e-4, 1e-1, 20 if appendix else 12)
        else:
            penalties = np.geomspace(1e-4, 1e-1, 15 if appendix else 10)
        knots = None
        group_width = 0
        if model == "GLM":
            # Fit the quadratic spline knots to the training window alone.
            knots = _glm_knots(x, spline_parts)
            group_width = len(knots) + 2
        # Standardize both linear (ENet) and quadratic-spline (GLM) columns by
        # training mean/SD per GKX MC_Reg.m so penalties are unit-invariant.
        standardized, mean, scale = _standardized_design(
            x,
            knots,
            scale_columns=True,
            device=device,
            spline_parts=(
                spline_parts if os.environ.get("GKX_CUDA_SPLINES") == "1" else None
            ),
            linear_parts=linear_parts,
        )
        lipschitz = _estimate_lipschitz(standardized, len(y))
        warm_beta = None
        warm_intercept = None
        max_steps = 40 if smoke else (1000 if appendix else 500)
        # Warm-start from largest to smallest penalty for fast KKT convergence.
        for penalty in sorted((float(v) for v in penalties), reverse=True):
            fitted, stats = _proximal_fit(
                standardized,
                y,
                delta,
                penalty,
                max_steps,
                group_width=group_width,
                lipschitz=lipschitz,
                init_beta=warm_beta,
                init_intercept=warm_intercept,
            )
            warm_beta, warm_intercept = fitted.beta, fitted.intercept
            if knots is None:
                beta = fitted.beta / scale
                result = _Linear(beta, fitted.intercept - mean @ beta)
            else:
                result = _Spline(knots, mean, scale, fitted)
            parameters = {
                "penalty": penalty,
                "huber_delta": delta,
                "device": standardized.computation_device,
                "scale_columns": True,
                **stats,
            }
            if standardized.computation_backend != "reference":
                parameters["backend"] = standardized.computation_backend
            yield result, parameters
    elif model == "RF":
        depths = (1,) if smoke else (range(1, 7) if appendix else (2, 4, 6))
        feature_counts = (
            (3,)
            if smoke
            else ((3, 5, 10, 20, 30, 50) if appendix else (5, 15, 30, 50))
        )
        trees = 4 if smoke else (300 if appendix else 100)
        for depth, features in product(
            depths, sorted({min(k, x.shape[1]) for k in feature_counts})
        ):
            forest = RandomForestRegressor(
                n_estimators=trees,
                max_depth=depth,
                max_features=features,
                bootstrap=True,
                random_state=seed,
                n_jobs=jobs,
            )
            yield forest.fit(x, y), {
                "depth": depth,
                "features": features,
                "trees": trees,
            }
    elif model == "GBRT":
        depths = (1,) if smoke else (1, 2)
        rates = (0.1,) if smoke else (0.01, 0.1)
        checkpoints = (2, 5) if smoke else range(1, 1001)
        checkpoint_set = set(checkpoints)
        with _gbrt_matrices(x, vx) as (training, validation):
            bins_scratch = (
                Path(training.filename).parent
                if isinstance(training, np.memmap) and training.filename is not None
                else os.environ.get("GKX_GBRT_SCRATCH")
                or os.environ.get("GKX_DESIGN_SCRATCH")
            )
            reuse_bins = (
                bins_scratch is not None
                and os.environ.get("GKX_GBRT_REUSE_BINS") == "1"
            )
            estimator = _SharedBinsGBRT if reuse_bins else HistGradientBoostingRegressor
            bins_ctx = (
                TemporaryDirectory(dir=bins_scratch, prefix=".gkx-bins-")
                if reuse_bins
                else None
            )
            try:
                training_bins = (
                    {"path": Path(bins_ctx.name) / "training_bins"}
                    if bins_ctx is not None
                    else None
                )
                for depth, rate in product(depths, rates):
                    fit = estimator(
                        loss=_HuberTreeGradient(delta),
                        learning_rate=rate,
                        max_iter=max(checkpoints),
                        max_depth=depth,
                        max_leaf_nodes=2**depth,
                        min_samples_leaf=1,
                        max_bins=63 if smoke else 255,
                        early_stopping=False,
                        random_state=seed,
                    )
                    with threadpool_limits(limits=jobs, user_api="openmp"):
                        if reuse_bins:
                            fit._training_bins = training_bins
                        try:
                            fit.fit(training, y)
                        finally:
                            if reuse_bins:
                                fit._training_bins = None
                        scores = (
                            (_validation_loss(vy, prediction), stage)
                            for stage, prediction in enumerate(
                                fit.staged_predict(validation), 1
                            )
                            if stage in checkpoint_set
                        )
                        _, count = min(scores)
                        del fit._predictors[count:]
                    yield fit, {
                        "depth": depth,
                        "learning_rate": rate,
                        "trees": count,
                        "huber_delta": delta,
                        "histogram_bins": fit.max_bins,
                    }
            finally:
                if bins_ctx is not None:
                    bins_ctx.cleanup()
    else:
        import torch

        widths = NN_WIDTHS[: int(model[-1])]
        rates = (0.001,) if smoke else (0.001, 0.01)
        penalties = (
            (1e-5,)
            if smoke
            else (np.geomspace(1e-5, 1e-3, 5) if appendix else (1e-5, 1e-4, 1e-3))
        )
        ensemble = 1 if smoke else (10 if appendix else 5)
        epochs = (
            12
            if profile == "diagnostic"
            else (4 if smoke else (100 if appendix else 60))
        )
        batch_size = 512 if profile == "diagnostic" else (64 if smoke else 10_000)
        neural_x, neural_y, neural_vx = _neural_training_arrays(
            x, y, vx, device, neural_parts
        )
        threads = torch.get_num_threads()
        if device == "cpu":
            torch.set_num_threads(jobs)
        try:
            for rate, penalty in product(rates, penalties):
                members = []
                best_epochs = []
                for member in range(ensemble):
                    network, epoch = _neural_member(
                        neural_x,
                        neural_y,
                        neural_vx,
                        vy,
                        widths,
                        rate,
                        float(penalty),
                        epochs,
                        batch_size,
                        seed + member,
                        device,
                    )
                    members.append(network)
                    best_epochs.append(epoch)
                parameters = {
                    "learning_rate": rate,
                    "penalty": float(penalty),
                    "ensemble": ensemble,
                    "batch_size": batch_size,
                    "best_epochs": tuple(best_epochs),
                    "epochs_cap": epochs,
                }
                if isinstance(neural_x, _CompactCudaNeuralInput):
                    parameters["input_storage"] = "compact_cuda"
                yield _Neural(tuple(members), device), parameters
        finally:
            if device == "cpu":
                torch.set_num_threads(threads)


def _importance(fit, x, y, characteristics, macros, industry_codes):
    """Measure training R² loss from zeroing the raw inputs in each block."""
    n_chars = len(characteristics)
    last_characteristic = n_chars * (1 + len(macros))
    blocks = [
        ("characteristic", name, np.arange(j, last_characteristic, n_chars))
        for j, name in enumerate(characteristics)
    ]
    if industry_codes:
        blocks.append(
            ("characteristic", "sic2", np.arange(last_characteristic, x.shape[1]))
        )
    blocks.extend(
        ("macro", name, np.arange(j * n_chars, (j + 1) * n_chars))
        for j, name in enumerate(macros, 1)
    )
    active_blocks = [(index, columns) for index, (_, _, columns) in enumerate(blocks)]
    if isinstance(fit, HistGradientBoostingRegressor):
        # Zeroing predictors unused by every fitted split leaves forecasts unchanged.
        used_columns = np.zeros(x.shape[1], dtype=bool)
        for stage in fit._predictors:
            for tree in stage:
                nodes = tree.nodes
                used_columns[nodes["feature_idx"][nodes["is_leaf"] == 0]] = True
        active_blocks = [
            (index, columns)
            for index, columns in active_blocks
            if used_columns[columns].any()
        ]
    neural_cuda = isinstance(fit, _Neural) and fit.device == "cuda"
    if neural_cuda:
        import torch

        free_memory, _ = torch.cuda.mem_get_info()
        chunk_bytes = min(len(x), CHUNK_ROWS) * x.shape[1] * x.itemsize
        neural_cuda = 2 * chunk_bytes + 128 * 1024**2 <= free_memory
        if neural_cuda:
            active_blocks = [
                (block, torch.as_tensor(columns, device=fit.device))
                for block, columns in active_blocks
            ]
    baseline_error = _predict(fit, x) - y
    denominator = np.sum(np.square(y.astype(np.float64)))
    increments = np.zeros(len(blocks))
    if isinstance(fit, _Spline):
        # Each spline term depends on one raw predictor. Centering cancels
        # when subtracting the full forecast from the ablated forecast.
        spline_weights = (fit.fit.beta / fit.scale).reshape(x.shape[1], -1)
        zero_basis = _splines(np.zeros_like(x[:1]), fit.knots).reshape(x.shape[1], -1)
        zero_effect = np.einsum("pt,pt->p", zero_basis, spline_weights)
    for start in range(0, len(y), CHUNK_ROWS):
        index = slice(start, start + CHUNK_ROWS)
        # Reuse the CUDA chunk across all ablations and ensemble members.
        features = (
            torch.as_tensor(x[index], device=fit.device)
            if neural_cuda
            else x[index].copy()
        )
        error = baseline_error[index].astype(np.float64)
        if isinstance(fit, _Spline):
            basis = _splines(features, fit.knots).reshape(len(features), x.shape[1], -1)
            spline_difference = zero_effect - np.einsum(
                "rpt,pt->rp", basis, spline_weights
            )
        for block, columns in active_blocks:
            if isinstance(fit, _Linear):
                difference = -(features[:, columns] @ fit.beta[columns])
            elif isinstance(fit, _Spline):
                difference = spline_difference[:, columns].sum(axis=1)
            else:
                before = features[:, columns]
                features[:, columns] = 0
                difference = fit.predict(features) - y[index] - error
                features[:, columns] = before
            increments[block] += difference @ (difference + 2 * error)
    return [
        (kind, name, value / denominator if denominator else float("nan"))
        for (kind, name, _), value in zip(blocks, increments)
    ]


def _subsample_rows(mask, limit, rng):
    positions = np.flatnonzero(mask)
    if len(positions) > limit:
        positions = np.sort(rng.choice(positions, size=limit, replace=False))
    return positions


def fit_predict(
    panel: pd.DataFrame,
    *,
    characteristics: Sequence[str],
    macros: Sequence[str],
    first_year: int = 1987,
    last_year: int | None = None,
    first_validation_year: int = 1975,
    forecast_years: Sequence[int] | None = None,
    model_names: Sequence[str] = MODEL_NAMES,
    profile: str = "course",
    seed: int = 32800,
    importance: bool = False,
    device: str = "cpu",
    industry_codes: Sequence[int] | None = None,
    jobs: int = 1,
    importance_rows: int | None = None,
    on_result=None,
    on_fitted=None,
) -> ModelResults:
    """Predict stock-month excess returns with the paper's annual forecasting design.

    The calendar boundaries refer to realized return months. Each forecast
    year uses expanding training and a rolling validation window. Test rows
    can have missing realized returns so their forecasts remain available for
    forming portfolios. `forecast_years` lets a scheduler run one or more years
    while retaining the study-wide boundaries. By default industry levels are
    discovered in the training window. Provide authoritative fixed levels
    with `industry_codes` when available. `on_result` receives each finished
    model-year result before the next model starts. The diagnostic profile
    caps the fit and validation rows separately and forecasts every test row.
    """
    names = tuple(model_names)
    features = tuple(characteristics)
    macro_names = tuple(macros)
    if not features or len(set(features + macro_names)) != len(features) + len(
        macro_names
    ):
        raise ValueError(
            "Supply unique predictor names and at least one stock characteristic"
        )
    if not names or len(set(names)) != len(names) or set(names).difference(MODEL_NAMES):
        raise ValueError(f"Select one or more distinct models from {MODEL_NAMES}")
    if "OLS-3" in names and not set(BASELINE_FEATURES).issubset(features):
        raise ValueError(f"OLS-3 requires the ranked fundamentals {BASELINE_FEATURES}")
    if profile not in PROFILES or device not in {"cpu", "cuda"} or jobs < 1:
        raise ValueError(
            f"Choose from {PROFILES}, device cpu/cuda, and a positive worker count"
        )
    if importance_rows is not None and importance_rows < 1:
        raise ValueError("importance_rows must be positive")
    validation_years = first_year - first_validation_year
    if validation_years < 1:
        raise ValueError(
            "The validation window must begin before the first forecast year"
        )

    sparse_only = names == ("OLS-3",)
    design_columns = BASELINE_FEATURES if sparse_only else features
    design_macros = () if sparse_only else macro_names
    columns = [*KEYS, "excess_return", *design_columns, *design_macros]
    if not sparse_only:
        columns.append("sic2")
    metadata = [column for column in PREDICTION_COLUMNS if column in panel]
    missing = set(columns).difference(panel.columns)
    if missing:
        raise ValueError(f"Panel is missing required columns: {sorted(missing)}")
    with pd.option_context("mode.copy_on_write", True):
        work = panel.loc[:, [*columns, *metadata]].copy(deep=False)
    work["date"] = _month_end(work["date"])
    work["target_date"] = _month_end(work["target_date"])
    if work[KEYS].isna().any(axis=None) or work.duplicated(["permno", "date"]).any():
        raise ValueError("Panel requires nonmissing, unique stock-month keys")
    if not work["target_date"].eq(work["date"] + pd.offsets.MonthEnd(1)).all():
        raise ValueError("Each realized return must be dated one month after formation")
    dates = work["target_date"].to_numpy()
    keys = work["permno"].to_numpy()
    if not work["target_date"].is_monotonic_increasing or np.any(
        (dates[1:] == dates[:-1]) & (keys[1:] < keys[:-1])
    ):
        work = work.sort_values(["target_date", "permno"], ignore_index=True)
    realized = work["excess_return"].to_numpy(dtype=np.float32, na_value=np.nan)
    if np.isinf(realized).any():
        raise ValueError("Realized returns must be finite or missing")
    calendar = work["target_date"].dt.year.to_numpy()
    if not len(work):
        raise ValueError("The model panel is empty")
    last_year = int(calendar[-1]) if last_year is None else last_year
    years = (
        tuple(range(first_year, last_year + 1))
        if forecast_years is None
        else tuple(sorted(forecast_years))
    )
    if (
        not years
        or len(set(years)) != len(years)
        or any(year < first_year or year > last_year for year in years)
    ):
        raise ValueError(
            "Select unique forecast years inside the committed evaluation interval"
        )

    forecasts = []
    selection = []
    importance_values = []
    if device == "cuda" and any(
        name.startswith("NN") or name in {"OLS", "ENet", "GLM"} for name in names
    ):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable to PyTorch")
    use_fused_splines = (
        device == "cuda"
        and "GLM" in names
        and os.environ.get("GKX_CUDA_SPLINES") == "1"
    )
    use_compact_neural = (
        device == "cuda"
        and any(name.startswith("NN") for name in names)
        and os.environ.get("GKX_COMPACT_CUDA_NN") == "1"
    )
    use_compact_enet = (
        device == "cuda"
        and "ENet" in names
        and os.environ.get("GKX_COMPACT_CUDA_ENET") == "1"
    )
    design_scratch = os.environ.get("GKX_DESIGN_SCRATCH")
    needs_glm_parts = "GLM" in names and (use_fused_splines or design_scratch)

    def build_design(rows, macro_stats=None, design_levels=None):
        active_levels = levels if design_levels is None else design_levels
        if design_scratch:
            return _disk_design(
                rows,
                design_columns,
                design_macros,
                active_levels,
                design_scratch,
                macro_stats,
            )
        return _design(rows, design_columns, design_macros, active_levels, macro_stats)

    nn_macro_scale = os.environ.get("GKX_NN_MACRO_SCALE") == "1"
    scaled_models = (
        MACRO_SCALED_MODELS | {f"NN{k}" for k in range(1, 6)}
        if nn_macro_scale
        else MACRO_SCALED_MODELS
    )
    macro_modes = {
        name in scaled_models for name in names if name not in {"OLS", "OLS-3"}
    }
    single_design_mode = len(macro_modes) <= 1
    default_scaled = next(iter(macro_modes), False) if single_design_mode else False

    for year in years:
        start = year - validation_years
        train_mask = (calendar < start) & np.isfinite(realized)
        validation_mask = (
            (calendar >= start) & (calendar < year) & np.isfinite(realized)
        )
        test_mask = calendar == year
        if sparse_only:
            levels = ()
        elif industry_codes is None:
            valid_sic = work.loc[train_mask, "sic2"].dropna()
            levels = tuple(sorted(valid_sic[valid_sic > 0].unique()))
        else:
            levels = tuple(industry_codes)
        if len(set(levels)) != len(levels):
            raise ValueError("SIC code levels must be unique")
        sample_metadata = {}
        train_rows, validation_rows = train_mask, validation_mask
        if profile == "diagnostic":
            rng = np.random.default_rng(seed + year)
            train_rows = _subsample_rows(train_mask, DIAGNOSTIC_FIT_ROWS, rng)
            validation_rows = _subsample_rows(validation_mask, DIAGNOSTIC_FIT_ROWS, rng)
            sample_metadata = {
                "eligible_train_rows": int(train_mask.sum()),
                "eligible_validation_rows": int(validation_mask.sum()),
                "sampling_seed": seed + year,
            }
        train = work.iloc[train_rows]
        valid = work.iloc[validation_rows]
        test = work.loc[test_mask]
        train_y, valid_y = realized[train_rows], realized[validation_rows]
        if len(train_y) < 2 or not len(valid_y) or test.empty:
            raise ValueError(
                f"Year {year} requires populated training, validation and test windows"
            )
        macro_stats = _macro_standardization(train, design_macros)
        active_scaled = None
        x = vx = tx = training_parts = neural_parts = None
        for name in names:
            model_importance = []
            if name == "OLS":
                # Full OLS has no validation-tuned hyperparameters, so fit on all
                # pre-test observations (training + validation) to match GKX Table 1.
                ols_rows = (
                    np.concatenate((train_rows, validation_rows))
                    if profile == "diagnostic"
                    else (train_mask | validation_mask)
                )
                ols_train = work.iloc[ols_rows]
                ols_y = realized[ols_rows]
                if industry_codes is None:
                    ols_sic = ols_train["sic2"].dropna()
                    ols_levels = tuple(sorted(ols_sic[ols_sic > 0].unique()))
                else:
                    ols_levels = tuple(industry_codes)
                ols_stats = (
                    _macro_standardization(ols_train, design_macros)
                    if name in scaled_models
                    else None
                )
                ols_x = build_design(ols_train, ols_stats, ols_levels)
                ols_tx = _design(
                    test, design_columns, design_macros, ols_levels, ols_stats
                )
                with threadpool_limits(limits=jobs):
                    best, parameters = next(
                        _fit_candidates(
                            name,
                            ols_x,
                            ols_y,
                            None,
                            None,
                            profile,
                            seed + year * 100,
                            jobs,
                            device,
                        )
                    )
                    prediction = _predict(best, ols_tx)
                    if not np.isfinite(prediction).all():
                        raise RuntimeError(
                            f"{name} {year} produced non-finite out-of-sample forecasts"
                        )
                fit_train_rows = len(ols_y)
                fit_validation_rows = 0
                fit_industry_dummies = len(ols_levels)
                loss = None
                del ols_x, ols_tx, ols_train
            else:
                if name == "OLS-3":
                    want_scaled = (
                        active_scaled if active_scaled is not None else default_scaled
                    )
                else:
                    want_scaled = name in scaled_models
                if active_scaled != want_scaled:
                    # Release previous design before switching macro scaling mode.
                    x = vx = tx = training_parts = neural_parts = None
                    stats = macro_stats if want_scaled else None
                    x = build_design(train, stats)
                    compact_neural = use_compact_neural and (
                        x.nbytes
                        + len(valid_y) * x.shape[1] * x.itemsize
                        + train_y.nbytes
                        > torch.cuda.mem_get_info()[0] - NEURAL_CUDA_WORKSPACE
                    )
                    if needs_glm_parts or compact_neural or use_compact_enet:
                        training_parts = _compact_predictor_parts(
                            train, design_columns, design_macros, levels, stats
                        )
                    vx = build_design(valid, stats)
                    if compact_neural:
                        neural_parts = (
                            training_parts,
                            _compact_predictor_parts(
                                valid, design_columns, design_macros, levels, stats
                            ),
                        )
                    tx = _design(test, design_columns, design_macros, levels, stats)
                    active_scaled = want_scaled
                    if single_design_mode:
                        del train, valid
                # The sparse benchmark omits both interactions and industry dummies.
                if name == "OLS-3":
                    sparse_columns = [
                        design_columns.index(feature) for feature in BASELINE_FEATURES
                    ]
                    fit_x, score_x, test_x = (
                        np.ascontiguousarray(value[:, sparse_columns])
                        for value in (x, vx, tx)
                    )
                else:
                    fit_x, score_x, test_x = x, vx, tx
                best, parameters, loss = None, None, float("inf")
                with threadpool_limits(limits=jobs):
                    candidates = _fit_candidates(
                        name,
                        fit_x,
                        train_y,
                        score_x,
                        valid_y,
                        profile,
                        seed + year * 100,
                        jobs,
                        device,
                        spline_parts=training_parts if name == "GLM" else None,
                        linear_parts=(
                            training_parts
                            if name == "ENet" and use_compact_enet
                            else None
                        ),
                        neural_parts=neural_parts if name.startswith("NN") else None,
                    )
                    if name in {"PLS", "PCR", "ENet"}:
                        materialized = list(candidates)
                        if materialized:
                            losses = _batch_linear_validation_losses(
                                [item[0] for item in materialized], score_x, valid_y
                            )
                            for (fitted, params), score in zip(materialized, losses):
                                score_val = float(score)
                                if score_val < loss:
                                    best, parameters, loss = fitted, params, score_val
                    elif name == "GLM":
                        materialized = list(candidates)
                        if materialized:
                            losses = _batch_spline_validation_losses(
                                [item[0] for item in materialized], score_x, valid_y
                            )
                            for (fitted, params), score in zip(materialized, losses):
                                score_val = float(score)
                                if score_val < loss:
                                    best, parameters, loss = fitted, params, score_val
                    else:
                        for fitted, params in candidates:
                            score = _validation_loss(valid_y, _predict(fitted, score_x))
                            if score < loss:
                                best, parameters, loss = fitted, params, score
                    if best is None:
                        raise RuntimeError(
                            f"{name} {year} produced no finite validation forecast"
                        )
                    prediction = _predict(best, test_x)
                    if not np.isfinite(prediction).all():
                        raise RuntimeError(
                            f"{name} {year} produced non-finite out-of-sample forecasts"
                        )
                    if importance and name not in {"OLS", "OLS-3"}:
                        ix, iy = fit_x, train_y
                        if importance_rows is not None and len(iy) > importance_rows:
                            random = np.random.default_rng(seed + year)
                            subsample = np.sort(
                                random.choice(
                                    len(iy), size=importance_rows, replace=False
                                )
                            )
                            ix, iy = ix[subsample], iy[subsample]
                        for kind, variable, value in _importance(
                            best, ix, iy, features, macro_names, levels
                        ):
                            model_importance.append((year, name, kind, variable, value))
                fit_train_rows = len(train_y)
                fit_validation_rows = len(valid_y)
                fit_industry_dummies = 0 if name == "OLS-3" else len(levels)
            if on_fitted is not None:
                # Capture the exact design used to make this forecast, including
                # the full pre-test OLS universe and any training-only scaling.
                if name == "OLS-3":
                    spec = (BASELINE_FEATURES, (), (), None)
                elif name == "OLS":
                    spec = (design_columns, design_macros, ols_levels, ols_stats)
                else:
                    spec = (design_columns, design_macros, levels,
                            macro_stats if name in scaled_models else None)
                on_fitted(year, name, best, spec)
            forecasts.append(
                test.loc[:, [*KEYS, "excess_return", *metadata]].assign(
                    model=name, prediction=prediction
                )
            )
            selection.append(
                {
                    "year": year,
                    "model": name,
                    "validation_mse": loss,
                    "train_rows": fit_train_rows,
                    "validation_rows": fit_validation_rows,
                    "forecast_rows": len(test),
                    "first_validation_year": start,
                    "industry_dummies": fit_industry_dummies,
                    "profile": profile,
                    "parameters": parameters,
                    **sample_metadata,
                }
            )
            importance_values.extend(model_importance)
            if on_result is not None:
                on_result(
                    ModelResults(
                        forecasts[-1],
                        pd.DataFrame(selection[-1:]),
                        pd.DataFrame(model_importance, columns=IMPORTANCE_COLUMNS),
                    )
                )
    return ModelResults(
        pd.concat(forecasts, ignore_index=True),
        pd.DataFrame(selection),
        pd.DataFrame(importance_values, columns=IMPORTANCE_COLUMNS),
    )
