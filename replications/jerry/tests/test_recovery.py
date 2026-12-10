"""The recovery solver must satisfy the original objective for all groups."""

import sys
from pathlib import Path

import numpy as np
import pytest
from gkx.models import spline_basis
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "acceleration"))
from proximal import SplineDesign, solve


@pytest.mark.parametrize("glm", [False, True])
def test_global_kkt_and_cache_budget(glm):
    rng = np.random.default_rng(865)
    x = rng.normal(size=(3500, 12)).astype("f4")
    x[:, 6] = x[:, 2]
    x[:, 10] = 0
    y = (0.01 + 0.015 * x[:, 2] + rng.normal(0, 0.07, len(x))).astype("f4")
    y[0] = 2.0
    knots = np.quantile(x, [0.25, 0.5, 0.75], axis=0).astype("f4") if glm else None
    dense = spline_basis(x, knots) if glm else x
    lazy = SplineDesign(x, knots, spline_basis) if glm else x
    penalty = 0.003
    with threadpool_limits(1):
        ref = solve(dense, y, penalty, knots, 3000, 0, lambda *_: None)
        fit = solve(lazy, y, penalty, knots, 3000, 2**25, lambda *_: None)
    assert fit.optimizer["converged"] and ref.optimizer["converged"]
    np.testing.assert_allclose(fit.predict(x), ref.predict(x), rtol=1e-6, atol=1e-7)
    # Independent subgradient calculation over all original float32 columns, accumulated in float64.
    a = dense.astype("f8")
    delta = fit.optimizer["huber_delta"]
    c = np.clip(fit.intercept + a @ fit.beta - y, -delta, delta)
    l1 = penalty if glm else penalty / 2
    l2 = 0 if glm else penalty / 2
    group = 4 if glm else 1
    gradient = ((a.T @ c) / len(y) + l2 * fit.beta).reshape(-1, group)
    b = fit.beta.reshape(-1, group)
    tol = fit.optimizer["kkt_tolerance"]
    assert abs(c.mean()) <= tol
    for bj, gj in zip(b, gradient):
        norm = np.linalg.norm(bj)
        assert (
            np.linalg.norm(gj + l1 * bj / norm)
            if norm
            else max(0.0, np.linalg.norm(gj) - l1)
        ) <= tol + 1e-12


def test_neural_checkpoint_retains_batchnorm_precision():
    import pickle

    import torch
    from gkx.neural import UnfoldedMember, VerifiedEnsemble, verified_member

    net = torch.nn.Sequential(
        torch.nn.Linear(1, 2),
        torch.nn.ReLU(),
        torch.nn.BatchNorm1d(2),
        torch.nn.Linear(2, 1),
    ).eval()
    with torch.no_grad():
        first, bn, last = net[0], net[2], net[3]
        first.weight.fill_(0.003)
        first.bias.fill_(1000)
        bn.running_mean.fill_(1000)
        bn.running_var.fill_(0.01)
        bn.weight.fill_(20)
        bn.bias.zero_()
        last.weight.fill_(0.501)
        last.bias.fill_(0.001)
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        shift = bn.bias - bn.running_mean * scale
        affine = [
            (first.weight.T.numpy().copy(), first.bias.numpy().copy()),
            (
                (scale[:, None] * last.weight.T).numpy(),
                (last.bias + shift @ last.weight.T).numpy(),
            ),
        ]
        x = np.linspace(-1, 1, 97, dtype="f4")[:, None]
        expected = net(torch.from_numpy(x)).numpy().ravel()
        member, diagnostics = verified_member(net, affine, x[:32])
        assert isinstance(member, UnfoldedMember)
        assert diagnostics["folded_probe_max_abs"] > 2e-6
        assert diagnostics["stored_probe_max_abs"] < 2e-6
        saved = pickle.loads(pickle.dumps(VerifiedEnsemble([member], [])))
        np.testing.assert_allclose(saved.predict(x), expected, rtol=2e-5, atol=2e-6)

    plain = torch.nn.Sequential(torch.nn.Linear(1, 1)).eval()
    layer = plain[0]
    affine = [
        (layer.weight.detach().T.numpy().copy(), layer.bias.detach().numpy().copy())
    ]
    stored, diagnostics = verified_member(plain, affine, x[:32])
    assert stored is affine and diagnostics == {}
