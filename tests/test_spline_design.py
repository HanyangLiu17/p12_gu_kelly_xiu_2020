"""Verify frozen-training transforms and lazy solver compatibility."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.linear_models import fit_huber
from gkx.spline_design import SplineState, WithIntercept, expand


class SplineTests(unittest.TestCase):
    def test_validation_batch_cannot_recenter_its_own_features(self):
        training = np.array([[-1., 2.], [0., 4.], [1., 1.], [2., 5.], [3., 3.]])
        state = SplineState.fit(training, knot_count=3, batch_size=2)
        future = np.array([[20., 1.], [-10., 8.]])
        alone = state.transform(future[:1])[:]
        together = state.transform(future)[:1]
        np.testing.assert_array_equal(alone, together)
        raw = expand(training, state.knots)
        np.testing.assert_allclose(state.means, raw.mean(axis=0))
        np.testing.assert_allclose(state.scales, raw.std(axis=0, ddof=1))
        np.testing.assert_array_equal(state.groups, [0, 0, 0, 0, 1, 1, 1, 1])

    def test_lazy_and_dense_huber_group_solutions_agree(self):
        x = np.linspace(-1, 1, 30)[:, None]
        y = 0.1 + 0.2*x[:, 0] + 0.3*x[:, 0]**2
        state = SplineState.fit(x)
        lazy = WithIntercept(state.transform(x))
        groups = np.r_[0, state.groups + 1]
        options = dict(delta=0.3, lam=0.01, groups=groups, unpenalized=[0], tolerance=1e-7)
        a = fit_huber(lazy, y, batch_size=7, **options)
        b = fit_huber(lazy[:], y, batch_size=30, **options)
        np.testing.assert_allclose(a.predict(lazy, batch_size=9), b.predict(lazy[:]), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
