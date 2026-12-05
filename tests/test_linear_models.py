"""Independent analytic and established-estimator checks for B's numeric kernels."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.linear_models import component_paths, fit_huber, huber_value_gradient


class LinearModelTests(unittest.TestCase):
    def test_huber_location_has_hand_computable_clipped_score(self):
        # Three unit observations and one outlier: 3*(b-1)-1=0, hence b=4/3.
        fit = fit_huber(np.ones((4, 1)), np.array([1., 1., 1., 100.]),
                        delta=1., tolerance=1e-10)
        self.assertAlmostEqual(fit.coef[0], 4 / 3, places=8)
        self.assertLess(fit.stationarity, 1e-10)

    def test_huber_gradient_matches_finite_difference(self):
        x = np.array([[1., -2.], [0.2, 0.8], [0.1, 1.]])
        y, coef = np.array([0.4, -0.2, 2.]), np.array([0.1, 0.4])
        _, gradient = huber_value_gradient(x, y, coef, delta=0.3, batch_size=2)
        step = 1e-6
        numerical = []
        for j in range(2):
            move = np.eye(2)[j] * step
            high = huber_value_gradient(x, y, coef + move, 0.3)[0]
            low = huber_value_gradient(x, y, coef - move, 0.3)[0]
            numerical.append((high - low) / (2 * step))
        np.testing.assert_allclose(gradient, numerical, rtol=1e-7)

    def test_elastic_net_penalty_matches_closed_form_not_sklearn_scaling(self):
        # N=2 and X=I: mean SSE = 0.5*sum((y-b)^2).
        # lambda=1, rho=.5 => soft(y,.5)/1.5.
        y = np.array([2., -0.1])
        fit = fit_huber(np.eye(2), y, delta=100., lam=1., rho=0.5, tolerance=1e-9)
        np.testing.assert_allclose(fit.coef, [1., 0.], atol=1e-8)

    def test_group_penalty_selects_whole_group(self):
        y = np.array([3., 4.])
        fit = fit_huber(np.eye(2), y, delta=100., lam=1., groups=[0, 0], tolerance=1e-9)
        np.testing.assert_allclose(fit.coef, y * (1 - 1 / 5), atol=1e-8)

    def test_nonconvergence_is_not_reported_as_a_successful_fit(self):
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            fit_huber(np.ones((4, 1)), np.array([1., 1., 1., 100.]),
                      delta=1., max_iter=1, tolerance=1e-12)

    def test_pcr_matches_independent_svd_regression(self):
        rng = np.random.default_rng(53)
        x = rng.normal(size=(120, 7)) * np.arange(1, 8) + 20
        y = 0.7 * x[:, 1] - x[:, 3] + rng.normal(size=120)
        paths = component_paths(x, y, 4, method="PCR", batch_size=17)
        z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
        _, _, vt = np.linalg.svd(z, full_matrices=False)
        for k, fit in paths.items():
            scores = z @ vt[:k].T
            beta = np.linalg.lstsq(scores, y - y.mean(), rcond=None)[0]
            np.testing.assert_allclose(fit.predict(x), scores @ beta + y.mean(), atol=1e-9)

    def test_pls_matches_independent_library_on_new_observations(self):
        from sklearn.cross_decomposition import PLSRegression
        rng = np.random.default_rng(71)
        x = rng.normal(size=(100, 6)) * np.arange(1, 7) + 10
        y = 0.3 * x[:, 1] - x[:, 4] + rng.normal(size=100)
        future = rng.normal(size=(10, 6)) * np.arange(1, 7) + 10
        paths = component_paths(x, y, 4, method="PLS", batch_size=13)
        for k, fit in paths.items():
            library = PLSRegression(n_components=k, scale=True).fit(x, y)
            np.testing.assert_allclose(fit.predict(future), library.predict(future).ravel(), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
