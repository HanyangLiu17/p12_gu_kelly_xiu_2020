"""Independent certificates for an unconnected alternative Huber solver."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from gkx.huber_cached import HuberMoments
from gkx.huber_irls import fit_unpenalized_irls
from gkx.linear_models import huber_value_gradient


class HuberIrlsTests(unittest.TestCase):
    def test_scalar_clipped_score_has_known_solution(self):
        x, y = np.ones((4, 1)), np.array([1., 1., 1., 100.])
        fitted, history = fit_unpenalized_irls(HuberMoments(x, y, 1.), tolerance=1e-10)
        self.assertAlmostEqual(fitted.coef[0], 4/3, places=9)
        self.assertLessEqual(fitted.stationarity, 1e-10)
        self.assertTrue(all(item["full_row_certificate"] for item in history))

    def test_ill_conditioned_training_with_outliers_still_uses_original_score(self):
        rng = np.random.default_rng(222)
        factors = rng.normal(size=(500, 4))
        x = np.column_stack([np.ones(500), factors, factors+rng.normal(0, 1e-3, (500, 4))])
        y = .2*x[:, 1]-.1*x[:, 3]+rng.normal(0, .08, 500)
        y[::19] += 3
        with threadpool_limits(limits=1):
            fitted, _ = fit_unpenalized_irls(HuberMoments(x, y, .4), tolerance=1e-8)
        value, gradient = huber_value_gradient(x, y, fitted.coef, .4)
        self.assertLessEqual(np.linalg.norm(gradient, ord=np.inf), 1e-8)
        self.assertAlmostEqual(value, fitted.objective, places=12)
        reference = minimize(lambda coef: huber_value_gradient(x, y, coef, .4), np.zeros(x.shape[1]),
                             method="BFGS", jac=True, options={"gtol": 1e-9, "maxiter": 5000})
        self.assertAlmostEqual(fitted.objective, reference.fun, delta=1e-8)

    def test_exactly_collinear_columns_do_not_require_a_ridge_penalty(self):
        t = np.linspace(-1, 1, 100)
        x = np.column_stack([np.ones(100), t, 2*t])
        y = .2+.3*t
        fitted, _ = fit_unpenalized_irls(HuberMoments(x, y, 100.))
        np.testing.assert_allclose(fitted.predict(x), y, atol=1e-10)

    def test_cap_failure_cannot_count_as_a_completed_fit(self):
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            fit_unpenalized_irls(HuberMoments(np.ones((4, 1)), np.array([1., 1., 1., 100.]), 1.),
                                max_iter=1, tolerance=1e-12)


if __name__ == "__main__":
    unittest.main()
