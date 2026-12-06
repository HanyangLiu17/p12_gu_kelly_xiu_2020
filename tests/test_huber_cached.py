"""Independent objectives/certificates and adversarial screening checks."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from gkx.huber_cached import HuberMoments, fit_huber_cached
from gkx.linear_models import fit_huber, huber_value_gradient
from gkx.spline_design import SplineState, WithIntercept


class CachedHuberTests(unittest.TestCase):
    def test_screening_remains_exact_after_large_steps_refreshes_and_outlier_sign_changes(self):
        rng = np.random.default_rng(381)
        x, y = rng.normal(size=(311, 9)), rng.normal(size=311)
        x[:10] *= 1e3
        engine = HuberMoments(x, y, .4, batch_size=37)
        for scale in [.0001, .01, 4., .003, 2., 0.]:
            coef = rng.normal(size=9)*scale
            actual, gradient = engine.value_gradient(coef)
            expected, score = huber_value_gradient(x, y, coef, .4, 19)
            self.assertAlmostEqual(actual, expected, delta=3e-8)
            np.testing.assert_allclose(gradient, score, atol=1e-9, rtol=1e-9)
        self.assertGreater(engine.full_refreshes, 0)

    def test_boundary_and_rank_deficiency_use_all_required_huber_rows(self):
        x = np.array([[1., 1., 0.], [1., 0., 1.], [1., 1., 0.], [1., 0., 1.]])
        y = np.array([1., -1., .5, -.5])
        engine = HuberMoments(x, y, .5, 2)
        for coef in [np.zeros(3), np.array([0., np.finfo(float).eps, 0.]), np.ones(3)]:
            value, gradient = engine.value_gradient(coef)
            direct, score = huber_value_gradient(x, y, coef, .5)
            self.assertAlmostEqual(value, direct, places=13)
            np.testing.assert_allclose(gradient, score, atol=1e-14)

    def test_sparse_tail_screening_avoids_a_full_scan_without_dropping_loss_terms(self):
        rng = np.random.default_rng(97)
        x, y = rng.normal(size=(4000, 15)), rng.normal(0, .05, 4000)
        y[:4] = [3., -4., 5., -6.]
        engine = HuberMoments(x, y, .5)
        coef = rng.normal(0, 1e-4, 15)
        value, gradient = engine.value_gradient(coef)
        expected, score = huber_value_gradient(x, y, coef, .5)
        np.testing.assert_allclose([value], [expected], atol=1e-14)
        np.testing.assert_allclose(gradient, score, atol=1e-14)
        self.assertEqual(engine.full_refreshes, 0)
        self.assertLess(engine.residual_rows, 40)

    def test_full_huber_fit_matches_independent_scipy_optimizer_with_outliers(self):
        rng = np.random.default_rng(65)
        x = np.column_stack([np.ones(130), rng.normal(size=(130, 5))])
        y = x @ np.array([.2, -.3, .1, 0., -.2, .05])+rng.normal(0, .1, 130)
        y[::11] += 3
        delta = .25

        def objective(coef):
            residual = x @ coef-y
            absolute = np.abs(residual)
            value = np.mean(np.where(absolute <= delta, residual**2, 2*delta*absolute-delta**2))
            score = 2/len(y)*x.T @ np.clip(residual, -delta, delta)
            return value, score

        reference = minimize(objective, np.zeros(6), jac=True, method="BFGS", options={"gtol": 1e-10})
        fitted = fit_huber_cached(HuberMoments(x, y, delta), unpenalized=[0], tolerance=1e-9)
        np.testing.assert_allclose(fitted.predict(x), x @ reference.x, atol=2e-8)
        self.assertLessEqual(fitted.stationarity, 1e-9)

    def test_enet_and_spline_group_paths_match_original_full_row_objective(self):
        rng = np.random.default_rng(29)
        raw = rng.normal(size=(100, 3))
        y = .2*raw[:, 0]+rng.normal(0, .15, 100)
        y[:3] += 2
        spline = SplineState.fit(raw)
        for x, groups in [(WithIntercept(raw), None), (WithIntercept(spline.transform(raw)), np.r_[0, spline.groups+1])]:
            with threadpool_limits(limits=1):
                engine = HuberMoments(x, y, .4, 23)
                for penalty in [.1, .01]:
                    baseline = fit_huber(x, y, delta=.4, lam=penalty, groups=groups, unpenalized=[0], max_iter=10000)
                    fitted = fit_huber_cached(engine, lam=penalty, groups=groups, unpenalized=[0], max_iter=10000)
                    self.assertAlmostEqual(fitted.objective, baseline.objective, delta=1e-10)
                    np.testing.assert_allclose(fitted.predict(x), baseline.predict(x), atol=1e-5)
                    self.assertLessEqual(fitted.stationarity, 1e-7)

    def test_nonconvergence_is_not_exported_as_a_fit(self):
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            fit_huber_cached(HuberMoments(np.ones((4, 1)), np.array([1., 1., 1., 100.]), 1.), max_iter=1, tolerance=1e-12)


if __name__ == "__main__":
    unittest.main()
