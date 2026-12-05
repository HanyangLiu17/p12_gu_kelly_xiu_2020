"""Check zero-initialized boosting and exact use of the selected tree prefix."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.nonlinear_models import candidate_grid, fit_candidates


class NonlinearTests(unittest.TestCase):
    def test_gbrt_zero_initialization_and_selected_prefix(self):
        xt, xv = np.arange(20.)[:, None], np.arange(5.)[:, None]
        fit, parameters, scores = fit_candidates(
            "GBRT+H", xt, np.full(20, 2.), xv, np.full(5, 2.), candidates=[
                {"depth": 1, "learning_rate": .5, "trees": 1},
                {"depth": 1, "learning_rate": .5, "trees": 3}])
        self.assertEqual(parameters["trees"], 3)
        np.testing.assert_allclose(fit.predict(xv), 1.75)
        self.assertAlmostEqual(scores[-1]["validation_mse"], .0625)
        self.assertEqual(len(fit.estimators_), 3)

    def test_rf_keeps_declared_forest_size_and_bounded_threads(self):
        fit, parameters, _ = fit_candidates("RF", np.arange(20.)[:, None], np.full(20, .02),
                                           np.arange(4.)[:, None], np.full(4, .02), threads=1,
                                           candidates=[{"depth": 2, "features": 1, "trees": 3}])
        np.testing.assert_allclose(fit.predict(np.array([[500.]])), .02)
        self.assertEqual(fit.n_jobs, 1)
        self.assertEqual(len(fit.estimators_), parameters["trees"])
        self.assertTrue(all(c["trees"] == 300 for c in candidate_grid("RF")))


if __name__ == "__main__":
    unittest.main()
