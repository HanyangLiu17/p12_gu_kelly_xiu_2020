"""Frozen train scaling and the full OLS-3 forecast wrapper."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.annual_models import ScaleState, fit_annual_model
from gkx.characteristic_schema import CHARACTERISTICS


class AnnualModelsTests(unittest.TestCase):
    def test_training_scaler_leaves_industry_encoding_and_batch_inference_fixed(self):
        x = np.array([[1., 10., 0., 1.], [3., 20., 1., 0.], [5., 30., 0., 0.]], dtype="float32")
        state = ScaleState.fit(x, continuous=2)
        future = np.array([[11., 100., 0., 0.], [-3., 1., 1., 0.]], dtype="float32")
        transformed = state.transform(future)
        np.testing.assert_array_equal(transformed[:][:, 2:], future[:, 2:])
        np.testing.assert_array_equal(transformed[0], transformed[:][0])
        self.assertAlmostEqual(transformed[0][0], 4.)

    def test_ols_three_uses_only_prespecified_characteristics_and_keeps_intercept(self):
        rng = np.random.default_rng(32800)
        x = rng.uniform(-1, 1, (260, 920)).astype("float32")
        indices = [CHARACTERISTICS.index(name) for name in ["mvel1", "bm", "mom12m"]]
        y = .01+x[:, indices]@np.array([.03, -.02, .04])
        protocol = json.loads((ROOT/"config/estimation_protocol.json").read_text(encoding="utf-8"))
        fitted, log = fit_annual_model("OLS-3+H", x[:200], y[:200], x[200:], y[200:], protocol, seed=1)
        prediction = fitted.predict(x[200:])
        np.testing.assert_allclose(prediction, y[200:], atol=2e-6)
        changed = x[200:].copy()
        changed[:, 900] = 10000.
        np.testing.assert_array_equal(prediction, fitted.predict(changed))
        self.assertFalse(log["test_data_used_for_selection"])
        self.assertFalse(log["validation_refitted_into_training"])
