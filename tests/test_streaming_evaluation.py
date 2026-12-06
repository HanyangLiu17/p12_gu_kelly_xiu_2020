"""Pooled R2 is computed from sums, and missing periods cannot look complete."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.evaluation import table3
from gkx.fixed_portfolios import FixedPortfolioWeights
from gkx.streaming_evaluation import StreamingEvaluation
from test_fixed_portfolios import month


class StreamingEvaluationTests(unittest.TestCase):
    def test_streaming_sums_match_independent_pooled_calculation_and_dm_api(self):
        engine = StreamingEvaluation(FixedPortfolioWeights(month("1986-06")), models=["PLS", "PCR"], size_count=2)
        actual, forecast, tidy = [], [], []
        rng = np.random.default_rng(74)
        for period in pd.period_range("1987-01", periods=6, freq="M"):
            formation = month(str(period-1))
            formation["target_month"] = str(period)
            y = rng.normal(.01, .03, len(formation))
            formation["y_true"] = y
            pred = np.column_stack([y*.5, np.zeros(len(y))])
            engine.add_month(formation, pred)
            actual.extend(y)
            forecast.extend(pred[:, 0])
            for j, model in enumerate(["PLS", "PCR"]):
                tidy.append(formation[["permno", "target_month", "y_true"]].assign(model=model, y_pred=pred[:, j]))
        result = engine.tables("1987-01", "1987-06", nw_lags=1)
        one = result["table1"].set_index(["model", "sample"])
        y, p = np.asarray(actual), np.asarray(forecast)
        self.assertAlmostEqual(one.loc[("PLS", "All"), "r2"], 1-((y-p)@(y-p))/(y@y))
        self.assertAlmostEqual(one.loc[("PCR", "All"), "r2"], 0)
        independent = table3(pd.concat(tidy, ignore_index=True), nw_lags=1)
        pd.testing.assert_frame_equal(result["table3"], independent)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            engine.tables("1987-01", "1987-12", nw_lags=1)
