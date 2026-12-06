"""Financial evaluation checks with hand-computable outcomes and HAC cross-checks."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.evaluation import align_predictions, dm_test, oos_r2, table1, table3
from gkx.splits import annual_split, split_manifest, validate_information_timing
from gkx.portfolio_evaluation import aggregate_portfolio_predictions
from gkx.wrds_sources import SOURCES


class ForecastProtocolTests(unittest.TestCase):
    def test_raw_source_manifest_can_be_imported(self):
        self.assertEqual(SOURCES['monthly'].table, 'crsp.msf')
        self.assertEqual(SOURCES['links'].date_column, None)
        self.assertNotIn('rdq', SOURCES['annual'].columns)

    def test_original_and_next_windows(self):
        first, second = annual_split(1987), annual_split(1988)
        self.assertEqual(first.train_end, "1974-12")
        self.assertEqual(first.validation_start, "1975-01")
        self.assertEqual(second.train_end, "1975-12")
        self.assertEqual(second.validation_start, "1976-01")
        self.assertEqual(second.validation_end, "1987-12")
        self.assertEqual(len(split_manifest()), 30)

    def test_information_cannot_be_contemporaneous(self):
        rows = pd.DataFrame({"asof_month": ["1986-12"], "target_month": ["1987-01"]})
        validate_information_timing(rows)
        rows["asof_month"] = "1987-01"
        with self.assertRaises(ValueError):
            validate_information_timing(rows)

    def test_zero_baseline_not_demeaned(self):
        y = np.array([1.0, 2.0])
        self.assertEqual(oos_r2(y, [0.0, 0.0]), 0)
        self.assertEqual(oos_r2(y, y), 1)
        self.assertAlmostEqual(oos_r2(y, [1.0, 1.0]), 0.8)
        self.assertLess(oos_r2(y, [-5.0, -5.0]), 0)

    def test_missing_model_predictions_are_rejected(self):
        p = pd.DataFrame({"permno": [1, 2, 1], "target_month": ["1987-01"] * 3,
                          "model": ["a", "a", "b"], "y_true": [1.0, 2.0, 1.0],
                          "y_pred": [0.0, 0.0, 0.0]})
        with self.assertRaisesRegex(ValueError, "same evaluation sample"):
            align_predictions(p)

    def test_top_bottom_groups_are_formed_each_month(self):
        p = pd.DataFrame({"permno": [1, 2, 1, 2],
                          "target_month": ["1987-01"] * 2 + ["1987-02"] * 2,
                          "model": ["a"] * 4, "y_true": [1., 2., 1., 2.],
                          "y_pred": [1., 0., 0., 2.]})
        equity = p[["permno", "target_month"]].assign(market_equity_lag=[20., 10., 10., 20.])
        result = table1(p, equity, size_count=1).set_index("sample")
        self.assertEqual(result.loc["Top 1", "r2"], 1)
        self.assertEqual(result.loc["Bottom 1", "r2"], 0)

    def test_dm_matches_independent_hac_estimate(self):
        import statsmodels.api as sm
        differences = np.array([1., -0.5, 2., 0.1, -0.7, 1.4, 0.2, 1.1])
        result = dm_test(differences, nw_lags=2)
        regression = sm.OLS(differences, np.ones((len(differences), 1))).fit(
            cov_type="HAC", cov_kwds={"maxlags": 2, "use_correction": False})
        self.assertAlmostEqual(result["dm"], float(regression.tvalues[0]), places=10)
        self.assertGreater(result["dm"], 0)
        self.assertAlmostEqual(dm_test(-differences, 2)["dm"], -result["dm"])

    def test_size_cohorts_do_not_replace_a_missing_future_label_with_another_stock(self):
        predictions = pd.DataFrame({"permno": [1], "target_month": ["1987-01"], "model": ["a"],
                                     "y_true": [1.], "y_pred": [0.]})
        formation = pd.DataFrame({"permno": [1, 2], "target_month": ["1987-01"]*2,
                                  "market_equity_lag": [10., 20.]})
        result = table1(predictions, formation, size_count=1).set_index("sample")
        self.assertEqual(result.loc["Top 1", "n"], 0)
        self.assertTrue(np.isnan(result.loc["Top 1", "r2"]))
        self.assertEqual(result.loc["Bottom 1", "n"], 1)
        formation.loc[0, "market_equity_lag"] = np.nan
        result = table1(predictions, formation, size_count=1).set_index("sample")
        self.assertEqual(result.loc["All", "n"], 1)
        self.assertEqual(result.loc["Bottom 1", "n"], 0)

    def test_signed_portfolio_weights(self):
        predictions = pd.DataFrame({
            "permno": [1, 2], "target_month": ["1987-01"] * 2,
            "model": ["a"] * 2, "y_true": [0.1, -0.1], "y_pred": [0.05, 0.02]})
        weights = pd.DataFrame({
            "portfolio": ["spread"] * 2, "permno": [1, 2],
            "target_month": ["1987-01"] * 2, "weight": [1., -1.],
            "weights_asof_month": ["1986-12"] * 2})
        result = aggregate_portfolio_predictions(predictions, weights).iloc[0]
        self.assertAlmostEqual(result.y_true, 0.2)
        self.assertAlmostEqual(result.y_pred, 0.03)
        self.assertEqual(result.net_exposure, 0.)
        self.assertEqual(result.gross_exposure, 2.)
        weights.loc[1, "permno"] = 3
        with self.assertRaisesRegex(ValueError, "Missing stock predictions"):
            aggregate_portfolio_predictions(predictions, weights)

    def test_paper_dm_order_and_one_sided_multiple_comparison_threshold(self):
        from scipy.stats import norm
        months = pd.period_range("1987-01", periods=6, freq="M").astype(str)
        p = pd.DataFrame({"permno": [1] * 12, "target_month": list(months) * 2,
                          "model": ["PLS"] * 6 + ["PCR"] * 6,
                          "y_true": [0.] * 12,
                          "y_pred": list(np.sqrt([1., 2., 1.5, 4., 2., 0.5])) + [0.] * 6})
        result = table3(p, nw_lags=1).iloc[0]
        self.assertEqual(result.row_model, "PLS")
        self.assertEqual(result.column_model, "PCR")
        self.assertGreater(result.dm, 0)
        self.assertEqual(result.bonferroni_comparisons, 12)
        self.assertAlmostEqual(result.paper_p_bonferroni, min(1., 12 * norm.sf(result.dm)))
        self.assertAlmostEqual(norm.isf(.05 / 12), 2.638, places=3)

    def test_portfolio_weights_cannot_look_ahead(self):
        predictions = pd.DataFrame({
            "permno": [1], "target_month": ["1987-01"], "model": ["a"],
            "y_true": [0.1], "y_pred": [0.05]})
        weights = pd.DataFrame({
            "portfolio": ["index"], "permno": [1], "target_month": ["1987-01"],
            "weight": [1.], "weights_asof_month": ["1987-01"]})
        with self.assertRaisesRegex(ValueError, "known before"):
            aggregate_portfolio_predictions(predictions, weights)


if __name__ == "__main__":
    unittest.main()
