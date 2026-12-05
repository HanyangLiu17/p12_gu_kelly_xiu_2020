"""The initial vocabulary is fixed; later labels/industries do not redefine it."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.characteristic_schema import CHARACTERISTICS, MACROS
from gkx.industry_design import DesignMatrix, initial_industry_codebook


class IndustryDesignTests(unittest.TestCase):
    def test_vocabulary_uses_target_dates_and_preserves_stocks_with_missing_future_labels(self):
        frame = pd.DataFrame({"target_month": ["1957-02", "1957-03", "1974-12", "1974-12", "1975-01", "1987-01"],
                              "sic2": [1, 2, 35, 0, 80, 99], "y_true": [0., np.nan, .1, .1, .1, .1]})
        result = initial_industry_codebook([frame], expected_count=2)
        self.assertEqual(result["codes"], [2, 35])
        self.assertEqual(result["training_formation_rows"], 3)
        self.assertEqual(result["training_unknown_industry_rows"], 1)
        self.assertFalse(result["label_availability_used_to_choose_codes"])
        with self.assertRaisesRegex(ValueError, "review before fitting"):
            initial_industry_codebook([frame], expected_count=74)

    def test_input_order_and_lazy_columns_match_manual_interactions(self):
        chars = np.arange(3*94, dtype="float32").reshape(3, 94)/100
        macros = np.arange(24, dtype="float32").reshape(3, 8)/10
        matrix = DesignMatrix(chars, macros, [35, 0, 99], [20, 35])
        expected = np.column_stack([chars, *[chars*macros[:, k:k+1] for k in range(8)], [[0, 1], [0, 0], [0, 0]]]).astype("float32")
        np.testing.assert_array_equal(matrix[:], expected)
        np.testing.assert_array_equal(matrix[[2, 0]], expected[[2, 0]])
        np.testing.assert_array_equal(matrix[1], expected[1])
        for j in [0, 93, 94, 187, 188, 845, 846, 847, -1]:
            np.testing.assert_array_equal(matrix[:, j], expected[:, j])
        self.assertEqual(matrix.feature_names[94], f"{CHARACTERISTICS[0]}__{MACROS[0]}")
        self.assertEqual(matrix.feature_names[-1], "sic2_35")

    def test_formal_dimensions_are_920_for_74_industries(self):
        matrix = DesignMatrix(np.zeros((1, 94)), np.zeros((1, 8)), [0], range(1, 75))
        self.assertEqual(matrix.shape, (1, 920))
        self.assertEqual(len(matrix.feature_names), 920)
