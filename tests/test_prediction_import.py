"""Real/synthetic lineage and the forecast calendar must agree before combining models."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx.prediction_import import from_jiarui_predictions


class PredictionImportTests(unittest.TestCase):
    def test_return_month_and_missing_label_are_preserved(self):
        source = pd.DataFrame({"permno": [1, 2], "date": ["1987-01-31"]*2,
                               "model": ["GBRT"]*2, "prediction": [.1, .2]})
        sample = pd.DataFrame({"permno": [1, 2], "target_month": ["1987-01"]*2,
                               "asof_month": ["1986-12"]*2, "y_true": [.05, np.nan]})
        manifest = {"data_kind": "wrds_rebuild", "panel_sha256": "shared-panel"}
        result = from_jiarui_predictions(source, sample, manifest, "shared-panel", ["GBRT+H"])
        self.assertTrue(result.model.eq("GBRT+H").all())
        self.assertTrue(result.target_month.eq("1987-01").all())
        self.assertTrue(pd.isna(result.y_true.iloc[1]))
        with self.assertRaisesRegex(ValueError, "signature"):
            from_jiarui_predictions(source, sample, manifest, "other-panel", ["GBRT+H"])
        with self.assertRaisesRegex(ValueError, "synthetic"):
            from_jiarui_predictions(source, sample, {**manifest, "data_kind": "synthetic"},
                                    "shared-panel", ["GBRT+H"])
        shifted = source.assign(date="1986-12-31")
        with self.assertRaisesRegex(ValueError, "different stock/return-month"):
            from_jiarui_predictions(shifted, sample, manifest, "shared-panel", ["GBRT+H"])


if __name__ == "__main__":
    unittest.main()
