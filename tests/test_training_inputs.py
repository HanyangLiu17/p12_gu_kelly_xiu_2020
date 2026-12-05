"""Whole-cache fixture: chronological slices and explicit exclusion of labels."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.characteristic_schema import CHARACTERISTICS, MACROS
from gkx.training_inputs import build_supervised_inputs, date_slice


class TrainingInputTests(unittest.TestCase):
    def test_one_shared_design_keeps_missing_labels_out_of_training_without_mutating_panel(self):
        root = ROOT / "_output/verification" / ("training_inputs_"+uuid.uuid4().hex)
        root.mkdir(parents=True)
        report_path = root/"fixture_panel.json"
        report_path.write_text('{"origin":"fixture-only"}', encoding="utf-8")
        frame = pd.DataFrame({"permno": [1, 2, 1], "asof_month": ["1986-12", "1986-12", "1987-01"],
                              "target_month": ["1987-01", "1987-01", "1987-02"], "sic2": [1, 2, 99],
                              "y_true": [.1, np.nan, -.2], "market_equity_lag": [100., 200., 110.]})
        for name in CHARACTERISTICS:
            frame[name] = [0., 1., -.5]
        for name in MACROS:
            frame[f"macro_{name}"] = [.1, .1, .2]
        panel = SimpleNamespace(report_path=report_path, report={"labeled_stock_months": 2},
                                cache=SimpleNamespace(key="fixture"), codebook={"codes": list(range(1, 75))},
                                shards=lambda columns: iter([frame[columns]]))
        completed = build_supervised_inputs(panel, root/"shared", lambda _: None)
        metadata = json.loads(completed.read_text(encoding="utf-8"))
        design = np.load(completed.parent/metadata["matrix_file"], mmap_mode="r")
        index = pd.read_parquet(completed.parent/metadata["index_file"])
        self.assertEqual(design.shape, (2, 920))
        np.testing.assert_array_equal(design[:, 0], [0., -.5])
        self.assertEqual(design[1, -74:].sum(), 0)  # unseen industry 99
        self.assertEqual(index.y_true.tolist(), [.1, -.2])
        self.assertEqual(len(frame), 3)
        self.assertTrue(pd.isna(frame.y_true.iloc[1]))
        self.assertEqual(build_supervised_inputs(panel, root/"shared", lambda _: None), completed)
        subset = date_slice(index.target_month, "1987-02", "1987-02")
        np.testing.assert_array_equal(design[subset, 0], [-.5])
        with self.assertRaisesRegex(ValueError, "sorted"):
            date_slice(index.target_month.iloc[::-1], "1987-01", "1987-02")
