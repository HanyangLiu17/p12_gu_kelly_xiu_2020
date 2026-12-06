"""Formal loader rejects a different panel and changed shared inputs."""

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
from gkx.artifacts import file_sha256
from gkx.model_runs import load_supervised_inputs


class ModelRunInputTests(unittest.TestCase):
    def test_shared_loader_requires_exact_panel_and_unchanged_files(self):
        directory = ROOT / "_output/verification" / ("model_loader_fixture_"+uuid.uuid4().hex)
        directory.mkdir(parents=True)
        matrix, index = directory/"fixture.npy", directory/"fixture.parquet"
        with matrix.open("xb") as stream:
            np.save(stream, np.zeros((2, 920), dtype="float32"))
        with index.open("xb") as stream:
            pd.DataFrame({"permno": [1, 2], "target_month": ["1987-01"]*2, "y_true": [.1, -.1]}).to_parquet(stream, index=False)
        metadata = {"complete": True, "identity": {"panel_identity": "fixture_only"},
                    "matrix_file": matrix.name, "index_file": index.name,
                    "files_sha256": {path.name: file_sha256(path) for path in [matrix, index]}}
        path = directory/"fixture.json"
        path.write_text(json.dumps(metadata), encoding="utf-8")
        panel = SimpleNamespace(cache=SimpleNamespace(key="different_fixture"), report={"labeled_stock_months": 2})
        with self.assertRaisesRegex(ValueError, "exact panel"):
            load_supervised_inputs(path, panel)
        panel.cache.key = "fixture_only"
        _, design, observations = load_supervised_inputs(path, panel)
        self.assertEqual(design.shape, (2, 920))
        self.assertEqual(observations.y_true.tolist(), [.1, -.1])
        with index.open("ab") as stream:
            stream.write(b"changed-fixture")
        with self.assertRaisesRegex(ValueError, "changed"):
            load_supervised_inputs(path, panel)
