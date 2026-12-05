"""Completed artifacts cannot be replaced; partial attempts are preserved."""

import json
from pathlib import Path
import sys
import unittest
import uuid

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.artifacts import ArtifactStore


class ArtifactTests(unittest.TestCase):
    def test_partial_attempt_is_not_a_completed_artifact_and_old_files_remain(self):
        store = ArtifactStore(ROOT / "_output/verification" / ("artifact_"+uuid.uuid4().hex), {"source": "fixture"})
        part = store.directory / "year/aborted.parquet"
        part.parent.mkdir()
        part.write_bytes(b"interrupted-fixture")
        (part.parent / "complete_broken.json").write_text('{"complete":', encoding="utf-8")
        self.assertIsNone(store.completed("year"))
        store.write("year", pd.DataFrame({"x": [1., 2.]}))
        self.assertEqual(store.read("year").x.tolist(), [1., 2.])
        self.assertEqual(part.read_bytes(), b"interrupted-fixture")
        with self.assertRaises(FileExistsError):
            store.write("year", pd.DataFrame({"x": [9.]}))

    def test_changed_artifact_is_rejected_even_if_its_receipt_still_exists(self):
        store = ArtifactStore(ROOT / "_output/verification" / ("artifact_"+uuid.uuid4().hex), {"source": "fixture"})
        record = store.write("year", pd.DataFrame({"x": [1.]}))
        with Path(record["path"]).open("ab") as stream:
            stream.write(b"changed-fixture")
        with self.assertRaisesRegex(ValueError, "modified"):
            store.read("year")
