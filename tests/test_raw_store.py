"""A source reader must not mix old and expanded accounting query versions."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import uuid

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.raw_extract import query_spec
from gkx.raw_store import RawStore
from gkx.wrds_sources import SOURCES, Source


class RawStoreTests(unittest.TestCase):
    def test_only_current_query_is_read_when_both_versions_are_present(self):
        root = ROOT / "_output/verification" / ("raw_store_"+uuid.uuid4().hex)
        directory = root / "fixture/year=1986"
        directory.mkdir(parents=True)
        for label, source, data in [
            ("old", Source("fixture.table", ("permno", "value"), "date"), {"permno": [1], "value": [.1]}),
            ("new", Source("fixture.table", ("permno", "value", "extra"), "date"),
             {"permno": [1], "value": [.2], "extra": [5.]})]:
            path = directory / f"{label}.parquet"
            with path.open("xb") as stream:
                pq.write_table(pa.table(data), stream)
            receipt = {"complete": True, "file": path.name, "file_bytes": path.stat().st_size,
                       "rows": 1, "query_sha256": query_spec(source, 1986)[2]}
            with (directory / f"receipt_{label}.json").open("x") as stream:
                json.dump(receipt, stream)
        with patch.dict(SOURCES, {"fixture": source}):
            result = RawStore(root).read("fixture", 1986, 1986)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.value.iloc[0], .2)
        self.assertEqual(result.extra.iloc[0], 5.)


if __name__ == "__main__":
    unittest.main()
