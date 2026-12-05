"""Exercise streaming/checkpoint behavior with fixtures, without a WRDS connection.

Verification files are retained under ignored _output/verification; tests do not
delete files or use a temporary-directory cleanup hook.
"""

from datetime import date
from decimal import Decimal
from pathlib import Path
import sys
import unittest
import uuid

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.raw_extract import completed_receipt, extract_partition, query_spec
from gkx.wrds_sources import Source


class Cursor:
    def __init__(self, connection, streaming=False):
        self.connection = connection
        self.streaming = streaming
        self.position = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params=None):
        if self.streaming:
            self.connection.executions += 1
            self.connection.query = query
            self.connection.params = params

    def fetchmany(self, count):
        if self.connection.fail_after is not None and self.position >= self.connection.fail_after:
            raise RuntimeError("Interrupted source stream")
        rows = self.connection.rows[self.position:self.position + count]
        self.position += len(rows)
        return rows


class Connection:
    def __init__(self, rows, fail_after=None):
        self.rows = rows
        self.fail_after = fail_after
        self.executions = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self, name=None):
        return Cursor(self, streaming=name is not None)


class RawExtractTests(unittest.TestCase):
    source = Source("test.monthly", ("permno", "date", "ret"), "date")
    info = {"ok": True, "latest_date": "2016-12-30", "column_types": {
        "permno": "integer", "date": "date", "ret": "numeric"}}
    rows = [(1, date(1987, 1, 30), None), (2, date(1987, 1, 30), Decimal("0.1"))]

    def directory(self):
        return ROOT / "_output/verification" / ("raw_extract_" + uuid.uuid4().hex)

    def test_null_first_batch_does_not_define_column_as_null(self):
        directory = self.directory()
        connection = Connection(self.rows)
        result = extract_partition(connection, self.source, directory, 1987, 1, self.info)
        data = pq.ParquetFile(directory / result["file"]).read().to_pandas()
        self.assertTrue(pd.isna(data.ret.iloc[0]))
        self.assertAlmostEqual(data.ret.iloc[1], 0.1)
        self.assertEqual(result["rows"], 2)
        self.assertEqual(connection.params, (date(1987, 1, 1), date(1988, 1, 1)))
        again = extract_partition(connection, self.source, directory, 1987, 1, self.info)
        self.assertTrue(again["resumed"])
        self.assertEqual(connection.executions, 1)

    def test_failed_part_is_retained_but_never_resumed_as_complete(self):
        directory = self.directory()
        with self.assertRaisesRegex(RuntimeError, "Interrupted"):
            extract_partition(Connection(self.rows, fail_after=1), self.source,
                              directory, 1987, 1, self.info)
        fingerprint = query_spec(self.source, 1987)[2]
        self.assertIsNone(completed_receipt(directory, fingerprint))
        result = extract_partition(Connection(self.rows), self.source, directory, 1987, 1, self.info)
        self.assertFalse(result["resumed"])
        self.assertEqual(len(list(directory.glob("part_*.parquet"))), 2)
        self.assertEqual(completed_receipt(directory, fingerprint)["rows"], 2)

    def test_snapshot_cannot_be_mislabeled_as_yearly_data(self):
        source = Source("test.links", ("permno",))
        with self.assertRaises(ValueError):
            query_spec(source, 1987)
        query, params, _ = query_spec(source)
        self.assertEqual(params, ())
        self.assertEqual(query, "SELECT permno FROM test.links")


if __name__ == "__main__":
    unittest.main()
