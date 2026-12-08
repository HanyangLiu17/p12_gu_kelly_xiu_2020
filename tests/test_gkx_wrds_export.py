"""Verify the explicit network gate and Parquet streaming with local fake rows."""

from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gkx_wrds_export as exporter


def test_cli_requires_explicit_connection(monkeypatch):
    """The default invocation exits before opening a database connection."""
    import sys

    import psycopg2

    monkeypatch.setattr(sys, "argv", ["gkx_wrds_export.py"])

    def unexpected_connection(*args, **kwargs):
        pytest.fail("WRDS login happened without --connect")

    monkeypatch.setattr(psycopg2, "connect", unexpected_connection)
    with pytest.raises(SystemExit) as exc:
        exporter.main()
    assert exc.value.code == 2


def test_streaming_writes_date_columns_and_reports_coverage(tmp_path):
    """Test two year-batched queries and typed, filterable Arrow output."""
    queries = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def execute(self, sql, dates):
            queries.append((sql, dates))
            self.rows = [(1001, dates[0], 0.02)]

        def fetchmany(self, _):
            rows, self.rows = self.rows, []
            return rows

    class Connection:
        def cursor(self, *, name):
            assert name.startswith("p12_")
            return Cursor()

    pull = exporter.Pull(
        "SELECT ...", {"permno": pa.int64(), "date": pa.date32(), "ret": pa.float64()}
    )
    path = tmp_path / "daily.parquet"
    receipts = exporter._write_pull(
        Connection(),
        path,
        pull,
        date(2016, 12, 1),
        date(2017, 2, 1),
    )
    assert queries == [
        (pull.sql, (date(2016, 12, 1), date(2017, 1, 1))),
        (pull.sql, (date(2017, 1, 1), date(2017, 2, 1))),
    ]
    assert receipts["rows"] == 2
    assert receipts["first_day"] == date(2016, 12, 1)
    assert receipts["last_day"] == date(2017, 1, 1)
    assert pq.read_schema(path).field("date").type == pa.date32()
    last_rows = pq.read_table(path, filters=[("date", ">=", date(2017, 1, 1))])
    assert last_rows.to_pylist() == [
        {"permno": 1001, "date": date(2017, 1, 1), "ret": 0.02}
    ]
