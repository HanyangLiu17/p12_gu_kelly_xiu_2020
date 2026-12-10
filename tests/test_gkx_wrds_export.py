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


def test_resumable_export_recovers_from_connection_drop(tmp_path):
    """Yearly shards checkpoint to disk and automatically resume after a dropped link."""
    calls = []
    state = {"drops": 0, "reconnects": 0}

    class FakeOperationalError(ConnectionError):
        pass

    class Cursor:
        def __init__(self, fail_second):
            self.fail_second = fail_second

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def execute(self, sql, dates):
            calls.append(dates)
            if self.fail_second and dates[0].year == 2017 and state["drops"] == 0:
                state["drops"] += 1
                raise FakeOperationalError("SSL SYSCALL error: EOF detected")
            self.rows = [(1001, dates[0], 0.03)]

        def fetchmany(self, _):
            rows, self.rows = self.rows, []
            return rows

    class Connection:
        def __init__(self, fail_second):
            self.fail_second = fail_second

        def cursor(self, *, name):
            assert name.startswith("p12_")
            return Cursor(self.fail_second)

        def commit(self):
            pass

        def close(self):
            pass

    def reconnect():
        state["reconnects"] += 1
        return Connection(fail_second=False)

    pull = exporter.Pull(
        "SELECT ...", {"permno": pa.int64(), "date": pa.date32(), "ret": pa.float64()}
    )
    staging = tmp_path / ".staging"
    staging.mkdir()
    conn_box = [Connection(fail_second=True)]
    receipt = exporter._export_pull_resumable(
        conn_box,
        staging,
        "daily",
        pull,
        date(2016, 12, 1),
        date(2017, 2, 1),
        connect_fn=reconnect,
    )
    assert state["drops"] == 1
    assert state["reconnects"] == 1
    assert receipt["rows"] == 2
    assert len(calls) == 3  # 2016 ok, 2017 drop, 2017 retry ok (2016 not re-fetched)
    # Re-calling resumes immediately from completed table without querying again.
    receipt2 = exporter._export_pull_resumable(
        conn_box,
        staging,
        "daily",
        pull,
        date(2016, 12, 1),
        date(2017, 2, 1),
        connect_fn=reconnect,
    )
    assert receipt2["rows"] == 2
    assert len(calls) == 3


def test_interactive_login_prompts_only_for_missing_credentials(monkeypatch):
    """A passfile is tried first and a manually entered login is reused on reconnect."""
    from unittest.mock import Mock, call

    import psycopg2

    connection = Mock()
    driver = Mock(OperationalError=psycopg2.OperationalError)
    driver.connect.side_effect = [
        psycopg2.OperationalError("fe_sendauth: no password supplied"),
        connection,
        connection,
    ]
    monkeypatch.setattr(exporter.sys.stdin, "isatty", lambda: True)
    username = Mock(return_value="instructor")
    password = Mock(return_value="test-only")
    monkeypatch.setattr("builtins.input", username)
    monkeypatch.setattr(exporter.getpass, "getpass", password)
    connect = exporter.wrds_connector({}.get, driver)
    connect()
    connect()
    assert driver.connect.call_args_list[0].kwargs["user"] == "instructor"
    assert "password" not in driver.connect.call_args_list[0].kwargs
    assert [c.kwargs["password"] for c in driver.connect.call_args_list[1:]] == [
        "test-only"
    ] * 2
    assert username.call_count == password.call_count == 1
    assert connection.set_session.call_args_list == [
        call(readonly=True),
        call(readonly=True),
    ]


def test_batch_login_and_connection_errors_do_not_prompt(monkeypatch, tmp_path):
    from unittest.mock import Mock

    import psycopg2

    monkeypatch.setattr(exporter.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(
        exporter.getpass, "getpass", lambda *_: pytest.fail("unexpected prompt")
    )
    driver = Mock(OperationalError=psycopg2.OperationalError)
    with pytest.raises(SystemExit, match="WRDS_USERNAME"):
        exporter.wrds_connector({}.get, driver)
    options = {"WRDS_USERNAME": "teacher", "PGPASSFILE": str(tmp_path / "private")}
    connect = exporter.wrds_connector(options.get, driver)
    connect()
    assert driver.connect.call_args.kwargs["passfile"] == options["PGPASSFILE"]
    assert "password" not in driver.connect.call_args.kwargs
    driver.connect.side_effect = psycopg2.OperationalError("no password supplied")
    with pytest.raises(SystemExit, match="password file"):
        connect()
    driver.connect.side_effect = psycopg2.OperationalError("connection timed out")
    with pytest.raises(psycopg2.OperationalError, match="timed out"):
        connect()
    options["WRDS_PASSWORD"] = "configured-test-value"
    driver.connect.side_effect = None
    exporter.wrds_connector(options.get, driver)()
    assert driver.connect.call_args.kwargs["password"] == "configured-test-value"
