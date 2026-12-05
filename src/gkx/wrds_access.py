"""WRDS connection via libpq's saved password file; never serialize credentials."""

import os
from pathlib import Path
import re

import psycopg2

HOST = "wrds-pgdata.wharton.upenn.edu"


def saved_username():
    default = (
        Path(os.environ.get("APPDATA", "")) / "postgresql" / "pgpass.conf"
        if os.name == "nt" else Path.home() / ".pgpass"
    )
    password_file = Path(os.environ.get("PGPASSFILE", default))
    if not password_file.is_file():
        raise RuntimeError("No saved WRDS login. Run wrds.Connection() interactively first.")
    if os.name != "nt" and password_file.stat().st_mode & 0o077:
        raise RuntimeError("The WRDS password file must have owner-only permissions (chmod 600).")
    for line in password_file.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = re.split(r"(?<!\\):", line, maxsplit=4)
        if len(fields) == 5 and fields[0] == HOST and fields[1] in ("9737", "*"):
            return fields[3].replace(r"\:", ":").replace(r"\\", "\\")
    raise RuntimeError("No matching WRDS entry in the saved password file.")


def connect():
    # Enough time to approve a WRDS Duo push; authentication is performed by WRDS.
    connection = psycopg2.connect(
        host=HOST, port=9737, dbname="wrds",
        user=os.environ.get("WRDS_USERNAME") or saved_username(),
        connect_timeout=120, sslmode="require",
        application_name="finm32800_p12_raw_rebuild",
    )
    connection.set_session(readonly=True)
    return connection


def inspect_source(connection, source):
    """Check required fields, actual SELECT permission, and the latest source date."""
    schema, table = source.table.split(".")
    with connection, connection.cursor() as cursor:
        cursor.execute("SET LOCAL statement_timeout = '45s'")
        cursor.execute("""
            SELECT column_name, data_type FROM information_schema.columns
            WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position
        """, (schema, table))
        types = dict(cursor.fetchall())
        missing = sorted(set(source.columns).difference(types))
        if missing:
            return {"table": source.table, "ok": False, "missing_columns": missing}
        # Source/table/column identifiers are checked-in constants, never CLI SQL.
        cursor.execute(f"SELECT {source.columns[0]} FROM {source.table} LIMIT 1")
        has_rows = cursor.fetchone() is not None
        latest, earliest = None, None
        if source.date_column:
            cursor.execute(
                f"SELECT {source.date_column} FROM {source.table} "
                f"WHERE {source.date_column} IS NOT NULL "
                f"ORDER BY {source.date_column} DESC LIMIT 1"
            )
            result = cursor.fetchone()
            latest = str(result[0]) if result else None
            cursor.execute(
                f"SELECT {source.date_column} FROM {source.table} "
                f"WHERE {source.date_column} IS NOT NULL "
                f"ORDER BY {source.date_column} ASC LIMIT 1"
            )
            result = cursor.fetchone()
            earliest = str(result[0]) if result else None
        return {"table": source.table, "ok": has_rows, "latest_date": latest, "earliest_date": earliest,
                "column_types": {name: types[name] for name in source.columns}}
