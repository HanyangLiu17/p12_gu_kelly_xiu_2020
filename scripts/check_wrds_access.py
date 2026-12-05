"""Check WRDS access and schema metadata without printing credentials or pulling data."""

import json
import os
from pathlib import Path
import re

import psycopg2


def saved_username():
    """Read only the username field; libpq reads the password from its usual file."""
    default = (
        Path(os.environ.get("APPDATA", "")) / "postgresql" / "pgpass.conf"
        if os.name == "nt" else Path.home() / ".pgpass"
    )
    password_file = Path(os.environ.get("PGPASSFILE", default))
    if not password_file.is_file():
        raise RuntimeError("No saved WRDS credential file; interactive setup is required.")
    for line in password_file.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = re.split(r"(?<!\\):", line, maxsplit=4)
        if len(fields) == 5 and fields[0] == "wrds-pgdata.wharton.upenn.edu":
            return fields[3]
    raise RuntimeError("No WRDS entry in the credential file.")


def main():
    """Query only connection status and table/column names, not licensed observations."""
    username = os.environ.get("WRDS_USERNAME") or saved_username()
    connection = psycopg2.connect(
        host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds", user=username,
        connect_timeout=12, sslmode="require", application_name="finm32800_p12_preflight",
    )
    connection.set_session(readonly=True, autocommit=True)
    with connection, connection.cursor() as cursor:
        cursor.execute("SET statement_timeout = '30s'")
        cursor.execute("SELECT 1")
        cursor.execute("""
            SELECT table_schema, table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_name IN (
              'msf', 'dsf', 'msenames', 'msf_v2', 'dsf_v2', 'stksecurityinfohist',
              'funda', 'fundq', 'ccmxpf_linktable', 'dsp500list', 'dsp500list_v2',
              'msi', 'mcti', 'erdport1', 'cpi')
            ORDER BY table_schema, table_name, ordinal_position
        """)
        columns = cursor.fetchall()
    connection.close()
    output = Path(__file__).resolve().parents[1] / "_output/preflight/wrds_inventory.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(columns, indent=2), encoding="utf-8")
    print(json.dumps({"connected": True, "tables": sorted({f"{r[0]}.{r[1]}" for r in columns}),
                      "metadata_path": str(output)}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (psycopg2.Error, RuntimeError) as error:
        print(json.dumps({"connected": False, "reason": str(error).strip()}))
        raise SystemExit(1)
