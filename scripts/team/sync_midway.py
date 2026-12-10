"""Copy the frozen Midway campaign status and, optionally, its newest table archive."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
import tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
REMOTE = """import json, sys
from pathlib import Path
p = Path(sys.argv[1])
def read(name):
    return json.loads((p / name).read_text())
ledger = read("ledger.json")
ready = read("ready.json")
source = read("code/source.json")
tables = sorted((p.parent / "gkx-interim").glob("*/tables.zip"),
                key=lambda f: f.stat().st_mtime_ns, reverse=True)
print(json.dumps(dict(ledger=ledger,ready=ready,source=source,
    archives=[str(f) for f in tables])))
"""


def summarize(payload):
    ledger, ready, source = (payload[k] for k in ("ledger", "ready", "source"))
    tasks = ledger["tasks"]
    expected = {
        f"{year}/{model}"
        for year in range(ready["first_year"], ready["last_year"] + 1)
        for model in ready["models"]
    }
    if set(k for k in tasks if "/" in k) != expected:
        raise ValueError("Midway ledger and prepared years/models do not match")
    rows = {}
    for k in sorted(expected):
        task = tasks[k]
        attempt = (task.get("attempts") or [{}])[-1]
        rows[k] = {
            "state": task["state"],
            "job": attempt.get("job"),
            "reason": task.get("reason"),
        }
    return {
        "controller_state": ledger["status"],
        "controller_poll_utc": datetime.fromtimestamp(
            ledger["updated"], timezone.utc
        ).isoformat(),
        "source_commit": source["head"],
        "source_working_tree": source.get("working_tree"),
        "run_signature": ready["signature"],
        "train_end": ready["train_end"],
        "report_end": ready["report_end"],
        "model_year_counts": dict(Counter(v["state"] for v in rows.values())),
        "total_model_years": len(rows),
        "tasks": rows,
        "archives": payload["archives"],
    }


def login_settings(path):
    """Read the two optional OpenSSH settings, including in the standard-library-only CLI."""
    keys = ("MIDWAY_SSH", "MIDWAY_RUN")
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() in keys:
                value = value.strip()
                if len(value) > 1 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                values[key.strip()] = value
    return {k: os.environ.get(k, values.get(k, "")) for k in keys}


def campaign_path(host, cfg):
    """Resolve the SSH user locally, including User directives on VS Code aliases."""
    if "@" in host:
        user, _ = host.rsplit("@", 1)
        if user:
            return cfg["run"].format(base=cfg["base"].format(user=user))
    result = subprocess.run(["ssh", "-G", "--", host], capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(
            result.stderr.strip() or "OpenSSH could not resolve the destination"
        )
    for line in result.stdout.splitlines():
        key, _, value = line.partition(" ")
        if key.lower() == "user" and value.strip():
            base = cfg["base"].format(user=value.strip())
            return cfg["run"].format(base=base)
    raise ValueError("Set MIDWAY_RUN or pass --run with the full remote campaign path.")


def main():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["gkx"][
        "midway_console"
    ]
    local = login_settings(ROOT / ".env")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--host",
        default=local["MIDWAY_SSH"] or cfg["host"],
        help="OpenSSH destination or VS Code SSH alias",
    )
    p.add_argument(
        "--run",
        default=local["MIDWAY_RUN"],
        help="Frozen campaign directory on the cluster",
    )
    p.add_argument("--output", type=Path, default=ROOT / "_output" / "midway-sync")
    p.add_argument(
        "--tables",
        action="store_true",
        help="Also download the most recent completed tables.zip for the same campaign",
    )
    a = p.parse_args()
    if not a.run:
        a.run = campaign_path(a.host, cfg)
    result = subprocess.run(
        ["ssh", "--", a.host, "python3 - " + shlex.quote(a.run)],
        input=REMOTE,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise SystemExit(result.stderr.strip() or "OpenSSH could not read the campaign")
    state = summarize(json.loads(result.stdout))
    a.output.mkdir(parents=True, exist_ok=True)
    if a.tables:
        matched = False
        for remote in state["archives"]:
            with tempfile.TemporaryDirectory(dir=a.output) as tmp:
                path = Path(tmp) / "tables.zip"
                with path.open("wb") as dest:
                    subprocess.run(
                        ["ssh", "--", a.host, "cat -- " + shlex.quote(remote)],
                        stdout=dest,
                        check=True,
                    )
                with ZipFile(path) as z:
                    meta = json.loads(z.read("manifest.json"))
                    if meta["signature"] != state["run_signature"]:
                        continue
                    if z.testzip() is not None:
                        raise ValueError("Archive integrity check failed")
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                destination = a.output / ("tables-" + digest[:16] + ".zip")
                os.replace(path, destination)
                state["download"] = {
                    "file": destination.name,
                    "sha256": digest,
                    "exported_utc": meta["created_utc"],
                }
                matched = True
                break
        if not matched:
            print("No completed table archive matched the current campaign.")
    stamp = state["controller_poll_utc"].replace(":", "-")
    path = a.output / ("controller-" + stamp + ".json")
    with tempfile.NamedTemporaryFile(
        "w", dir=a.output, delete=False, encoding="utf-8"
    ) as f:
        json.dump(state, f, indent=2)
    os.replace(f.name, path)
    print(state["controller_poll_utc"], state["model_year_counts"])
    print(path)
    if state.get("download"):
        print(a.output / state["download"]["file"])


if __name__ == "__main__":
    main()
