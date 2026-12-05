"""Small, read-only source/Slurm checks; does not train or download research data."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.wrds_access import connect, inspect_source
from gkx.wrds_sources import SOURCES


def run_check(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        return {"ok": result.returncode == 0,
                "output": (result.stdout + result.stderr).strip()[:4000]}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"ok": False, "output": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", default="finm32800")
    parser.add_argument("--partition", default="caslake")
    args = parser.parse_args()
    output = ROOT / "_output/preflight"
    output.mkdir(parents=True, exist_ok=True)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.version.split()[0], "hostname": platform.node(),
              "project_directory": str(ROOT), "project_writable": os.access(ROOT, os.W_OK),
              "account": args.account, "partition": args.partition}
    if platform.system() == "Linux":
        report["slurm"] = run_check([
            "sbatch", "--test-only", "--account", args.account, "--partition", args.partition,
            "--time=00:05:00", "--mem=1G", "--cpus-per-task=1", "--wrap=true",
        ])
    sources = {}
    try:
        connection = connect()
        for name, source in SOURCES.items():
            try:
                sources[name] = inspect_source(connection, source)
            except Exception as error:
                connection.rollback()
                # No connection URI, password file, or query result is printed.
                sources[name] = {"table": source.table, "ok": False,
                                 "error_type": type(error).__name__, "error": str(error).strip()[:1000]}
            print(f"{name}: {'OK' if sources[name]['ok'] else 'NEEDS ATTENTION'}", flush=True)
        connection.close()
    except Exception as error:
        report["connection_error"] = {"type": type(error).__name__, "message": str(error).strip()[:1000]}
    report["sources"] = sources
    report["ready_for_raw_pull"] = len(sources) == len(SOURCES) and all(s["ok"] for s in sources.values())
    report["ready_for_compute"] = bool(report.get("slurm", {}).get("ok", False))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = output / f"midway_preflight_{stamp}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "sources"}
    summary["sources"] = {
        name: {key: value for key, value in source.items() if key != "column_types"}
        for name, source in sources.items()
    }
    print(json.dumps(summary, indent=2))
    print(f"Saved: {path}")
    return 0 if report["ready_for_raw_pull"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
