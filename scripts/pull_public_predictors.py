"""Fetch the public macro workbook and CPI, retaining content-hashed snapshots."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import uuid

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.public_predictors import fiscal_cpi, macro_sample, prepare_macro

URLS = {
    "goyal": "https://docs.google.com/spreadsheets/d/17mw_IpaiLFDrGnrPRQ2o1ugV5nJsZuD1/export?format=xlsx",
    "cpi": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-month", default="1950-01")
    parser.add_argument("--end-month", default="2024-12")
    args = parser.parse_args()
    output = ROOT / "_data/public"
    output.mkdir(parents=True, exist_ok=True)
    sources, files = {}, {}
    for name, url in URLS.items():
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        data = response.content
        if name == "goyal" and not data.startswith(b"PK"):
            raise ValueError("Goyal source is not an Excel workbook.")
        if name == "cpi" and b"CPIAUCNS" not in data[:500]:
            raise ValueError("CPI source is not the expected CSV.")
        sha = hashlib.sha256(data).hexdigest()
        path = output / f"{name}_{sha}.{'xlsx' if name == 'goyal' else 'csv'}"
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Public snapshot content changed: {path}")
        files[name] = path
        sources[name] = {"url": url, "sha256": sha, "file": path.name}
    macro = macro_sample(prepare_macro(pd.read_excel(files["goyal"], sheet_name="Monthly")),
                         args.start_month, args.end_month)
    cpi = fiscal_cpi(pd.read_csv(files["cpi"]))
    identity = json.dumps({"sources": sources, "start": args.start_month, "end": args.end_month,
                           "transform_version": 2}, sort_keys=True).encode()
    key = "prepared_" + hashlib.sha256(identity).hexdigest()[:20]
    for candidate in sorted(output.glob(key+"*")):
        metadata = candidate / "complete.json"
        if metadata.exists():
            previous = json.loads(metadata.read_text(encoding="utf-8"))
            hashes = previous.get("prepared_sha256", {})
            if set(hashes) != {"macro.parquet", "fiscal_cpi.parquet"}:
                raise ValueError(f"Incomplete prepared snapshot metadata: {candidate}")
            for name, sha in hashes.items():
                if hashlib.sha256((candidate/name).read_bytes()).hexdigest() != sha:
                    raise ValueError(f"Prepared public snapshot changed: {candidate/name}")
            print(f"Prepared public predictors already present and verified: {candidate}")
            return
    directory = output / key
    if directory.exists():
        directory = output / (key+"_attempt_"+uuid.uuid4().hex[:12])
    directory.mkdir()
    metadata = directory / "complete.json"
    # A failed earlier preparation is retained; exclusive writes prevent replacement.
    with (directory / "macro.parquet").open("xb") as stream:
        macro.to_parquet(stream, index=False)
    with (directory / "fiscal_cpi.parquet").open("xb") as stream:
        pd.DataFrame({"month": cpi.index.astype(str), "fiscal_cpi": cpi.values}).to_parquet(stream, index=False)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "sources": sources,
              "start_month": args.start_month, "end_month": args.end_month,
              "macro_rows": len(macro), "rfree_unit": "monthly decimal simple return",
              "prepared_sha256": {name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
                                  for name in ["macro.parquet", "fiscal_cpi.parquet"]},
              "deflator": "trailing 12 monthly CPI values ending in fiscal period month"}
    with metadata.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Prepared public predictors: {directory}")


if __name__ == "__main__":
    main()
