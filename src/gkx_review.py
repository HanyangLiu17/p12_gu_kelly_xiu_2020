"""Render a reviewed aggregate result without re-estimating historical models."""

import argparse
import json
from pathlib import Path

from gkx_reference import audit_release
from gkx_report import DATAFRAMES, FIGURES, TABLES, write_report
from gkx_site_publication import _public_summary, stage
from gkx_transaction_costs import run


def build_review(publication, destination, *, cost_bps="0,5,10,25,50", appendix=None):
    """Stage the fixed publication and regenerate cost exhibits and PDF.

    An existing destination can be reused for different fee grids if its
    replication inputs are unchanged. A new historical run uses a new folder.
    """
    source, destination = Path(publication), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("The publication snapshot must not be overwritten")
    audit = audit_release(source)
    manifest = json.loads((source / "run_summary.json").read_text(encoding="utf-8"))
    if not destination.exists():
        stage(source, destination, profile=manifest["profile"])
    else:
        existing = json.loads(
            (destination / "run_summary.json").read_text(encoding="utf-8")
        )
        if existing != _public_summary(manifest, manifest["profile"]):
            raise ValueError("Choose a new review output for changed replication data")
        files = {
            *(f"{key}.csv" for key in TABLES),
            *(file for file, *_ in DATAFRAMES.values()),
            *(f"{key}.png" for key in FIGURES),
        }
        for period in manifest["periods"]:
            for filename in files:
                if (source / period / filename).read_bytes() != (
                    destination / period / filename
                ).read_bytes():
                    raise ValueError(
                        "Reviewed replication exhibits changed; choose a new review output"
                    )
    run(
        destination / "transaction_costs",
        publication=source,
        cost_grid=[float(value) for value in cost_bps.split(",")],
    )
    write_report(destination, appendix=appendix)
    (destination / "validation_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publication", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cost-bps", default="0,5,10,25,50")
    args = parser.parse_args()
    build_review(args.publication, args.destination, cost_bps=args.cost_bps)
