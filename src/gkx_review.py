"""Render a reviewed aggregate result without re-estimating historical models."""

import argparse
import json
import shutil
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd
from openpyxl.xml.functions import tostring

from gkx_handoff_audit import audit as audit_handoff
from gkx_reference import TABLE_KEYS, audit_release
from gkx_release import V4_EPOCH, V4_REF, canonical_bytes, restore_handoff, write_stable_zip
from gkx_report import write_report
from gkx_site_publication import stage
from gkx_transaction_costs import run


def write_replication_workbook(publication, output):
    """Export the six released tables for each period, preserving keys and units."""
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        writer.book.properties.title = "GKX v4 historical replication and update"
        writer.book.properties.description = f"Ivonne Li, {V4_REF}"
        for period in ("original", "update"):
            for table, keys in TABLE_KEYS.items():
                data = pd.read_csv(
                    publication / period / f"{table}.csv",
                    dtype=dict.fromkeys(keys, str),
                    float_precision="round_trip",
                )
                name = f"{period}_{table}"
                data.to_excel(writer, sheet_name=name, index=False)
                sheet = writer.sheets[name]
                sheet.freeze_panes = "A2"
                sheet.auto_filter.ref = sheet.dimensions
                for header in sheet[1]:
                    width = max(len(header.value) + 2, 15)
                    sheet.column_dimensions[header.column_letter].width = width

    # Excel and ZIP otherwise record the wall clock on each build.
    stamp = datetime.fromtimestamp(V4_EPOCH, UTC).replace(tzinfo=None)
    properties = writer.book.properties
    properties.created = properties.modified = stamp
    with ZipFile(buffer) as archive:
        write_stable_zip(
            output,
            (
                (name, tostring(properties.to_tree()) if name == "docProps/core.xml" else archive.read(name))
                for name in archive.namelist()
            ),
        )


def build_review_tables(publication, destination, *, cost_bps="0,5,10,25,50"):
    """Restore and audit the v4 handoff and rebuild the graded tables without TeX."""
    source, destination = Path(publication).resolve(), Path(destination).resolve()
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError(
            "Choose a review output separate from the publication snapshot"
        )
    summary = destination / "run_summary.json"
    if summary.is_file() and json.loads(summary.read_bytes()) != json.loads(
        (source / "run_summary.json").read_bytes()
    ):
        raise ValueError("Choose a new review output for a different replication")
    destination.mkdir(parents=True, exist_ok=True)
    handoff = destination / "handoff"
    restore_handoff(source, handoff)
    portfolio_audit = audit_handoff(handoff, source, publication_ref=V4_REF)
    native_receipt = json.loads(
        (source / "transaction_cost_inputs/handoff_audit.json").read_bytes()
    )
    if any(native_receipt.get(key) != value for key, value in portfolio_audit.items()):
        raise ValueError(
            "Monthly reconstruction differs from the audited native v4 handoff"
        )
    audit = audit_release(source, handoff)
    with TemporaryDirectory(dir=destination) as temporary:
        staged = Path(temporary) / "exhibits"
        stage(source, staged, profile="appendix")
        for path in staged.rglob("*"):
            if path.is_file():
                target = destination / path.relative_to(staged)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.is_file() or canonical_bytes(target) != canonical_bytes(
                    path
                ):
                    shutil.copyfile(path, target)
        workbook = Path(temporary) / "replication_tables.xlsx"
        write_replication_workbook(source, workbook)
        workbook.replace(destination / workbook.name)
    run(
        destination / "transaction_costs",
        publication=source,
        reviewed_handoff=handoff,
        cost_grid=[float(value) for value in cost_bps.split(",")],
    )
    (destination / "validation_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    (destination / "handoff_audit.json").write_text(
        json.dumps(portfolio_audit, indent=2) + "\n", encoding="utf-8"
    )


def build_review(publication, destination, *, cost_bps="0,5,10,25,50", appendix=None):
    """Render a complete review PDF, optionally with the local research appendix."""
    build_review_tables(publication, destination, cost_bps=cost_bps)
    write_report(Path(destination), appendix=appendix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publication", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cost-bps", default="0,5,10,25,50")
    args = parser.parse_args()
    build_review(args.publication, args.destination, cost_bps=args.cost_bps)
