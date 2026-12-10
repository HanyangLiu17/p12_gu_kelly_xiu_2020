"""Verify Ivonne's v4 publication and restore its portable aggregate handoff."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from gkx_cost_inputs import HANDOFF_FILES

V4_REF = "e5b1873fe26cdc06226003912b3afcdbb645f784"
V4_EPOCH = 1796912558  # Commit time of the reviewed publication, in UTC.


def write_stable_zip(destination, members):
    """Write named byte streams with fixed ZIP metadata for repeatable downloads."""
    with ZipFile(destination, "w") as archive:
        for name, data in members:
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)


def release_manifest(publication):
    """Read the exhibit fingerprints for the graded publication."""
    path = Path(publication) / "handoff/release.json"
    release = json.loads(path.read_text(encoding="utf-8"))
    if release["publication_ref"] != V4_REF:
        raise ValueError("Expected Ivonne's complete v4 aggregate release")
    return release


def canonical_bytes(path):
    """Match Git's LF representation of CSV/JSON and preserve binary image bytes."""
    raw = path.read_bytes()
    return raw.replace(b"\r\n", b"\n") if path.suffix in {".csv", ".json"} else raw


def verify_publication(publication, release):
    """Check every v4 exhibit, including fields without a published paper target."""
    if set(release["publication_sha256"]) != set(publication_files()):
        raise ValueError("Incomplete v4 publication inventory")
    for name, expected in release["publication_sha256"].items():
        if hashlib.sha256(canonical_bytes(publication / name)).hexdigest() != expected:
            raise ValueError(f"v4 publication checksum differs: {name}")


def publication_files():
    """List both periods' required report inputs without reading a machine-local path."""
    from gkx_report import DATAFRAMES, FIGURES, TABLES

    names = {f"{key}.csv" for key in TABLES}
    names.update(file for file, *_ in DATAFRAMES.values())
    names.update(f"{key}.png" for key in FIGURES)
    return [
        "run_summary.json",
        *(
            f"{period}/{name}"
            for period in ("original", "update")
            for name in sorted(names)
        ),
    ]


def restore_handoff(publication, destination):
    """Restore the nine v4 inputs from the portable ZIP using the audited file hashes."""
    release = release_manifest(publication)
    verify_publication(publication, release)
    pin = json.loads(
        (publication / "transaction_cost_inputs/manifest.json").read_bytes()
    )
    if pin["source_ref"] != V4_REF or set(pin["input_sha256"]) != set(HANDOFF_FILES):
        raise ValueError("Expected Henry's audited v4 handoff")
    with ZipFile(publication / "handoff/monthly_inputs.zip") as archive:
        if sorted(archive.namelist()) != sorted(HANDOFF_FILES):
            raise ValueError("The v4 handoff requires exactly nine input files")
        for name in HANDOFF_FILES:
            raw = archive.read(name)
            if hashlib.sha256(raw).hexdigest() != pin["input_sha256"][name]:
                raise ValueError(f"v4 handoff checksum differs: {name}")
            target = destination / name
            if not target.is_file() or target.read_bytes() != raw:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
    return pin
