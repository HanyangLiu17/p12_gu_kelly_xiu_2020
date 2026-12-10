"""Create and verify a compact aggregate pin for the transaction-cost research.

Only monthly long-short portfolio statistics, published exhibit references,
source digests, and a completed handoff audit are included. The licensed raw
files and all individual security identifiers remain outside the repository.
"""

import argparse
import json
from pathlib import Path

from gkx_cost_inputs import (
    BASELINE_AUDIT,
    BASELINE_FILE,
    BASELINE_MANIFEST,
    _canonical_hash,
    baseline_from_run,
    load_cost_baseline,
)
from gkx_handoff_audit import audit

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_INPUT_DIR = "transaction_cost_inputs"


def create_baseline(handoff, publication, destination, *, source_ref, audit_receipt):
    """Create the public aggregate baseline from an already audited run.

    Independently rerun the original strict output audit, check the prior receipt
    against it, and retain source/archive/code digests. Audit against the
    publication reference; only the selected monthly output columns are written.
    The supplied receipt must not contain secrets, absolute paths, or raw inputs.
    """
    handoff, publication, destination = map(Path, (handoff, publication, destination))
    audit_receipt = Path(audit_receipt)
    audited = json.loads(audit_receipt.read_text(encoding="utf-8"))
    fresh = audit(handoff, publication, publication_ref=source_ref)
    # Git checkout CRLF changes only the published copy's byte digest. Other
    # comparisons use the fully reconstructed values and handoff byte hashes.
    for period, info in fresh["periods"].items():
        info["published_table8_sha256"] = _canonical_hash(
            publication / period / "table_08.csv"
        )
    normalized = json.loads(json.dumps(audited))
    for period, info in normalized["periods"].items():
        info["published_table8_sha256"] = _canonical_hash(
            publication / period / "table_08.csv"
        )
    if any(normalized.get(k) != v for k, v in fresh.items()):
        raise ValueError("Fresh handoff audit differs from the recorded source receipt")
    properties = ("archive_sha256", "pinned_code_sha256", "source_reference")
    if not all(k in audited for k in properties):
        raise ValueError("Missing previously verified archive/code provenance")
    receipt = {**fresh, **{k: audited[k] for k in properties}}
    frame, metadata = baseline_from_run(handoff, source_ref=source_ref)
    public = json.loads((publication / "run_summary.json").read_text(encoding="utf-8"))
    for key in ("sample", "profile", "periods", "committed_end_return"):
        if metadata[key] != public[key]:
            raise ValueError(f"Baseline and publication manifest differ: {key}")
    destination.mkdir(parents=True, exist_ok=True)
    output_paths = {
        name: destination / name
        for name in (BASELINE_FILE, BASELINE_MANIFEST, BASELINE_AUDIT)
    }
    # This intentionally cannot replace any existing source pin. Users choose
    # a new output directory when reviewing a new historical run.
    if any(path.exists() for path in output_paths.values()):
        raise FileExistsError("Choose an unused destination for the aggregate pin")
    with output_paths[BASELINE_FILE].open("x", encoding="utf-8", newline="") as sink:
        frame.to_csv(sink, index=False, lineterminator="\n")
    with output_paths[BASELINE_AUDIT].open("x", encoding="utf-8", newline="\n") as sink:
        json.dump(receipt, sink, indent=2, allow_nan=False)
        sink.write("\n")
    # Select only the public manifest fields, source digests, and analysis metadata.
    manifest = {
        "schema_version": 1,
        **{
            key: public[key]
            for key in ("sample", "profile", "periods", "committed_end_return")
        },
        "source_kind": "pinned_aggregate",
        "source_ref": str(source_ref),
        "fixture": False,
        "models": metadata["models"],
        "weightings": metadata["weightings"],
        "turnover_units": "one-way",
        "return_units": "decimal monthly excess-return fraction",
        "trading_units": "total purchases plus sales per reference capital dollar",
        "input_sha256": fresh["input_sha256"],
        "snapshot_sha256_lf": {
            name: _canonical_hash(output_paths[name])
            for name in (BASELINE_FILE, BASELINE_AUDIT)
        },
        "publication_sha256_lf": {
            str(Path(period, name).as_posix()): _canonical_hash(
                publication / period / name
            )
            for period in metadata["periods"]
            for name in (
                "table_01.csv",
                "table_07.csv",
                "table_08.csv",
                "table_costs.csv",
                "validation.csv",
            )
        },
    }
    with output_paths[BASELINE_MANIFEST].open(
        "x", encoding="utf-8", newline="\n"
    ) as sink:
        json.dump(manifest, sink, indent=2, allow_nan=False)
        sink.write("\n")
    verify_source(publication, destination)
    return manifest


def verify_source(publication, directory=None):
    """Verify immutable aggregate files and validate monthly portfolio identities."""
    publication = Path(publication)
    directory = (
        publication / PUBLISHED_INPUT_DIR if directory is None else Path(directory)
    )
    frame, metadata = load_cost_baseline(directory, publication=publication)
    return {
        "source_ref": metadata["source_ref"],
        "status": "passed",
        "rows": len(frame),
        "observed_turnover_rows": int(frame.full_turnover.count()),
        "common_months": frame.loc[frame.comparable]
        .groupby("period")
        .target_date.nunique()
        .to_dict(),
    }


def main():
    """Verify the public pin or build another reviewed aggregate input directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication", type=Path, default=ROOT / "publication/p12")
    parser.add_argument("--handoff", type=Path)
    parser.add_argument("--source-ref")
    parser.add_argument("--audit-receipt", type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.handoff:
        if not all((args.source_ref, args.audit_receipt, args.destination)):
            parser.error(
                "--handoff requires --source-ref, --audit-receipt and --destination"
            )
        create_baseline(
            args.handoff,
            args.publication,
            args.destination,
            source_ref=args.source_ref,
            audit_receipt=args.audit_receipt,
        )
    print(json.dumps(verify_source(args.publication, args.destination), indent=2))


if __name__ == "__main__":
    main()
