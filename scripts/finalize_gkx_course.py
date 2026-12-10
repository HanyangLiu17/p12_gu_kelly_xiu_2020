"""Verify a completed GKX course run and stage its aggregate publication locally."""

import argparse
import contextlib
import fcntl
import io
import json
import math
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gkx_diagnostics import verify_replication  # noqa: E402
from gkx_models import MODEL_NAMES  # noqa: E402
from gkx_report import (
    COST_TOUR_INPUTS,
    DATAFRAMES,
    FIGURES,
    TOUR_INPUTS,
    write_site,
)  # noqa: E402
from gkx_site_publication import stage  # noqa: E402

PERIODS = {"original": ("1987-01", "2016-12"), "update": ("2017-01", "2025-12")}
UNIVERSES = ("all", "top_1000", "bottom_1000")


def _required(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Expected a nonempty regular file at {path}")
    return path


def _validate_period(folder, period, info):
    first, last = PERIODS[period]
    months = pd.period_range(first, last, freq="M")
    if (info["first_return"], info["last_return"], info["forecast_months"]) != (
        first,
        last,
        len(months),
    ):
        raise ValueError(f"Incomplete return calendar in {folder}")
    for name in {file for file, *_ in DATAFRAMES.values()}:
        _required(folder / name)
    for chart in FIGURES:
        with _required(folder / f"{chart}.png").open("rb") as image:
            if image.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Invalid PNG for {chart} in {folder}")

    accuracy = pd.read_csv(folder / "table_01.csv").set_index(["universe", "model"])
    keys = pd.MultiIndex.from_product((UNIVERSES, MODEL_NAMES))
    if (
        not accuracy.index.is_unique
        or set(accuracy.index) != set(keys)
        or not accuracy.months.eq(len(months)).all()
        or not accuracy.stock_months.gt(0).all()
        or not accuracy.r2_oos_pct.map(math.isfinite).all()
    ):
        raise ValueError(f"Incomplete Table 1 scores in {folder}")
    scores = accuracy.loc["all", "r2_oos_pct"].to_dict()
    if set(info["r2_oos_pct"]) != set(scores) or any(
        not math.isclose(info["r2_oos_pct"][name], score, rel_tol=1e-12, abs_tol=1e-12)
        for name, score in scores.items()
    ):
        raise ValueError(f"Table 1 differs from the run summary in {folder}")

    counts = pd.read_csv(
        _required(folder / "forecast_counts.csv"), parse_dates=["target_date"]
    )
    expected = pd.MultiIndex.from_product((months.to_timestamp("M"), MODEL_NAMES))
    observed = counts.set_index(["target_date", "model"]).index
    if (
        not observed.is_unique
        or set(observed) != set(expected)
        or not counts.eligible.gt(0).all()
        or not counts.forecast_rows.eq(counts.eligible).all()
        or not counts.finite_forecasts.eq(counts.eligible).all()
        or not counts.realized_returns.eq(counts.realized).all()
    ):
        raise ValueError(f"Incomplete model-month forecasts in {folder}")

    validation = folder / "validation.csv"
    results = pd.read_csv(validation).status.value_counts().to_dict()
    if results != info["validation"] or not set(results) <= {
        "pass",
        "missing",
        "outside tolerance",
    }:
        raise ValueError(f"Validation counts differ from the run summary in {folder}")
    with contextlib.redirect_stdout(io.StringIO()) as log:
        passed = verify_replication(validation, update=period == "update")
    acceptance = _required(folder / "acceptance.log")
    # The same validation function produced this log in the training runner.
    if acceptance.read_text().split() != log.getvalue().split():
        raise ValueError(f"Validation log differs from the checks in {folder}")
    print(f"{folder}: {results}", flush=True)
    return accuracy.r2_oos_pct.sort_index(), passed


def _validate_site(site, source, manifest):
    _required(site / "index.html")
    _required(site / "llms.txt")
    if json.loads(_required(site / "run_summary.json").read_text()) != manifest:
        raise ValueError(f"ChartBook summary differs from the result summary in {site}")
    pdf = _required(source / "report.pdf").read_bytes()
    if (
        not pdf.startswith(b"%PDF-")
        or not pdf.rstrip().endswith(b"%%EOF")
        or pdf != _required(site / "report.pdf").read_bytes()
    ):
        raise ValueError(f"Missing or mismatched PDF report in {site}")
    unified = (source / "transaction_costs" / "extension_section.tex").is_file()
    inputs = tuple(n for n in TOUR_INPUTS if not unified or n != "table_costs.csv")
    for period in manifest["periods"]:
        _required(site / period / "index.html")
        _required(site / period / "cb" / "charts.html")
        archive = _required(site / period / "data_tour.zip")
        with ZipFile(archive) as bundle:
            if (
                sorted(bundle.namelist()) != sorted(["data_tour.ipynb", *inputs])
                or bundle.testzip() is not None
            ):
                raise ValueError(f"Damaged or unexpected notebook archive at {archive}")
            notebook = nbformat.reads(bundle.read("data_tour.ipynb"), as_version=4)
            nbformat.validate(notebook)
            if not any(
                cell.cell_type == "code" and cell.outputs for cell in notebook.cells
            ):
                raise ValueError(f"Missing executed results in {archive}")
            image_outputs = sum(
                1
                for cell in notebook.cells
                if cell.cell_type == "code"
                for out in cell.outputs
                if "data" in out and "image/png" in out["data"]
            )
            if image_outputs < 2:
                raise ValueError(
                    f"Expected at least 2 rendered inline plots in {archive}, found {image_outputs}"
                )
            for name in inputs:
                if bundle.read(name) != (source / period / name).read_bytes():
                    raise ValueError(f"Stale {name} in {archive}")
    if unified:
        _required(site / "transaction_costs" / "index.html")
        with ZipFile(_required(site / "transaction_costs" / "cost_tour.zip")) as bundle:
            if (
                sorted(bundle.namelist())
                != sorted(["cost_tour.ipynb", *COST_TOUR_INPUTS])
                or bundle.testzip() is not None
            ):
                raise ValueError("Damaged extension notebook archive")
            for name in COST_TOUR_INPUTS:
                if (
                    bundle.read(name)
                    != (source / "transaction_costs" / name).read_bytes()
                ):
                    raise ValueError(f"Stale extension input {name}")


def _validate_run(source, periods):
    manifest = json.loads(_required(source / "run_summary.json").read_text())
    endpoint = PERIODS[periods[-1]][1]
    if (
        manifest.get("profile") not in {"course", "appendix"}
        or manifest.get("sample") != "Historical sample"
        or manifest.get("committed_end_return") != endpoint
        or set(manifest.get("periods", {})) != set(periods)
    ):
        raise ValueError(
            f"Expected a complete historical course/appendix run through {endpoint} at {source}"
        )
    evidence = {
        period: _validate_period(source / period, period, manifest["periods"][period])
        for period in periods
    }
    _validate_site(source / "site", source, manifest)
    return evidence


def _install(outputs):
    """Replace generated directories together, restoring them on an exception."""
    with contextlib.ExitStack() as rollback:
        for staged, target in outputs:
            if target.exists():
                backup = staged.parent / "previous"
                target.rename(backup)
                rollback.callback(backup.rename, target)
            staged.rename(target)
            rollback.callback(target.rename, staged)
        rollback.pop_all()


def finalize(original, updated, publication, docs, *, allow_unaccepted=False):
    """Validate completed results and refresh the two built directories."""
    if (publication / "transaction_cost_inputs" / "manifest.json").is_file():
        raise ValueError(
            "The reviewed publication pin is immutable; choose new staging destinations"
        )
    original_scores, original_passed = _validate_run(original, ("original",))[
        "original"
    ]
    combined = _validate_run(updated, ("original", "update"))
    combined_scores, combined_passed = combined["original"]
    if not original_scores.equals(combined_scores):
        raise ValueError(
            "Original Table 1 scores differ between the two course results"
        )
    all_passed = original_passed and combined_passed and combined["update"][1]
    if not all_passed and not allow_unaccepted:
        raise ValueError(
            "Refusing to install unaccepted run without --allow-unaccepted"
        )

    if publication.is_symlink() or docs.is_symlink():
        raise ValueError("Publication and docs destinations must be direct paths")
    publication, docs = publication.resolve(), docs.resolve()
    paths = (original.resolve(), updated.resolve(), publication, docs)
    for index, left in enumerate(paths):
        for right in paths[index + 1 :]:
            if left.is_relative_to(right) or right.is_relative_to(left):
                raise ValueError(
                    f"Input and output directories overlap at {left} and {right}"
                )

    with contextlib.ExitStack() as resources:
        for parent in sorted({publication.parent, docs.parent}):
            parent.mkdir(parents=True, exist_ok=True)
            lock = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
            resources.callback(os.close, lock)
            fcntl.flock(lock, fcntl.LOCK_EX)
        staged_paths = []
        for destination in (publication, docs):
            if destination.exists() and (
                not destination.is_dir()
                or (
                    any(destination.iterdir())
                    and not (destination / "run_summary.json").is_file()
                )
            ):
                raise ValueError(
                    f"Refusing to replace unrelated files at {destination}"
                )
            workspace = resources.enter_context(
                TemporaryDirectory(dir=destination.parent)
            )
            staged_paths.append(Path(workspace) / destination.name)
        staged_publication, staged_docs = staged_paths
        profile = json.loads((updated / "run_summary.json").read_text())["profile"]
        stage(updated, staged_publication, profile=profile)
        # Derived outputs support staged review; a replacement public snapshot
        # still requires independent handoff pinning.
        ext = updated / "transaction_costs"
        if (ext / "extension_section.tex").is_file():
            from gkx_transaction_costs import OUTPUT_FILES

            dest = staged_publication / "transaction_costs"
            dest.mkdir()
            for name in OUTPUT_FILES:
                shutil.copyfile(ext / name, dest / name)
        # Rebuild the public catalog from the sanitized aggregate package.
        staged_pdf = staged_publication / "report.pdf"
        shutil.copyfile(updated / "report.pdf", staged_pdf)
        write_site(staged_publication, ROOT / "chartbook.toml", staged_docs)
        public_summary = json.loads(
            (staged_publication / "run_summary.json").read_text()
        )
        _validate_site(staged_docs, staged_publication, public_summary)
        staged_pdf.unlink()
        _install(((staged_publication, publication), (staged_docs, docs)))
    print(f"Staged {publication} and refreshed {docs}", flush=True)
    return original_passed and combined_passed and combined["update"][1]


def main():
    """Stage the complete two-period historical study using local output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("updated", type=Path)
    parser.add_argument(
        "--publication", type=Path, default=ROOT / "_output/course-candidate/publication"
    )
    parser.add_argument("--docs", type=Path, default=ROOT / "_output/course-candidate/site")
    parser.add_argument(
        "--allow-unaccepted",
        action="store_true",
        help="stage preview outputs even when historical tolerances fail",
    )
    args = parser.parse_args()
    try:
        passed = finalize(
            args.original,
            args.updated,
            args.publication,
            args.docs,
            allow_unaccepted=args.allow_unaccepted,
        )
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        parser.exit(1, f"Finalization failed: {exc}\n")
    if not passed:
        print(
            "Numerical replication acceptance has unresolved differences.",
            file=sys.stderr,
        )
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
