"""Audit the reviewed exhibits and compare a new independent appendix fit to them."""

import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from filelock import FileLock

from gkx_cost_inputs import _validate_forecasts
from gkx_diagnostics import validation
from gkx_site_publication import _public_summary

TABLE_KEYS = {
    "table_01": ["universe", "model"],
    "table_03": ["row_model", "column_model"],
    "table_04": ["variable"],
    "table_05": ["portfolio", "model"],
    "table_07": ["decile", "model"],
    "table_08": ["weighting", "model"],
}


def period_tables(folder):
    """Read the display tables with the same types as the historical assembler."""
    tables = {name: pd.read_csv(folder / f"{name}.csv") for name in TABLE_KEYS}
    tables["figure_05"] = pd.read_csv(folder / "figure_05_data.csv")
    return tables


def audit_release(root, handoff=None):
    """Re-evaluate the published comparisons and independently count calendar gaps."""
    root = Path(root)
    manifest = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
    summary = _public_summary(manifest, "appendix")
    result = {}
    for period, metadata in summary["periods"].items():
        folder = root / period
        tables = period_tables(folder)
        saved = pd.read_csv(folder / "validation.csv").set_index(
            "check", verify_integrity=True
        )
        counts_file = folder / "filter_counts.csv"
        if counts_file.is_file():
            counts = pd.read_csv(counts_file)
            calendar_source = "filter_counts.csv"
        else:
            name = f"{period}/forecast_counts.csv"
            if handoff is None:
                with ZipFile(root / "handoff/monthly_inputs.zip") as archive:
                    raw = archive.read(name)
            else:
                raw = (Path(handoff) / name).read_bytes()
            months = pd.period_range(
                metadata["first_return"], metadata["last_return"], freq="M"
            ).to_timestamp("M")
            forecasts = _validate_forecasts(
                raw, months, name, list(metadata["r2_oos_pct"])
            )
            observations = forecasts.groupby("target_date").realized.first()
            counts = observations.eq(0).to_frame("calendar_gap")
            calendar_source = "forecast_counts.csv"
        checks = validation(
            pd.read_csv(folder / "coverage_yearly.csv"),
            counts,
            tables,
            historical=True,
            original=period == "original",
        )
        computed = checks.set_index("check", verify_integrity=True).sort_index()
        try:
            pd.testing.assert_frame_equal(
                saved.sort_index(),
                computed,
                check_dtype=False,
                check_exact=False,
                rtol=1e-12,
                atol=1e-12,
            )
            scores = tables["table_01"].query("universe == 'all'").set_index("model")
            pd.testing.assert_series_equal(
                scores.r2_oos_pct.sort_index(),
                pd.Series(metadata["r2_oos_pct"]).sort_index(),
                check_names=False,
                rtol=1e-12,
                atol=1e-12,
            )
        except AssertionError as exc:
            raise ValueError(
                f"{period}: exhibits disagree with the saved validation or Table 1 summary"
            ) from exc
        statuses = computed.status.value_counts().to_dict()
        if statuses != metadata["validation"]:
            raise ValueError(
                f"{period}: validation totals disagree with the run summary"
            )
        result[period] = {
            "status_counts": statuses,
            "checks_recomputed_from_exhibits": len(computed) - 1,
            "calendar_source": calendar_source,
            "calendar_gaps": int(counts.calendar_gap.sum()),
            "checks_using_archived_observation": [],
        }
    return result


def comparison(publication, fitted, output):
    """Align every numeric field in the six tables for both evaluation periods."""
    reference = json.loads((publication / "run_summary.json").read_text())
    rerun = json.loads((fitted / "run_summary.json").read_text())
    for manifest in (reference, rerun):
        _public_summary(manifest, "appendix")
    if reference["committed_end_return"] != rerun["committed_end_return"]:
        raise ValueError("The refit and the reviewed sample have different cutoffs")
    frames = []
    for period in ("original", "update"):
        for table, keys in TABLE_KEYS.items():
            sides = []
            for source in (publication, fitted):
                values = pd.read_csv(
                    source / period / f"{table}.csv", dtype=dict.fromkeys(keys, str)
                )
                numeric = values.set_index(keys, verify_integrity=True).select_dtypes(
                    include="number"
                )
                cells = numeric.rename_axis(columns="metric").stack(future_stack=True)
                sides.append(cells)
            if not sides[0].index.sort_values().equals(sides[1].index.sort_values()):
                raise ValueError(
                    f"{period}/{table}: refit cells differ from the release schema"
                )
            delta = pd.concat(sides, axis=1, keys=["reviewed", "refit"]).reset_index()
            delta["difference"] = delta.refit - delta.reviewed
            delta["exhibit"] = table
            delta["period"] = period
            frames.append(delta)
    pd.concat(frames, ignore_index=True).to_csv(output, index=False)


def refit_reference(
    publication, output, snapshot, public, prepared, device, jobs, cost_bps
):
    """Fit Ivonne's fixed independent specification and rebuild its report and comparison."""
    from gkx_report import write_report, write_site
    from gkx_transaction_costs import run
    from gkx_unified_data import ROOT, prepared_source, save

    output = Path(output).resolve()
    if output.is_relative_to(
        publication.resolve()
    ) or publication.resolve().is_relative_to(output):
        raise ValueError("Choose a separate output for the independent refit")
    reference = json.loads((publication / "run_summary.json").read_text())
    cutoff = _public_summary(reference, "appendix")["committed_end_return"]
    audit_release(publication)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".refit.lock")):
        panel, meta, identity = prepared_source(
            output, snapshot, public, cutoff, False, existing=prepared
        )
        expected_panel = {
            "sample": "Historical sample",
            "first_training_return": "1957-03",
            "first_validation": 1975,
            "first_test": 1987,
            "original_end": "2016-12",
            "binary_mode": "zero_one",
        }
        for field, expected in expected_panel.items():
            if meta.get(field) != expected:
                raise ValueError(
                    f"Reference refit needs {field}={expected!r} in the prepared manifest."
                )
        if (output / "input.json").is_file():
            prior = json.loads((output / "input.json").read_text())
            if prior["panel_fingerprint"] != identity:
                raise ValueError(
                    "The panel vintage changed. Choose a new reference_output directory."
                )
        save(output / "input.json", {"panel_fingerprint": identity, "cutoff": cutoff})
        command = [
            sys.executable,
            "-u",
            str(ROOT / "src/gkx_training.py"),
            "--prepared",
            str(panel),
            "--output",
            str(output),
            "--profile",
            "appendix",
        ]
        env = dict(os.environ, GKX_NN_MACRO_SCALE="0")
        subprocess.run(
            [*command, "train", "--device", device, "--jobs", str(jobs)],
            env=env,
            check=True,
        )
        subprocess.run([*command, "assemble"], env=env, check=True)
        save(output / "validation_audit.json", audit_release(output))
        comparison(publication, output, output / "refit_vs_reviewed.csv")
        run(
            output / "transaction_costs",
            assembled=output,
            cost_grid=[float(x) for x in cost_bps.split(",")],
        )
        write_report(output)
        write_site(output, ROOT / "chartbook.toml", output / "site")
