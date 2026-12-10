"""Prepare local historical stock-months and preserve point-in-time evidence."""

import argparse
import hashlib
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from gkx_inputs import public_coverage
from gkx_panel import (
    ACCOUNT_DATES,
    CHARACTERISTICS,
    FREQUENCY,
    MACRO_PREDICTORS,
    check_keys,
    panel_features,
    prepare_panel,
)
from gkx_study import (
    FIRST_TEST,
    FIRST_VALIDATION,
    ORIGINAL_END,
    _calendar_counts,
    _read_snapshot,
)
from settings import config

logger = logging.getLogger(__name__)


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean_quarterly(frame):
    """Collapse identical rows and discard dates with two incompatible reports."""
    keys = ["gvkey", "datadate"]
    duplicates = frame.duplicated(keys, keep=False)
    shared = frame.loc[duplicates].drop_duplicates()
    conflicts = shared.duplicated(keys, keep=False)
    clean = pd.concat((frame.loc[~duplicates], shared.loc[~conflicts]))
    evidence = {
        "input_rows": len(frame),
        "exact_extra_rows": int(duplicates.sum() - len(shared)),
        "conflicting_keys_removed": int(
            shared.loc[conflicts, keys].drop_duplicates().shape[0]
        ),
        "conflicting_rows_removed_after_exact_deduplication": int(conflicts.sum()),
        "retained_rows": len(clean),
    }
    return clean, evidence


def _monthly_coverage(panel):
    """Count finite raw values by return month before ranking or imputation."""
    names = list(CHARACTERISTICS)
    present = pd.DataFrame(
        np.isfinite(panel[names].to_numpy(dtype=float, na_value=np.nan)),
        index=panel.index,
        columns=names,
    )
    grouped = present.groupby(panel.target_date)
    observed = grouped.sum().rename_axis(columns="characteristic")
    values = observed.stack().rename("observed").reset_index()
    values["stock_months"] = values.target_date.map(grouped.size())
    values["coverage"] = values.observed / values.stock_months
    values["frequency"] = values.characteristic.map(FREQUENCY)
    values["year"] = (values.target_date - pd.offsets.MonthEnd(1)).dt.year
    return values


def _check_prepared(panel, counts):
    """Check exposure timing, complete public data, and the return calendar."""
    check_keys(panel, ("permno", "date"), "historical formation panel")
    check_keys(panel, ("permno", "target_date"), "historical return panel")
    ordered = pd.MultiIndex.from_frame(panel[["target_date", "permno"]])
    if not ordered.is_monotonic_increasing:
        raise ValueError("Sort historical stock-months by return date and permno")
    if not panel.target_date.eq(panel.date + pd.offsets.MonthEnd(1)).all():
        raise ValueError("Historical return calendar must use exactly the next month")
    if not np.isfinite(panel[[*MACRO_PREDICTORS, "rf"]].to_numpy()).all():
        raise ValueError("Formation or return month missing a required public input")
    if counts.calendar_gap.any():
        gap = counts.loc[counts.calendar_gap, "target_date"].iloc[0]
        raise ValueError(f"Panel has no realized returns in {gap:%Y-%m}")
    evidence = {
        "formation_rows": len(panel),
        "realized_rows": int(panel.excess_return.count()),
        "unique_securities": panel.permno.nunique(),
        "realized_months": len(counts),
        "available_accounts": {},
    }
    for frequency, lag in (("annual", 6), ("quarterly", 4)):
        fiscal = panel[f"{frequency}_datadate"]
        public = panel[f"{frequency}_available_date"]
        minimum = (fiscal.dt.to_period("M") + lag).dt.to_timestamp("M")
        bad = fiscal.notna() & (
            public.isna() | public.lt(minimum) | public.gt(panel.date)
        )
        if bad.any() or (fiscal.isna() & public.notna()).any():
            raise ValueError(
                f"Inconsistent {frequency} accounting availability in panel"
            )
        evidence["available_accounts"][frequency] = int(fiscal.count())
    return evidence


def _write_ranked(panel, path, prefix, *, binary_mode="zero_one"):
    """Rank one return year in memory at a time and group the output by year."""
    coverages = []
    schema = None
    writer = None
    try:
        if prefix is not None:
            prior = pq.ParquetFile(prefix / "panel.parquet")
            schema = prior.schema_arrow
            sorting = pq.SortingColumn.from_ordering(schema, ("target_date", "permno"))
            writer = pq.ParquetWriter(
                path, schema, compression="zstd", sorting_columns=sorting
            )
            for batch in prior.iter_batches(batch_size=131_072):
                writer.write_batch(batch)
        for year, frame in panel.groupby(panel.target_date.dt.year, sort=True):
            logger.info("Ranking stock-months for %d", year)
            coverages.append(_monthly_coverage(frame))
            ranked = panel_features(frame, binary_mode=binary_mode)
            # Source numerics and raw sorts determine rank order and portfolio weights.
            # Keep their precision. The normalized characteristics are already float32.
            columns = [
                "date",
                "target_date",
                "permno",
                "ret",
                "rf",
                "excess_return",
                "market_cap",
                "exchcd",
                "sic2",
                "sp500",
                "ff_eligible",
                *ACCOUNT_DATES,
                *MACRO_PREDICTORS,
                "sort_bm",
                "sort_op",
                "sort_inv",
                "sort_mom",
                *CHARACTERISTICS,
            ]
            table = pa.Table.from_pandas(
                ranked.reindex(columns=columns), schema=schema, preserve_index=False
            )
            if writer is None:
                schema = table.schema
                sorting = pq.SortingColumn.from_ordering(
                    schema, ("target_date", "permno")
                )
                writer = pq.ParquetWriter(
                    path, schema, compression="zstd", sorting_columns=sorting
                )
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    if prefix is not None:
        coverages.insert(0, pd.read_parquet(prefix / "coverage.parquet"))
    return pd.concat(coverages, ignore_index=True)


def _prefix_months(
    prefix, source_manifest, source_manifest_sha256, public_manifest, start, end, code
):
    """Confirm that the exported extension and prepared baseline share sources."""
    baseline = json.loads((prefix / "manifest.json").read_text())
    expectation = baseline["committed_end_return"]
    if baseline["first_training_return"] != start or expectation != ORIGINAL_END:
        raise ValueError(
            "The prepared prefix must cover the original training and return months"
        )
    if pd.Period(end, "M") <= pd.Period(expectation, "M"):
        raise ValueError("The updated sample must end after the prepared prefix")
    if (
        baseline["preparation_code"] != code
        or baseline["public_sources"] != public_manifest
    ):
        raise ValueError(
            "Prepared prefix and update must use the same code and public inputs"
        )
    if _sha256(prefix / "panel.parquet") != baseline["panel_sha256"]:
        raise ValueError(
            "The prepared prefix has changed since its manifest was written"
        )
    for aux_name, key in (
        ("coverage.parquet", "coverage_sha256"),
        ("filter_counts.parquet", "filter_counts_sha256"),
    ):
        expected_aux = baseline.get(key)
        if expected_aux and _sha256(prefix / aux_name) != expected_aux:
            raise ValueError(
                f"The prepared prefix {aux_name} has changed since its manifest was written"
            )
    expected_source = baseline["snapshot_manifest_sha256"]
    if not expected_source or expected_source not in {
        source_manifest.get("base_export_manifest_sha256"),
        source_manifest_sha256,
    }:
        raise ValueError("Updated snapshot was not built from the original export")
    return str(pd.Period(expectation, "M") + 1), baseline


def prepare_study(
    output,
    *,
    snapshot,
    public,
    end=None,
    prefix=None,
    feature_jobs=1,
    binary_mode="zero_one",
):
    """Write a reusable ranked panel, raw coverage, counts, and provenance."""
    output, snapshot, public = Path(output), Path(snapshot), Path(public)
    prefix = Path(prefix) if prefix is not None else None
    if output.exists():
        raise FileExistsError(f"Prepared output already exists: {output}")
    if feature_jobs < 1:
        raise ValueError("Feature workers must be positive")
    start = config("START_DATE").strftime("%Y-%m")
    end = (
        config("END_DATE").strftime("%Y-%m")
        if end is None
        else str(pd.Period(end, "M"))
    )
    public_manifest = json.loads((public / "manifest.json").read_text())
    export_manifest = snapshot / "export_manifest.json"
    source_manifest = (
        json.loads(export_manifest.read_text()) if export_manifest.is_file() else {}
    )
    source_manifest_sha256 = (
        _sha256(export_manifest) if export_manifest.is_file() else None
    )
    code = {
        name: _sha256(Path(__file__).with_name(name))
        for name in (
            "gkx_prepare.py",
            "gkx_panel.py",
            "gkx_market_features.py",
            "gkx_accounting_features.py",
            "gkx_inputs.py",
            "gkx_study.py",
        )
    }
    first = start
    prior = None
    if prefix is not None:
        first, prior = _prefix_months(
            prefix,
            source_manifest,
            source_manifest_sha256,
            public_manifest,
            start,
            end,
            code,
        )
        if prior.get("binary_mode", "zero_one") != binary_mode:
            raise ValueError("Prepared prefix and update must share binary_mode")
    monthly = pd.read_parquet(public / "monthly.parquet")
    public_end = public_coverage(monthly, start, f"{FIRST_TEST}-01")
    if public_end.to_period("M") < pd.Period(end, "M"):
        raise ValueError(
            f"Requested END_DATE exceeds public coverage through {public_end:%Y-%m}"
        )

    logger.info("Reading and hashing the local WRDS snapshot")
    inputs, receipts = _read_snapshot(snapshot)
    stocks = inputs.pop("stocks")
    if pd.to_datetime(stocks.date).max().to_period("M") < pd.Period(end, "M"):
        raise ValueError(
            "Local monthly stock history does not reach the requested END_DATE"
        )
    inputs["quarterly"], dedup = clean_quarterly(inputs["quarterly"])
    inputs["cpi"] = pd.read_parquet(public / "cpi.parquet")
    logger.info(
        "Building formation observations for returns from %s through %s", first, end
    )
    identity = json.dumps(
        {name: receipts[name]["sha256"] for name in ("daily", "market", "stocks")}
        | {"market_code": code["gkx_market_features.py"]},
        sort_keys=True,
    )
    cache_key = hashlib.sha256(identity.encode()).hexdigest()
    feature_cache = output.parent / ".market_features" / cache_key
    panel = prepare_panel(
        stocks,
        monthly,
        start=first,
        end=end,
        feature_cache=feature_cache,
        feature_jobs=feature_jobs,
        **inputs,
    )
    del inputs
    counts = _calendar_counts(stocks, panel, first, end)
    del stocks
    timing = _check_prepared(panel, counts)
    if prefix is not None:
        counts = pd.concat(
            (pd.read_parquet(prefix / "filter_counts.parquet"), counts),
            ignore_index=True,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".gkx-prepared-", dir=output.parent
    ) as temp:
        staged = Path(temp) / "prepared"
        staged.mkdir()
        coverage = _write_ranked(
            panel, staged / "panel.parquet", prefix, binary_mode=binary_mode
        )
        coverage.to_parquet(staged / "coverage.parquet", index=False)
        counts.to_parquet(staged / "filter_counts.parquet", index=False)
        monthly.to_parquet(staged / "monthly.parquet", index=False)
        manifest = {
            "sample": "Historical sample",
            "first_training_return": start,
            "committed_end_return": end,
            "first_test": FIRST_TEST,
            "first_validation": FIRST_VALIDATION,
            "original_end": ORIGINAL_END,
            "binary_mode": binary_mode,
            "public_sources": public_manifest,
            "local_inputs": receipts,
            "snapshot_manifest": source_manifest,
            "snapshot_manifest_sha256": (
                _sha256(export_manifest) if export_manifest.is_file() else None
            ),
            "preparation_code": code,
            "panel_sha256": _sha256(staged / "panel.parquet"),
            "coverage_sha256": _sha256(staged / "coverage.parquet"),
            "filter_counts_sha256": _sha256(staged / "filter_counts.parquet"),
            "quarterly_duplicate_resolution": dedup,
            "timing_checks": {"first_return_checked": first, **timing},
        }
        if prior is not None:
            manifest["prepared_prefix"] = {
                "manifest_sha256": _sha256(prefix / "manifest.json"),
                "panel_sha256": prior["panel_sha256"],
                "committed_end_return": prior["committed_end_return"],
                "timing_checks": prior["timing_checks"],
            }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--end")
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--feature-jobs", type=int, default=1)
    parser.add_argument(
        "--binary-mode", choices=("rank_zero", "zero_one"), default="zero_one"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    prepare_study(
        args.output,
        snapshot=args.snapshot,
        public=args.public,
        end=args.end,
        prefix=args.prefix,
        feature_jobs=args.feature_jobs,
        binary_mode=args.binary_mode,
    )


if __name__ == "__main__":
    main()
