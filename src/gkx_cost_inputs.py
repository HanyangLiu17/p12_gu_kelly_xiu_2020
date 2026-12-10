"""Validate the nine aggregate files handed off by the GKX replication team.

This adapter reads monthly portfolio data only. It verifies the return calendar,
forecast counts and Table 8 aggregates before constructing the cost-analysis
panel. No stock-level data or model fitting is needed.
"""

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# The four-model constant is retained for legacy synthetic fixtures and
# compatibility. The unified research always uses all twelve portfolio models.
MODELS = ("OLS-3", "ENet", "NN3", "NN4")
PORTFOLIO_MODELS = (
    "OLS-3",
    "PLS",
    "PCR",
    "ENet",
    "GLM",
    "RF",
    "GBRT",
    "NN1",
    "NN2",
    "NN3",
    "NN4",
    "NN5",
)
BASELINE_FILE = "monthly_portfolios.csv"
BASELINE_MANIFEST = "manifest.json"
BASELINE_AUDIT = "handoff_audit.json"
BASELINE_FIELDS = (
    "period",
    "target_date",
    "model",
    "weighting",
    "gross_return",
    "weight_coverage",
    "min_leg_weight_coverage",
    "n_stocks",
    "n_stocks_observed",
    "flat_signal",
    "reported_turnover",
    "full_turnover",
    "lagged_weight_coverage",
    "turnover_record_present",
    "forecast_rows",
    "finite_forecasts",
    "realized_returns",
    "eligible",
    "realized",
    "traded_fraction",
    "paired",
    "comparable",
)
WEIGHTINGS = ("VW", "EW")
PERIODS = {"original": ("1987-01", "2016-12"), "update": ("2017-01", "2025-12")}
PERIOD_FILES = (
    "portfolio_monthly.csv",
    "turnover_monthly.csv",
    "forecast_counts.csv",
    "table_08.csv",
)
HANDOFF_FILES = ("run_summary.json",) + tuple(
    f"{period}/{name}" for period in PERIODS for name in PERIOD_FILES
)
TURNOVER_MULTIPLIER = {"one-way": 2.0, "buys-plus-sells": 1.0}
TABLE8_TOLERANCE_PP = 1e-8  # Percentage points; fixed before receiving data.
MIN_LEG_COVERAGE = 0.95
SYNTHETIC_SAMPLE = "Synthetic monthly-cost fixture"
KEYS = ["target_date", "model", "weighting"]
FORECAST_FIELDS = [
    "forecast_rows",
    "finite_forecasts",
    "realized_returns",
    "eligible",
    "realized",
]


@dataclass
class Handoff:
    """Validated decimal monthly returns, reconciliation and source receipts."""

    monthly: pd.DataFrame
    reconciliation: pd.DataFrame
    metadata: dict


def _read_csv(raw, fields, label):
    frame = pd.read_csv(io.BytesIO(raw))
    missing = set(fields) - set(frame.columns)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")
    return frame[list(fields)].copy()


def _numbers(frame, fields, label, *, allow_missing=False, integers=False):
    for field in fields:
        value = pd.to_numeric(frame[field], errors="raise")
        if np.isinf(value).any() or (not allow_missing and value.isna().any()):
            raise ValueError(f"{label}: invalid numeric values in {field}")
        if integers and ((value < 0) | (value % 1 != 0)).any():
            raise ValueError(f"{label}: expected nonnegative integer counts in {field}")
        frame[field] = value.astype("int64" if integers else "float64")


def _dates(frame, calendar, label):
    dates = pd.to_datetime(frame["target_date"], errors="raise")
    if dates.isna().any() or not dates.isin(calendar).all():
        raise ValueError(f"{label}: dates outside the declared month-end calendar")
    frame["target_date"] = dates


def _selected(frame, keys, label, models=MODELS):
    frame = frame[frame.model.isin(models)].copy()
    if "weighting" in keys:
        frame = frame[frame.weighting.isin(WEIGHTINGS)].copy()
    if frame[keys].isna().any(axis=None) or frame.duplicated(keys).any():
        raise ValueError(f"{label}: duplicate or missing selected keys {keys}")
    return frame.set_index(keys)


def _require_grid(frame, expected, label):
    missing = expected.difference(frame.index)
    extra = frame.index.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(
            f"{label}: missing {len(missing)} expected keys and {len(extra)} extra; "
            f"examples: {missing[:3].tolist()}"
        )
    return frame.reindex(expected)


def _calendar(manifest, name, fixture, *, pinned=True):
    period = manifest["periods"][name]
    first, last = period["first_return"], period["last_return"]
    if pinned and not fixture and (first, last) != PERIODS[name]:
        raise ValueError(f"{name}: expected the committed period {PERIODS[name]}")
    calendar = pd.period_range(first, last, freq="M").to_timestamp("M")
    if not len(calendar) or period["forecast_months"] != len(calendar):
        raise ValueError(f"{name}: manifest forecast month count disagrees with dates")
    return calendar


def _validate_forecasts(raw, calendar, label, models=MODELS):
    keys = ["target_date", "model"]
    counts = _read_csv(raw, keys + FORECAST_FIELDS, label)
    _dates(counts, calendar, label)
    counts = _selected(counts, keys, label, models)
    index = pd.MultiIndex.from_product([calendar, models], names=keys)
    counts = _require_grid(counts, index, label)
    _numbers(counts, FORECAST_FIELDS, label, integers=True)
    if (
        not counts.eligible.gt(0).all()
        or not counts.forecast_rows.eq(counts.eligible).all()
        or not counts.finite_forecasts.eq(counts.eligible).all()
        or not counts.realized_returns.eq(counts.realized).all()
        or not counts.realized.le(counts.eligible).all()
        or counts.groupby(level="target_date")[["eligible", "realized"]]
        .nunique()
        .gt(1)
        .any(axis=None)
    ):
        raise ValueError(f"{label}: incomplete or inconsistent forecast coverage")
    return counts.reset_index()


def _coverage(frame, fields, label):
    _numbers(frame, fields, label, allow_missing=True)
    for field in fields:
        observed = frame[field].dropna()
        if not observed.between(-1e-12, 1 + 1e-12).all():
            raise ValueError(f"{label}: {field} is not a coverage fraction")


def _reconcile_table8(monthly, raw, period, models=MODELS):
    """Reproduce upstream means on their separate native observation sets."""
    fields = ["mean_ret_pct", "turnover_pct", "months", "turnover_months"]
    if "full_turnover_pct" in pd.read_csv(io.BytesIO(raw), nrows=0).columns:
        fields.append("full_turnover_pct")
    reference = _read_csv(raw, KEYS[1:] + fields, f"{period}/table_08.csv")
    reference = _selected(reference, KEYS[1:], f"{period}/table_08.csv", models)
    pairs = pd.MultiIndex.from_product([models, WEIGHTINGS], names=KEYS[1:])
    reference = _require_grid(reference, pairs, f"{period}/table_08.csv")
    means = [field for field in fields if field.endswith("_pct")]
    _numbers(reference, means, period, allow_missing=True)
    _numbers(reference, ["months", "turnover_months"], period, integers=True)
    rows = []
    for pair, group in monthly.groupby(KEYS[1:], sort=False):
        expected = reference.loc[pair]
        checks = {
            "mean_ret_pct": 100 * group.gross_return.mean(),
            "turnover_pct": 100 * group.reported_turnover.mean(),
            "months": int(group.gross_return.count()),
            "turnover_months": int(group.reported_turnover.count()),
        }
        if "full_turnover_pct" in fields:
            checks["full_turnover_pct"] = 100 * group.traded_fraction.mean()
        for field, value in checks.items():
            tolerance = TABLE8_TOLERANCE_PP if field in means else 0.0
            target = expected[field]
            passed = bool(
                np.isclose(value, target, rtol=0, atol=tolerance, equal_nan=True)
            )
            rows.append((period, *pair, field, value, target, tolerance, passed))
    result = pd.DataFrame(
        rows,
        columns=[
            "period",
            "model",
            "weighting",
            "check",
            "observed",
            "reference",
            "absolute_tolerance",
            "passed",
        ],
    )
    if not result.passed.all():
        failed = result.loc[~result.passed, ["model", "weighting", "check"]]
        raise ValueError(
            f"{period}: Table 8 reconciliation failed: {failed.head().to_dict('records')}. "
            "Use unrounded files from the same run."
        )
    return result


def _period_inputs(
    raw,
    period,
    calendar,
    multiplier,
    models=MODELS,
    *,
    allow_missing_counts=False,
    require_full=False,
):
    def label(name):
        return f"{period}/{name}"

    def file(name):
        return raw[label(name)]

    counts = None
    if label("forecast_counts.csv") in raw:
        counts = _validate_forecasts(
            file("forecast_counts.csv"), calendar, label("forecast_counts.csv"), models
        )
    elif not allow_missing_counts:
        raise FileNotFoundError(f"Missing {label('forecast_counts.csv')}")
    fields = KEYS + [
        "decile",
        "excess_return",
        "weight_coverage",
        "min_leg_weight_coverage",
        "n_stocks",
        "n_stocks_observed",
    ]
    if (
        "flat_signal"
        in pd.read_csv(io.BytesIO(file("portfolio_monthly.csv")), nrows=0).columns
    ):
        fields.append("flat_signal")
    portfolio = _read_csv(
        file("portfolio_monthly.csv"), fields, label("portfolio_monthly.csv")
    )
    _dates(portfolio, calendar, label("portfolio_monthly.csv"))
    portfolio = _selected(
        portfolio[portfolio.decile.eq("H-L")], KEYS, label("H-L portfolios"), models
    )
    grid = pd.MultiIndex.from_product([calendar, models, WEIGHTINGS], names=KEYS)
    portfolio = _require_grid(portfolio, grid, label("H-L portfolios"))
    if "flat_signal" in portfolio:
        if not portfolio.flat_signal.isin([True, False]).all():
            raise ValueError(f"{period}: invalid flat_signal flag")
    else:
        # Legacy handoffs do not contain a reliable flag. Unknown is not false.
        portfolio["flat_signal"] = pd.NA
    _numbers(portfolio, ["excess_return"], period, allow_missing=True)
    _numbers(portfolio, ["n_stocks", "n_stocks_observed"], period, integers=True)
    _coverage(portfolio, ["weight_coverage", "min_leg_weight_coverage"], period)
    valid = portfolio.excess_return.notna()
    if (
        (portfolio.n_stocks < 2).any()
        or (portfolio.n_stocks_observed > portfolio.n_stocks).any()
        or (valid & portfolio.n_stocks_observed.lt(2)).any()
        or (portfolio.min_leg_weight_coverage > portfolio.weight_coverage + 1e-12).any()
        or (
            valid & ~portfolio.min_leg_weight_coverage.ge(MIN_LEG_COVERAGE - 1e-12)
        ).any()
    ):
        raise ValueError(f"{period}: inconsistent H-L holdings or return coverage")

    trade_fields = KEYS + ["turnover", "lagged_weight_coverage"]
    has_full = (
        "full_turnover"
        in pd.read_csv(io.BytesIO(file("turnover_monthly.csv")), nrows=0).columns
    )
    if require_full and not has_full:
        raise ValueError(f"{period}: final input requires full_turnover")
    if has_full:
        trade_fields.append("full_turnover")
    trades = _read_csv(
        file("turnover_monthly.csv"), trade_fields, label("turnover_monthly.csv")
    )
    _dates(trades, calendar, label("turnover_monthly.csv"))
    trades = _selected(trades, KEYS, label("turnover"), models)
    _numbers(trades, ["turnover"], period, allow_missing=True)
    if has_full:
        _numbers(trades, ["full_turnover"], period, allow_missing=True)
        if not np.allclose(
            trades.full_turnover,
            multiplier * trades.turnover,
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        ):
            raise ValueError(
                f"{period}: full_turnover disagrees with declared turnover convention"
            )
        if trades.full_turnover.lt(0).any():
            raise ValueError(f"{period}: negative full_turnover")
    _coverage(trades, ["lagged_weight_coverage"], period)
    if (
        trades.turnover.lt(0).any()
        or (
            trades.turnover.notna()
            & ~trades.lagged_weight_coverage.ge(MIN_LEG_COVERAGE - 1e-12)
        ).any()
    ):
        raise ValueError(f"{period}: negative turnover or unsupported prior holdings")
    # The first original month may have no previous holdings. Preserve absent
    # rows as missing, and let the Table 8 count check detect inconsistent files.
    trades["turnover_record_present"] = True
    trades = trades.reindex(grid)
    trades["turnover_record_present"] = trades.turnover_record_present.eq(True)
    monthly = portfolio.drop(columns="decile").join(trades).reset_index()
    monthly = monthly.rename(
        columns={"excess_return": "gross_return", "turnover": "reported_turnover"}
    )
    if counts is not None:
        monthly = monthly.merge(
            counts, on=["target_date", "model"], validate="many_to_one"
        )
        if (
            monthly.n_stocks.gt(monthly.eligible)
            | monthly.n_stocks_observed.gt(monthly.realized)
        ).any():
            raise ValueError(f"{period}: portfolio holdings exceed forecast coverage")
    else:
        for field in FORECAST_FIELDS:
            monthly[field] = np.nan  # Only a smoke fixture may lack forecast counts.
    monthly.insert(0, "period", period)
    # Prefer the explicit, verified two-way series in the final handoff. Older
    # schemas still require an explicit convention for their single column.
    monthly["traded_fraction"] = (
        monthly.full_turnover if has_full else multiplier * monthly.reported_turnover
    )
    monthly["paired"] = monthly.gross_return.notna() & monthly.traded_fraction.notna()
    monthly["comparable"] = monthly.groupby("target_date").paired.transform("all")
    # Compare every model and both weighting conventions on one common calendar.
    if not monthly.comparable.any():
        raise ValueError(
            f"{period}: no common months with observed returns and turnover"
        )
    if (
        require_full
        and "full_turnover_pct"
        not in pd.read_csv(io.BytesIO(file("table_08.csv")), nrows=0).columns
    ):
        raise ValueError(f"{period}: final input requires full_turnover_pct")
    checks = _reconcile_table8(monthly, file("table_08.csv"), period, models)
    return monthly, checks


def load_handoff(
    directory,
    *,
    turnover_units,
    source_ref,
    fixture=False,
    models=MODELS,
    dynamic_periods=False,
    require_full=False,
    allow_missing_counts=False,
):
    """Load one run and reject incompatible calendars, coverage or aggregates.

    The units and source ref are explicit confirmations from the data provider;
    hashes identify the consumed file bytes but cannot independently prove which
    run produced them. No heuristic infers whether turnover is one-way.
    """
    if turnover_units not in TURNOVER_MULTIPLIER or not str(source_ref).strip():
        raise ValueError("Specify the turnover convention and source run reference")
    directory = Path(directory)
    manifest_path = directory / "run_summary.json"
    if not manifest_path.is_file():
        missing = [name for name in HANDOFF_FILES if not (directory / name).is_file()]
        raise FileNotFoundError("Incomplete handoff: " + ", ".join(missing))
    manifest = json.loads(manifest_path.read_bytes())
    expected_sample = SYNTHETIC_SAMPLE if fixture else "Historical sample"
    valid_samples = {expected_sample}
    if fixture and dynamic_periods:
        valid_samples.add("Synthetic test data")
    if manifest.get("sample") not in valid_samples or not manifest.get("profile"):
        raise ValueError(f"Expected a {expected_sample} run with an identified profile")
    if not fixture and manifest["profile"] in {
        "smoke",
        "debug",
        "fixture",
        "diagnostic",
    }:
        raise ValueError(
            "The historical extension requires a full-sample fitted profile"
        )
    periods = tuple(manifest.get("periods", {})) if dynamic_periods else tuple(PERIODS)
    if periods not in (("original", "update"), ("original",)):
        raise ValueError(
            "Expected original period and optional consecutive update period"
        )
    if not dynamic_periods and set(manifest.get("periods", {})) != set(PERIODS):
        raise ValueError("Missing original/update sample")
    files = ("run_summary.json",) + tuple(
        f"{period}/{name}" for period in periods for name in PERIOD_FILES
    )
    missing = [name for name in files if not (directory / name).is_file()]
    if allow_missing_counts and fixture:
        missing = [
            name for name in missing if not name.endswith("/forecast_counts.csv")
        ]
    if missing:
        raise FileNotFoundError("Incomplete handoff: " + ", ".join(missing))
    raw = {
        name: (directory / name).read_bytes()
        for name in files
        if (directory / name).is_file()
    }
    calendars = {
        name: _calendar(manifest, name, fixture, pinned=not dynamic_periods)
        for name in periods
    }
    if (
        "update" in calendars
        and calendars["original"][-1] + pd.offsets.MonthEnd(1) != calendars["update"][0]
    ) or manifest.get("committed_end_return") != calendars[periods[-1]][-1].strftime(
        "%Y-%m"
    ):
        raise ValueError(
            "Original/update calendars are not adjacent or match the run end"
        )
    rows, checks = [], []
    multiplier = TURNOVER_MULTIPLIER[turnover_units]
    for name, calendar in calendars.items():
        monthly, reconciliation = _period_inputs(
            raw,
            name,
            calendar,
            multiplier,
            models,
            allow_missing_counts=allow_missing_counts and fixture,
            require_full=require_full,
        )
        rows.append(monthly)
        checks.append(reconciliation)
    metadata = {
        "sample": manifest["sample"],
        "fixture": fixture,
        "profile": manifest["profile"],
        "source_ref": str(source_ref),
        "periods": {
            name: [str(d[0].date()), str(d[-1].date())] for name, d in calendars.items()
        },
        "models": list(models),
        "weightings": list(WEIGHTINGS),
        "turnover_units": turnover_units,
        "total_traded_multiplier": multiplier,
        "table8_tolerance_percentage_points": TABLE8_TOLERANCE_PP,
        "input_sha256": {
            name: hashlib.sha256(content).hexdigest() for name, content in raw.items()
        },
        "replication_input_id": manifest.get("forecast_inputs", {}),
        "period_metadata": manifest["periods"],
        "committed_end_return": manifest["committed_end_return"],
        "explicit_full_turnover": {
            name: "full_turnover"
            in pd.read_csv(
                io.BytesIO(raw[f"{name}/turnover_monthly.csv"]), nrows=0
            ).columns
            for name in periods
        },
        "flat_signal_available": {
            name: "flat_signal"
            in pd.read_csv(
                io.BytesIO(raw[f"{name}/portfolio_monthly.csv"]), nrows=0
            ).columns
            for name in periods
        },
    }
    return Handoff(
        pd.concat(rows, ignore_index=True),
        pd.concat(checks, ignore_index=True),
        metadata,
    )


def baseline_from_run(directory, *, source_ref, fixture=False):
    """Build the all-model monthly baseline directly from assembled results.

    A smoke-test run may lack forecast counts, in which case they are missing
    rather than imputed. Historical runs must supply the counts and explicit
    full-turnover columns. The source manifest, not a fixed release date, sets the
    original and update windows.
    """
    if (Path(directory) / "README_PREVIEW_NOTICE.txt").is_file():
        raise ValueError("A preview handoff is not a final research input")
    handoff = load_handoff(
        directory,
        turnover_units="one-way",
        source_ref=source_ref,
        fixture=fixture,
        models=PORTFOLIO_MODELS,
        dynamic_periods=True,
        require_full=True,
        allow_missing_counts=fixture,
    )
    metadata = {
        **handoff.metadata,
        "periods": handoff.metadata["period_metadata"],
        "source_kind": "generated_run",
    }
    frame = handoff.monthly[list(BASELINE_FIELDS)].copy()
    _validate_baseline(frame, metadata)
    return frame, metadata


def _canonical_hash(path):
    """Hash canonical LF bytes, independently of Git's checkout newline policy."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _bool_column(frame, field, label, *, allow_unknown=False):
    if not frame[field].dropna().isin([True, False]).all() or (
        not allow_unknown and frame[field].isna().any()
    ):
        raise ValueError(f"{label}: invalid Boolean field {field}")


def _validate_baseline(frame, metadata):
    """Recheck the compact baseline schema, dates, identities, and coverage."""
    label = "Monthly portfolio baseline"
    if tuple(frame.columns) != BASELINE_FIELDS:
        raise ValueError(f"{label}: unexpected columns; aggregate allowlist required")
    if (
        tuple(metadata["models"]) != PORTFOLIO_MODELS
        or tuple(metadata["weightings"]) != WEIGHTINGS
    ):
        raise ValueError(f"{label}: wrong model or weighting list")
    periods = metadata["periods"]
    if tuple(periods) not in (("original",), ("original", "update")):
        raise ValueError(f"{label}: invalid period list")
    calendars = {
        name: _calendar(metadata, name, metadata["fixture"], pinned=False)
        for name in periods
    }
    if (
        "update" in calendars
        and calendars["original"][-1] + pd.offsets.MonthEnd(1) != calendars["update"][0]
    ) or calendars[tuple(periods)[-1]][-1].strftime("%Y-%m") != metadata[
        "committed_end_return"
    ]:
        raise ValueError(f"{label}: nonconsecutive or inconsistent calendar")
    if set(frame.period.unique()) != set(periods):
        raise ValueError(f"{label}: periods differ from manifest")
    for period, calendar in calendars.items():
        rows = frame.loc[frame.period.eq(period)].copy()
        _dates(rows, calendar, period)
        grid = pd.MultiIndex.from_product(
            [calendar, PORTFOLIO_MODELS, WEIGHTINGS], names=KEYS
        )
        if rows[KEYS].isna().any(axis=None) or rows.duplicated(KEYS).any():
            raise ValueError(f"{period}: duplicate or missing baseline key")
        _require_grid(rows.set_index(KEYS), grid, period)
        for flag in ("paired", "comparable", "turnover_record_present", "flat_signal"):
            _bool_column(
                rows,
                flag,
                period,
                allow_unknown=flag == "flat_signal" and metadata["fixture"],
            )
        if rows.groupby(KEYS[:2]).flat_signal.nunique(dropna=False).ne(1).any():
            raise ValueError(
                f"{period}: inconsistent flat-signal flag across weightings"
            )
        _numbers(
            rows,
            ["gross_return", "reported_turnover", "full_turnover", "traded_fraction"],
            period,
            allow_missing=True,
        )
        _numbers(rows, ["n_stocks", "n_stocks_observed"], period, integers=True)
        _coverage(
            rows,
            ["weight_coverage", "min_leg_weight_coverage", "lagged_weight_coverage"],
            period,
        )
        observed = rows.gross_return.notna()
        if (
            rows.n_stocks.lt(2).any()
            or rows.n_stocks_observed.gt(rows.n_stocks).any()
            or (observed & rows.n_stocks_observed.lt(2)).any()
            or (rows.min_leg_weight_coverage > rows.weight_coverage + 1e-12).any()
            or (
                observed & ~rows.min_leg_weight_coverage.ge(MIN_LEG_COVERAGE - 1e-12)
            ).any()
        ):
            raise ValueError(
                f"{period}: inconsistent H-L membership or return coverage"
            )
        if (
            rows.full_turnover.lt(0).any()
            or rows.reported_turnover.lt(0).any()
            or not np.allclose(
                rows.full_turnover,
                2 * rows.reported_turnover,
                rtol=0,
                atol=1e-12,
                equal_nan=True,
            )
            or not np.allclose(
                rows.traded_fraction,
                rows.full_turnover,
                rtol=0,
                atol=1e-12,
                equal_nan=True,
            )
            or (
                rows.full_turnover.notna()
                & ~rows.lagged_weight_coverage.ge(MIN_LEG_COVERAGE - 1e-12)
            ).any()
            or (rows.full_turnover.notna() & ~rows.turnover_record_present).any()
        ):
            raise ValueError(
                f"{period}: invalid full turnover or unsupported prior holdings"
            )
        paired = observed & rows.full_turnover.notna()
        comparable = paired.groupby(rows.target_date).transform("all")
        if (
            not paired.eq(rows.paired).all()
            or not comparable.eq(rows.comparable).all()
            or not comparable.any()
        ):
            raise ValueError(f"{period}: invalid paired/common evaluation calendar")
        if metadata["fixture"] and rows[FORECAST_FIELDS].isna().all(axis=None):
            continue
        _numbers(rows, FORECAST_FIELDS, period, integers=True)
        if (
            not rows.eligible.gt(0).all()
            or not rows.forecast_rows.eq(rows.eligible).all()
            or not rows.finite_forecasts.eq(rows.eligible).all()
            or not rows.realized_returns.eq(rows.realized).all()
            or not rows.realized.le(rows.eligible).all()
            or rows.n_stocks.gt(rows.eligible).any()
            or rows.n_stocks_observed.gt(rows.realized).any()
            or rows.groupby("target_date")[FORECAST_FIELDS]
            .nunique()
            .gt(1)
            .any(axis=None)
        ):
            raise ValueError(f"{period}: inconsistent forecast observation counts")
    return frame


def load_cost_baseline(directory, *, publication=None):
    """Read the validated public aggregate baseline; verify source provenance.

    `directory` contains the three published input files. `publication` is the
    matching directory of replication exhibits (defaults to the parent). All
    input hashes are canonical across Git LF/CRLF checkouts. No credentials or
    model fitting are necessary.
    """
    directory = Path(directory)
    publication = directory.parent if publication is None else Path(publication)
    metadata = json.loads((directory / BASELINE_MANIFEST).read_text(encoding="utf-8"))
    if (
        metadata.get("schema_version") != 1
        or metadata.get("sample") != "Historical sample"
        or metadata.get("profile") != "appendix"
        or metadata.get("source_kind") != "pinned_aggregate"
        or metadata.get("fixture") is not False
        or metadata.get("turnover_units") != "one-way"
        or not metadata.get("source_ref")
    ):
        raise ValueError("Expected an audited historical aggregate pin")
    for name in (BASELINE_FILE, BASELINE_AUDIT):
        path = directory / name
        if _canonical_hash(path) != metadata["snapshot_sha256_lf"][name]:
            raise ValueError(f"Aggregate pin digest disagrees: {name}")
    audit = json.loads((directory / BASELINE_AUDIT).read_text(encoding="utf-8"))
    if (
        audit.get("status") != "passed"
        or audit.get("publication_ref") != metadata["source_ref"]
        or audit.get("input_sha256") != metadata["input_sha256"]
        or audit.get("profile") != metadata["profile"]
    ):
        raise ValueError("Aggregate pin audit provenance disagrees")
    summary = json.loads((publication / "run_summary.json").read_text(encoding="utf-8"))
    for key in ("sample", "profile", "committed_end_return"):
        if summary[key] != metadata[key]:
            raise ValueError(f"Publication run summary disagrees: {key}")
    # PR 8 revises full OLS, which is absent from the 12 cost portfolios.
    # Accept only explicitly pinned exhibit versions; keep v3 handoff hashes intact.
    publications = [metadata, *metadata.get("compatible_publications", [])]
    version = next((v for v in publications if v["periods"] == summary["periods"]), None)
    if version is None:
        raise ValueError("Publication run summary disagrees: periods")
    frame = pd.read_csv(
        directory / BASELINE_FILE,
        float_precision="round_trip",
        parse_dates=["target_date"],
    )
    _validate_baseline(frame, metadata)
    for period, part in frame.groupby("period", sort=False):
        for name in (
            "table_01.csv",
            "table_07.csv",
            "table_08.csv",
            "table_costs.csv",
            "validation.csv",
        ):
            expected = version["publication_sha256_lf"][f"{period}/{name}"]
            if _canonical_hash(publication / period / name) != expected:
                raise ValueError(f"{period}: published {name} digest disagrees")
        table8 = publication / period / "table_08.csv"
        _reconcile_table8(part, table8.read_bytes(), period, PORTFOLIO_MODELS)
        receipt = audit["periods"][period]
        common = int(part.loc[part.comparable, "target_date"].nunique())
        flat = (
            part.loc[part.weighting.eq("VW")]
            .groupby("model")
            .flat_signal.sum()
            .astype(int)
            .to_dict()
        )
        if (
            common != receipt["common_cost_months"]
            or int(part.full_turnover.count()) != receipt["turnover_rows"]
            or flat != receipt["flat_signal_months"]
        ):
            raise ValueError(
                f"{period}: aggregate baseline and full handoff audit disagree"
            )
    return frame, metadata
