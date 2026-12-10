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

# Selected from the published Table 7, before looking at our cost results.
MODELS = ("OLS-3", "ENet", "NN3", "NN4")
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


def _selected(frame, keys, label):
    frame = frame[frame.model.isin(MODELS)].copy()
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


def _calendar(manifest, name, fixture):
    period = manifest["periods"][name]
    first, last = period["first_return"], period["last_return"]
    if not fixture and (first, last) != PERIODS[name]:
        raise ValueError(f"{name}: expected the committed period {PERIODS[name]}")
    calendar = pd.period_range(first, last, freq="M").to_timestamp("M")
    if not len(calendar) or period["forecast_months"] != len(calendar):
        raise ValueError(f"{name}: manifest forecast month count disagrees with dates")
    return calendar


def _validate_forecasts(raw, calendar, label):
    keys = ["target_date", "model"]
    counts = _read_csv(raw, keys + FORECAST_FIELDS, label)
    _dates(counts, calendar, label)
    counts = _selected(counts, keys, label)
    index = pd.MultiIndex.from_product([calendar, MODELS], names=keys)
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


def _reconcile_table8(monthly, raw, period):
    """Reproduce upstream means on their separate native observation sets."""
    fields = ["mean_ret_pct", "turnover_pct", "months", "turnover_months"]
    if "full_turnover_pct" in pd.read_csv(io.BytesIO(raw), nrows=0).columns:
        fields.append("full_turnover_pct")
    reference = _read_csv(raw, KEYS[1:] + fields, f"{period}/table_08.csv")
    reference = _selected(reference, KEYS[1:], f"{period}/table_08.csv")
    pairs = pd.MultiIndex.from_product([MODELS, WEIGHTINGS], names=KEYS[1:])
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


def _period_inputs(raw, period, calendar, multiplier):
    def label(name):
        return f"{period}/{name}"

    def file(name):
        return raw[label(name)]

    counts = _validate_forecasts(
        file("forecast_counts.csv"), calendar, label("forecast_counts.csv")
    )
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
        portfolio[portfolio.decile.eq("H-L")], KEYS, label("H-L portfolios")
    )
    grid = pd.MultiIndex.from_product([calendar, MODELS, WEIGHTINGS], names=KEYS)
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
    if has_full:
        trade_fields.append("full_turnover")
    trades = _read_csv(
        file("turnover_monthly.csv"), trade_fields, label("turnover_monthly.csv")
    )
    _dates(trades, calendar, label("turnover_monthly.csv"))
    trades = _selected(trades, KEYS, label("turnover"))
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
    monthly = monthly.merge(counts, on=["target_date", "model"], validate="many_to_one")
    if (
        monthly.n_stocks.gt(monthly.eligible)
        | monthly.n_stocks_observed.gt(monthly.realized)
    ).any():
        raise ValueError(f"{period}: portfolio holdings exceed forecast coverage")
    monthly.insert(0, "period", period)
    # Prefer the explicit, verified two-way series in the v3 handoff. Older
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
    checks = _reconcile_table8(monthly, file("table_08.csv"), period)
    return monthly, checks


def load_handoff(directory, *, turnover_units, source_ref, fixture=False):
    """Load one run and reject incompatible calendars, coverage or aggregates.

    The units and source ref are explicit confirmations from the data provider;
    hashes identify the consumed file bytes but cannot independently prove which
    run produced them. No heuristic infers whether turnover is one-way.
    """
    if turnover_units not in TURNOVER_MULTIPLIER or not str(source_ref).strip():
        raise ValueError("Specify the turnover convention and source run reference")
    directory = Path(directory)
    missing = [name for name in HANDOFF_FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError("Incomplete handoff: " + ", ".join(missing))
    raw = {name: (directory / name).read_bytes() for name in HANDOFF_FILES}
    manifest = json.loads(raw["run_summary.json"])
    expected_sample = SYNTHETIC_SAMPLE if fixture else "Historical sample"
    if manifest.get("sample") != expected_sample or not manifest.get("profile"):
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
    calendars = {name: _calendar(manifest, name, fixture) for name in PERIODS}
    original, update = calendars.values()
    if original[-1] + pd.offsets.MonthEnd(1) != update[0] or (
        manifest.get("committed_end_return") != update[-1].strftime("%Y-%m")
    ):
        raise ValueError(
            "Original/update calendars are not adjacent or match the run end"
        )
    rows, checks = [], []
    multiplier = TURNOVER_MULTIPLIER[turnover_units]
    for name, calendar in calendars.items():
        monthly, reconciliation = _period_inputs(raw, name, calendar, multiplier)
        rows.append(monthly)
        checks.append(reconciliation)
    metadata = {
        "sample": expected_sample,
        "fixture": fixture,
        "profile": manifest["profile"],
        "source_ref": str(source_ref),
        "periods": {
            name: [str(d[0].date()), str(d[-1].date())] for name, d in calendars.items()
        },
        "models": list(MODELS),
        "weightings": list(WEIGHTINGS),
        "turnover_units": turnover_units,
        "total_traded_multiplier": multiplier,
        "table8_tolerance_percentage_points": TABLE8_TOLERANCE_PP,
        "input_sha256": {
            name: hashlib.sha256(content).hexdigest() for name, content in raw.items()
        },
        "replication_input_id": manifest.get("forecast_inputs", {}),
        "explicit_full_turnover": {
            name: "full_turnover"
            in pd.read_csv(
                io.BytesIO(raw[f"{name}/turnover_monthly.csv"]), nrows=0
            ).columns
            for name in PERIODS
        },
        "flat_signal_available": {
            name: "flat_signal"
            in pd.read_csv(
                io.BytesIO(raw[f"{name}/portfolio_monthly.csv"]), nrows=0
            ).columns
            for name in PERIODS
        },
    }
    return Handoff(
        pd.concat(rows, ignore_index=True),
        pd.concat(checks, ignore_index=True),
        metadata,
    )
