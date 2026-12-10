"""Validate the two reviewed aggregate cost packages before report publication.

Both analyses are derived from the same pinned v3 handoff. We intentionally
keep the native-average estimate distinct from the matched-month analysis.
No WRDS tables, individual-security identifiers, or training artifacts are
part of the published extension. Source and generated files are not deleted.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from gkx_average_costs import COST_GRID, MODEL_LABELS, comparison_table, estimate
from gkx_cost_inputs import MODELS, WEIGHTINGS, PERIODS
from gkx_monthly_costs import RESULT_FILES, summarize_costs

ROOT = Path(__file__).resolve().parents[1]
MONTHLY = ROOT / "extension/monthly_costs"
AVERAGE = ROOT / "extension/average_costs/v3"
AVERAGE_FILES = (
    "average_cost_summary.csv",
    "average_cost_scenarios.csv",
    "average_cost_receipt.json",
    "RESULTS.md",
    "RESULTS.html",
    "cost_sensitivity.png",
)
AUDIT_FILES = (
    "handoff_audit.json",
    "HANDOFF_AUDIT.md",
    "FINDINGS.md",
    "average_monthly_reconciliation.csv",
)


def _require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path):
    d = pd.read_csv(path)
    _require(not d.empty, f"Expected a populated aggregate CSV: {path}")
    _require(
        not set(d.columns.str.lower())
        & {"permno", "permco", "gvkey", "cusip", "ncusip"},
        f"Individual security data must not be published: {path}",
    )
    return d


def _equivalent_table8_digest(path, expected):
    # Git for Windows may materialize CRLF; the audit records the canonical
    # handoff/Git blob hash. Accept just that newline conversion, not changes
    # to any CSV cell or other whitespace.
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return expected in {
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(lf).hexdigest(),
        hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
    }


def verify_packages(publication, monthly=MONTHLY, average=AVERAGE):
    """Validate source identity, published values, cost math and selected ranks."""
    publication, monthly, average = map(Path, (publication, monthly, average))
    filenames = [
        *((monthly, f) for f in (*RESULT_FILES, *AUDIT_FILES)),
        *((average, f) for f in AVERAGE_FILES),
    ]
    for folder, name in filenames:
        path = folder / name
        _require(
            path.is_file() and not path.is_symlink(),
            f"Missing or nonregular reviewed result: {path}",
        )
        if path.suffix == ".csv":
            _read_csv(path)
        elif path.suffix == ".png":
            _require(
                path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"),
                f"Invalid image: {path}",
            )
    published = _read_json(publication / "run_summary.json")
    receipt = _read_json(monthly / "cost_run_summary.json")
    audit = _read_json(monthly / "handoff_audit.json")
    avg = _read_json(average / "average_cost_receipt.json")
    _require(
        published["sample"] == receipt["sample"] == "Historical sample",
        "Cost package is not historical",
    )
    _require(
        published["profile"]
        == receipt["profile"]
        == avg["profile"]
        == audit["profile"]
        == "appendix",
        "Mixed profiles",
    )
    _require(
        receipt["result_status"] == "historical"
        and not receipt["fixture"]
        and audit["status"] == "passed",
        "Unreviewed preview/fixture results",
    )
    _require(
        receipt["source_ref"] == avg["source_ref"] == audit["publication_ref"],
        "Different source references",
    )
    _require(
        receipt["input_sha256"] == audit["input_sha256"], "Different handoff identities"
    )
    _require(
        receipt["turnover_units"]
        == avg["turnover_units"]
        == audit["turnover_units"]
        == "one-way",
        "Wrong final turnover convention",
    )
    _require(
        avg["explicit_full_turnover"]
        and all(receipt["explicit_full_turnover"].values()),
        "Missing full-turnover evidence",
    )
    _require(
        receipt["common_months"] == {"original": 359, "update": 108},
        "Unexpected matched-month counts",
    )

    fees = _read_csv(monthly / "cost_monthly.csv")
    keys = ["period", "target_date", "model", "weighting", "cost_bps"]
    _require(
        len(fees) == 18720 and not fees.duplicated(keys).any(),
        "Incomplete monthly scenario grid",
    )
    _require(
        set(fees.model) == set(MODELS) and set(fees.weighting) == set(WEIGHTINGS),
        "Wrong fixed model selection",
    )
    fees["target_date"] = pd.to_datetime(fees.target_date)
    for period, (first, last) in PERIODS.items():
        sample = fees[fees.period.eq(period)]
        expected = pd.MultiIndex.from_product(
            [
                pd.period_range(first, last, freq="M").to_timestamp("M"),
                MODELS,
                WEIGHTINGS,
                COST_GRID,
            ],
            names=keys[1:],
        )
        _require(
            pd.MultiIndex.from_frame(sample[keys[1:]]).difference(expected).empty
            and len(sample) == len(expected),
            f"Incomplete {period} calendar",
        )
        info = published["periods"][period]
        _require(
            (info["first_return"], info["last_return"]) == (first, last),
            f"Publication changed: {period}",
        )
        _require(
            info["validation"] == audit["periods"][period]["replication_validation"],
            f"Publication validation changed: {period}",
        )
        if "r2_oos_pct" in audit["periods"][period]:
            _require(
                info["r2_oos_pct"] == audit["periods"][period]["r2_oos_pct"],
                f"Publication forecast scores changed: {period}",
            )
        canonical = audit["input_sha256"][f"{period}/table_08.csv"]
        path = publication / period / "table_08.csv"
        _require(
            _equivalent_table8_digest(path, canonical),
            f"Table 8 is from a different run: {period}",
        )
        _require(
            _equivalent_table8_digest(path, avg["table8_sha256"][period])
            or avg["table8_sha256"][period] == canonical,
            f"Average cost Table 8 changed: {period}",
        )
    # Independently recover fees; missing initial trades remain missing.
    traded = fees.full_turnover
    _require(
        np.allclose(fees.traded_fraction, traded, equal_nan=True, rtol=0, atol=1e-12)
        and np.allclose(
            2 * fees.reported_turnover, traded, equal_nan=True, rtol=0, atol=1e-12
        ),
        "Monthly full turnover is inconsistent",
    )
    _require(traded.dropna().ge(0).all(), "Negative trade volume")
    computed = traded * fees.cost_bps / 10_000
    computed = computed.where(fees.cost_bps.ne(0), 0.0)
    _require(
        np.allclose(fees.cost_drag, computed, equal_nan=True, rtol=0, atol=1e-12),
        "Cost deduction mismatch",
    )
    _require(
        np.allclose(
            fees.net_return,
            fees.gross_return - computed,
            equal_nan=True,
            rtol=0,
            atol=1e-12,
        ),
        "Net return mismatch",
    )
    paired = fees.gross_return.notna() & traded.notna()
    common = paired.groupby([fees.period, fees.target_date]).transform("all")
    _require(common.eq(fees.comparable).all(), "Wrong common calendar")

    # Recreate our four-model summary from the stored monthly aggregates.
    regenerated, paths = summarize_costs(fees)
    supplied = _read_csv(monthly / "cost_summary.csv")
    for column in ("first_common_month", "last_common_month"):
        supplied[column] = pd.to_datetime(supplied[column])
    group = ["period", "weighting", "model", "cost_bps"]
    pd.testing.assert_frame_equal(
        regenerated.set_index(group).sort_index(),
        supplied.set_index(group).sort_index(),
        check_dtype=False,
        rtol=1e-10,
        atol=1e-10,
    )
    path_csv = _read_csv(monthly / "cost_paths.csv")
    path_csv["target_date"] = pd.to_datetime(path_csv.target_date)
    pd.testing.assert_frame_equal(
        paths.set_index(keys).sort_index(),
        path_csv.set_index(keys).sort_index(),
        check_dtype=False,
        rtol=1e-10,
        atol=1e-10,
    )
    _require(
        supplied.path_status.eq("complete_common_window").all(),
        "Unexpected path gap in v3",
    )
    ave_expected = pd.concat(
        [
            estimate(pd.read_csv(publication / p / "table_08.csv"), "one-way").assign(
                period=p
            )
            for p in PERIODS
        ],
        ignore_index=True,
    )
    ave_actual = _read_csv(average / "average_cost_scenarios.csv")
    pd.testing.assert_frame_equal(
        ave_expected.set_index(group).sort_index(),
        ave_actual.set_index(group).sort_index(),
        check_dtype=False,
        rtol=1e-10,
        atol=1e-10,
    )
    pd.testing.assert_frame_equal(
        comparison_table(ave_expected),
        _read_csv(average / "average_cost_summary.csv"),
        check_dtype=False,
        rtol=1e-10,
        atol=1e-10,
    )
    # For the four preselected methods, check that the only difference between
    # the native-average and matched-month mean estimators is the calendar.
    inverse_labels = {v: k for k, v in MODEL_LABELS.items()}
    avg4 = ave_actual.assign(model=ave_actual.model.replace(inverse_labels))
    avg4 = avg4[avg4.model.isin(MODELS)]
    cross = supplied.merge(
        avg4, on=group, suffixes=("", "_aggregate"), validate="one_to_one"
    )
    cross["matched_gross_pct"] = 100 * cross.mean_gross
    cross["matched_net_pct"] = 100 * cross.mean_net
    cross["full_turnover_pct"] = 100 * cross.mean_traded_fraction
    cross["monthly_minus_aggregate_pp"] = cross.matched_net_pct - cross.est_mean_net_pct
    cross["gross_calendar_difference_pp"] = (
        cross.matched_gross_pct - cross.mean_gross_pct
    )
    _require(
        np.allclose(cross.full_turnover_pct, cross.total_traded_pct, rtol=0, atol=1e-8),
        "Different traded capital in the two cost modules",
    )
    _require(
        np.allclose(
            cross.monthly_minus_aggregate_pp,
            cross.gross_calendar_difference_pp,
            rtol=0,
            atol=1e-8,
        ),
        "Unexpected difference between monthly and average costs",
    )
    _require(
        cross.loc[cross.period.eq("update"), "monthly_minus_aggregate_pp"]
        .abs()
        .le(1e-8)
        .all(),
        "Update average and monthly results disagree",
    )
    cross_file = _read_csv(monthly / "average_monthly_reconciliation.csv")
    pd.testing.assert_frame_equal(
        cross[list(cross_file.columns)].set_index(group).sort_index(),
        cross_file.set_index(group).sort_index(),
        check_dtype=False,
        rtol=1e-10,
        atol=1e-10,
    )
    for period in PERIODS:
        full = _read_csv(publication / period / "table_costs.csv")
        matched = supplied[supplied.period.eq(period)].merge(
            full, on=group[1:], validate="one_to_one"
        )
        for left, right, scale in (
            ("mean_gross", "gross_mean_pct", 100),
            ("mean_net", "net_mean_pct", 100),
            ("mean_traded_fraction", "full_turnover_pct", 100),
            ("net_sharpe_x", "net_sharpe_y", 1),
            ("gross_sharpe_x", "gross_sharpe_y", 1),
            ("max_drawdown", "max_drawdown_pct", 100),
            ("cumulative_net", "cumulative_net_return", 1),
            ("common_months", "months", 1),
        ):
            _require(
                np.allclose(
                    matched[left] * scale, matched[right], rtol=1e-10, atol=1e-10
                ),
                f"Published all-model costs disagree: {period}/{left}",
            )
    return {
        "status": "passed",
        "source_ref": receipt["source_ref"],
        "monthly_rows": len(fees),
        "monthly_groups": len(supplied),
        "average_groups": len(ave_actual),
    }


def stage_review(publication, destination, monthly=MONTHLY, average=AVERAGE):
    """Copy only the validated public artifacts into a new report subdirectory."""
    publication, destination, monthly, average = map(
        Path, (publication, destination, monthly, average)
    )
    if destination.exists():
        raise FileExistsError(f"Choose a new cost-review destination: {destination}")
    result = verify_packages(publication, monthly, average)
    for label, folder, files in (
        ("monthly", monthly, (*RESULT_FILES, *AUDIT_FILES, "README.md")),
        ("average_costs/v3", average, AVERAGE_FILES),
    ):
        target = destination / label
        target.mkdir(parents=True)
        for name in files:
            shutil.copyfile(folder / name, target / name)
    # Preserve the small archived v1 result so existing explanatory links in
    # the v3 README remain navigable. It is not used in any calculation.
    legacy = average.parent
    if (legacy / "RESULTS.md").is_file():
        for name in (
            "RESULTS.md",
            "average_cost_summary.csv",
            "average_cost_scenarios.csv",
            "cost_sensitivity.png",
        ):
            shutil.copyfile(legacy / name, destination / "average_costs" / name)
    (destination / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        "<title>GKX v3 trading cost review</title><style>body{font:16px/1.6 system-ui,sans-serif;max-width:850px;margin:48px auto;padding:0 20px;color:#203040}a{color:#24577a}</style>"
        "<h1>Final v3 trading cost extension</h1>"
        "<p>Independent checks on the final historical appendix run. "
        "The aggregate estimate uses the native Table 8 month counts; "
        "the four-model monthly analysis uses 359 and 108 common months.</p>"
        '<ul><li><a href="average_costs/v3/RESULTS.html">Sally: average-cost estimates across 12 models</a></li>'
        '<li><a href="monthly/RESULTS.html">Henry: four-model monthly risk and cost analysis</a></li>'
        '<li><a href="monthly/handoff_audit.json">Aggregate input audit and limitations</a></li>'
        '<li><a href="monthly/average_monthly_reconciliation.csv">Average versus monthly reconciliation</a></li>'
        '</ul><p><a href="../index.html">Back to the project</a></p></html>',
        encoding="utf-8",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publication", type=Path, default=ROOT / "publication/p12")
    parser.add_argument(
        "--stage-to",
        type=Path,
        help="New reviewed-package folder for the report and site",
    )
    args = parser.parse_args()
    report = (
        stage_review(args.publication, args.stage_to)
        if args.stage_to
        else verify_packages(args.publication)
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
