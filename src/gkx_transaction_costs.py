"""Build the unified transaction-cost study from validated portfolio data.

This is a post-estimation task: it never fits models or accesses WRDS. The
historical pipeline passes its assembled outputs; the offline publication
route uses a reviewed, compact portfolio-level snapshot.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from gkx_average_costs import estimate, MODEL_LABELS
from gkx_cost_inputs import baseline_from_run, load_cost_baseline
from settings import config
from gkx_costs import DEFAULT_COST_GRID, analyze_costs, parse_cost_grid

ROOT = Path(__file__).resolve().parents[1]
TABLE_NAMES = (
    "cost_monthly",
    "cost_summary",
    "cost_paths",
    "turnover_performance",
    "turnover_return_association",
    "flat_signal_diagnostic",
    "benchmark_comparison",
    "period_decomposition",
    "flat_signal_performance",
    "robustness_model_status",
    "robustness_summary",
    "robustness_conditional",
    "robustness_calendar",
    "average_cost_reconciliation",
)
PLOT_NAMES = (
    "turnover_performance",
    "net_sharpe_sensitivity",
    "relative_economic_value",
    "period_decomposition",
    "cumulative_wealth",
    "flat_signal_performance",
)
OUTPUT_FILES = (
    "cost_baseline.csv",
    "run_summary.json",
    "FINDINGS.md",
    "RESULTS.html",
    "extension_section.tex",
    *(f"{name}.csv" for name in TABLE_NAMES),
    *(f"{name}.png" for name in PLOT_NAMES),
)

REVIEW_FILES = (
    "FINDINGS.md",
    "run_summary.json",
    "cost_summary.csv",
    "turnover_performance.csv",
    "turnover_return_association.csv",
    "benchmark_comparison.csv",
    "period_decomposition.csv",
    "flat_signal_diagnostic.csv",
    "flat_signal_performance.csv",
    "robustness_model_status.csv",
    "robustness_summary.csv",
    "robustness_conditional.csv",
    "robustness_calendar.csv",
    "average_cost_reconciliation.csv",
    *(f"{name}.png" for name in PLOT_NAMES),
)


def review_summary(source, destination):
    """Materialize a small, reproducible review copy without duplicating paths."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a separate review directory")
    metadata = json.loads((source / "run_summary.json").read_text(encoding="utf-8"))
    if metadata["source_kind"] != "pinned_aggregate" or metadata["cost_bps"] != list(
        DEFAULT_COST_GRID
    ):
        raise ValueError(
            "The review copy requires the reviewed baseline and default fee grid"
        )
    destination.mkdir(parents=True, exist_ok=True)
    for name in REVIEW_FILES:
        if name == "FINDINGS.md":
            findings = (source / name).read_text(encoding="utf-8")
            for filename in ("cost_baseline.csv", "cost_monthly.csv", "cost_paths.csv"):
                findings = findings.replace(
                    f"[{filename}]({filename})",
                    f"`{filename}` (generated locally; see [README](README.md))",
                )
            (destination / name).write_text(findings, encoding="utf-8")
        else:
            shutil.copyfile(source / name, destination / name)


def reconcile_average_costs(summary, cost_grid):
    """Check the mean-cost identity using the independent aggregate estimator.

    The average and the monthly estimators have the same matched-month sample;
    the earlier native Table 8 mean includes the unmatched inception month.
    This retains Sally's original mean-cost method as a numerical check.
    """
    rows = []
    keys = ["period", "weighting", "model", "cost_bps"]
    for period, part in summary.groupby("period", sort=False):
        zero = part.loc[part.cost_bps.eq(0)].copy()
        avg_input = pd.DataFrame(
            {
                "model": zero.model,
                "weighting": zero.weighting,
                "mean_ret_pct": 100 * zero.mean_gross,
                "turnover_pct": 50 * zero.mean_traded_fraction,
                "full_turnover_pct": 100 * zero.mean_traded_fraction,
                "months": zero.common_months,
                "turnover_months": zero.common_months,
            }
        )
        avg = estimate(avg_input, "one-way", cost_grid=cost_grid)
        avg["model"] = avg.model.replace({v: k for k, v in MODEL_LABELS.items()})
        rows.append(avg.assign(period=period)[[*keys, "est_mean_net_pct"]])
    expected = pd.concat(rows, ignore_index=True)
    result = summary[keys + ["common_months", "mean_net"]].merge(
        expected, on=keys, validate="one_to_one"
    )
    result["monthly_mean_net_pct"] = 100 * result.mean_net
    result["difference_pp"] = result.monthly_mean_net_pct - result.est_mean_net_pct
    result["passed"] = result.difference_pp.abs().le(1e-8)
    if len(result) != len(summary) or not result.passed.all():
        raise ValueError("Monthly and aggregate mean-cost estimators disagree")
    return result.drop(columns="mean_net")


def check_published_reference(summary, publication, cost_grid):
    """Reconcile any common fee scenarios to the existing reviewed cost tables."""
    comparisons = 0
    for period, part in summary.groupby("period", sort=False):
        reference = pd.read_csv(Path(publication) / period / "table_costs.csv")
        keys = ["weighting", "model", "cost_bps"]
        matched = part.merge(
            reference, on=keys, validate="one_to_one", suffixes=("", "_reference")
        )
        expected_rows = len(part[part.cost_bps.isin(reference.cost_bps.unique())])
        if len(matched) != expected_rows:
            raise ValueError(f"Incomplete cost table reconciliation: {period}")
        for actual, expected, scale in (
            ("mean_gross", "gross_mean_pct", 100),
            ("mean_net", "net_mean_pct", 100),
            ("mean_traded_fraction", "full_turnover_pct", 100),
            ("gross_sharpe", "gross_sharpe_reference", 1),
            ("net_sharpe", "net_sharpe_reference", 1),
            ("max_drawdown", "max_drawdown_pct", 100),
            ("cumulative_net", "cumulative_net_return", 1),
            ("common_months", "months", 1),
        ):
            if not np.allclose(
                matched[actual] * scale,
                matched[expected],
                rtol=1e-10,
                atol=1e-8,
                equal_nan=True,
            ):
                raise ValueError(f"Published cost table mismatch: {period}/{actual}")
            comparisons += len(matched)
    return comparisons


def run(
    output,
    *,
    publication=None,
    assembled=None,
    reviewed_handoff=None,
    fixture=False,
    cost_grid=DEFAULT_COST_GRID,
):
    """Generate every research result from one input and one computation graph."""
    output = Path(output)
    if (publication is None) == (assembled is None):
        raise ValueError("Supply exactly one of publication or assembled run")
    if reviewed_handoff is not None and publication is None:
        raise ValueError("A reviewed handoff requires its reference publication")
    grid = parse_cost_grid(cost_grid)
    if publication is not None:
        source_path = Path(publication).resolve()
        if output.resolve().is_relative_to(source_path) or source_path.is_relative_to(
            output.resolve()
        ):
            raise ValueError(
                "Keep output separate from the immutable publication snapshot"
            )
        publication = Path(publication)
        frame, metadata = load_cost_baseline(
            publication / "transaction_cost_inputs", publication=publication
        )
        if reviewed_handoff is not None:
            rebuilt, evidence = baseline_from_run(reviewed_handoff, source_ref=metadata["source_ref"])
            if evidence["input_sha256"] != metadata["input_sha256"]:
                raise ValueError("Replayed monthly handoff differs from the reviewed source")
            pd.testing.assert_frame_equal(rebuilt, frame, check_dtype=False, rtol=1e-12, atol=1e-12)
            frame = rebuilt
        if metadata["committed_end_return"] != config("END_DATE").strftime("%Y-%m"):
            raise ValueError(
                "The reviewed baseline does not cover the committed END_DATE; rebuild and review the historical inputs"
            )
    else:
        assembled = Path(assembled).resolve()
        if assembled.is_relative_to(output.resolve()) or output.resolve() in [
            assembled / p for p in ("original", "update")
        ]:
            raise ValueError("Keep output separate from assembled research inputs")
        frame, metadata = baseline_from_run(
            assembled, source_ref="assembled-run", fixture=fixture
        )
    tables = analyze_costs(frame, cost_grid=grid)
    tables["average_cost_reconciliation"] = reconcile_average_costs(
        tables["cost_summary"], grid
    )
    checked = (
        check_published_reference(tables["cost_summary"], publication, grid)
        if publication is not None
        else 0
    )
    metadata = dict(
        metadata,
        cost_bps=list(grid),
        count_aggregate_mean_checks=len(tables["average_cost_reconciliation"]),
        count_published_cost_field_checks=checked,
        common_months={
            str(p): int(g.loc[g.comparable, "target_date"].nunique())
            for p, g in frame.groupby("period")
        },
        comparison_calendar="common finite gross returns and full trade amounts across all portfolio models and both weights",
        cost_model="fixed gross exposure +1/-1 per unit reference capital; fees charged to actual two-way traded dollars; no trading feedback",
        relative_benchmark="OLS-3",
        hac_lags=3,
        flat_signal_robustness={
            "primary_scope": "all_models",
            "comparison_scope": "never_flat",
            "model_selection": "fixed across both periods; complete flags and no observed flat forecasts",
            "calendar": "reuse the primary common months without changes to portfolio holdings or trades",
            "conditional_benchmark": "OLS-3 on exactly the same selected dates as each model",
            "excluded_transition": "current month is nonflat but the previous calendar month's forecast was flat or unknown",
            "never_flat_models": sorted(
                tables["robustness_model_status"].loc[
                    tables["robustness_model_status"].flag_status.eq("never_flat"), "model"
                ].tolist()
            ),
        },
    )
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "run_summary.json"
    if receipt.exists():
        prior = json.loads(receipt.read_text(encoding="utf-8"))
        if (prior.get("sample"), prior.get("profile"), prior.get("source_kind")) != (
            metadata["sample"],
            metadata["profile"],
            metadata["source_kind"],
        ):
            raise ValueError(
                "Choose a new output directory for a different type of input"
            )
    frame.to_csv(output / "cost_baseline.csv", index=False)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    from gkx_cost_report import write_extension_results

    write_extension_results(output, tables, metadata)
    receipt.write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "source": metadata["source_kind"],
                "source_ref": metadata["source_ref"],
                "common_months": metadata["common_months"],
                "scenario_rows": len(tables["cost_summary"]),
                "average_identity_checks": len(tables["average_cost_reconciliation"]),
                "published_cost_field_checks": checked,
            },
            indent=2,
        )
    )
    return tables, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--publication", type=Path)
    source.add_argument("--assembled", type=Path)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--cost-bps", default=",".join(str(v) for v in DEFAULT_COST_GRID)
    )
    args = parser.parse_args()
    run(
        args.out,
        publication=args.publication,
        assembled=args.assembled,
        fixture=args.fixture,
        cost_grid=[float(value) for value in args.cost_bps.split(",")],
    )


if __name__ == "__main__":
    main()
