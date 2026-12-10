"""Apply trading costs to saved GKX portfolios without fitting any models.

Fixed gross exposures are one dollar long and one dollar short per dollar of
reference strategy capital. Input H-L returns and turnover are monthly decimal
fractions. Costs are a proportional deduction on the existing trade path; costs
do not feed back into portfolio weights, financing or subsequent forecasts.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gkx_average_costs import COST_GRID
from gkx_cost_inputs import load_handoff

GROUPS = ["period", "weighting", "model", "cost_bps"]
RESULT_FILES = (
    "cost_monthly.csv",
    "cost_summary.csv",
    "cost_paths.csv",
    "turnover_performance.csv",
    "turnover_return_association.csv",
    "flat_signal_diagnostic.csv",
    "table8_reconciliation.csv",
    "cost_run_summary.json",
    "RESULTS.html",
    "RESULTS.md",
    "net_sharpe_sensitivity.png",
    "cumulative_wealth.png",
    "turnover_performance.png",
)


def apply_costs(monthly):
    """Calculate all scenarios, retaining missing observations and full gross returns."""
    result = monthly.merge(pd.DataFrame({"cost_bps": COST_GRID}), how="cross")
    result["cost_drag"] = result.traded_fraction * result.cost_bps / 10_000
    # A genuine zero-fee experiment recovers the original gross series even
    # when the first rebalance is unobserved. Comparisons still use common months.
    result.loc[result.cost_bps.eq(0), "cost_drag"] = 0.0
    result["net_return"] = result.gross_return - result.cost_drag
    return result.sort_values(GROUPS + ["target_date"], ignore_index=True)


def _path(returns, comparable):
    """Compound from the first common month, never bridging an internal gap.

    Wealth is a unit-capital excess-return illustration. An internal gap or a
    nonpositive wealth factor invalidates the whole-window cumulative return and
    drawdown. The observed continuous prefix remains available for plotting.
    """
    wealth = pd.Series(np.nan, index=returns.index, dtype=float)
    drawdown = wealth.copy()
    positions = np.flatnonzero(comparable.to_numpy())
    if not len(positions):
        return wealth, drawdown, "no_common_months", np.nan, np.nan, np.nan
    first, last = positions[0], positions[-1]
    value, peak, status = 1.0, 1.0, "complete_common_window"
    for i in range(first, last + 1):
        if not comparable.iloc[i]:
            status = "internal_gap"
            break
        factor = 1 + returns.iloc[i]
        if not np.isfinite(factor) or factor <= 0:
            status = "nonpositive_wealth"
            break
        value *= factor
        if not np.isfinite(value) or value <= 0:
            status = "invalid_wealth"
            break
        peak = max(peak, value)
        wealth.iloc[i] = value
        drawdown.iloc[i] = 1 - value / peak
    if status != "complete_common_window":
        return wealth, drawdown, status, np.nan, np.nan, np.nan
    maximum = float(drawdown.max())
    # GKX Table 8 reports a peak-to-trough cumulative log-return difference.
    log_wealth = np.log(wealth.iloc[first : last + 1].to_numpy())
    log_peak = np.maximum.accumulate(np.r_[0.0, log_wealth])[1:]
    log_drawdown = float(np.max(log_peak - log_wealth))
    return wealth, drawdown, status, value - 1, maximum, log_drawdown


def summarize_costs(monthly):
    """Evaluate every model on the same observed months within each period."""
    rows, paths = [], []
    for key, part in monthly.groupby(GROUPS, sort=False):
        part = part.sort_values("target_date")
        valid = part.loc[part.comparable]
        gross, net, traded = valid.gross_return, valid.net_return, valid.traded_fraction
        mean_gross, mean_net, mean_trade = gross.mean(), net.mean(), traded.mean()
        vol = net.std(ddof=1)
        gross_vol = gross.std(ddof=1)
        sharpe = (
            np.sqrt(12) * mean_net / vol if net.nunique() > 1 and vol > 0 else np.nan
        )
        gross_sharpe = (
            np.sqrt(12) * mean_gross / gross_vol
            if gross.nunique() > 1 and gross_vol > 0
            else np.nan
        )
        breakeven = (
            10_000 * mean_gross / mean_trade
            if mean_trade > 0 and mean_gross >= 0
            else np.nan
        )
        wealth, dd, path_status, cumulative, max_dd, log_dd = _path(
            part.net_return, part.comparable
        )
        first, last = valid.target_date.min(), valid.target_date.max()
        window_months = len(pd.period_range(first, last, freq="M")) if len(valid) else 0
        rows.append(
            dict(zip(GROUPS, key, strict=True))
            | {
                "expected_months": len(part),
                "gross_months": int(part.gross_return.count()),
                "turnover_months": int(part.traded_fraction.count()),
                "paired_months": int(part.paired.sum()),
                "common_months": len(valid),
                "first_common_month": first,
                "last_common_month": last,
                "internal_missing_months": window_months - len(valid),
                "mean_traded_fraction": mean_trade,
                "mean_gross": mean_gross,
                "mean_cost_drag": valid.cost_drag.mean(),
                "mean_net": mean_net,
                "annualized_mean_net": 12 * mean_net,
                "annualized_volatility_net": np.sqrt(12) * vol,
                "gross_sharpe": gross_sharpe,
                "net_sharpe": sharpe,
                "break_even_bps": breakeven,
                "cumulative_net": cumulative,
                "max_drawdown": max_dd,
                "max_log_drawdown": log_dd,
                "path_status": path_status,
            }
        )
        paths.append(
            part[[*GROUPS, "target_date", "comparable"]].assign(
                wealth=wealth, drawdown=dd
            )
        )
    summary = pd.DataFrame(rows)
    rank_by = ["period", "weighting", "cost_bps"]
    summary["net_return_rank"] = summary.groupby(rank_by).mean_net.rank(
        ascending=False, method="min"
    )
    summary["net_sharpe_rank"] = summary.groupby(rank_by).net_sharpe.rank(
        ascending=False, method="min"
    )
    return summary, pd.concat(paths, ignore_index=True)


def turnover_performance(summary):
    """Describe model-family turnover and gross performance on common months."""
    baseline = summary.loc[
        summary.cost_bps.eq(0),
        [
            "period",
            "weighting",
            "model",
            "common_months",
            "mean_traded_fraction",
            "mean_gross",
            "gross_sharpe",
        ],
    ].copy()
    baseline["family"] = np.where(
        baseline.model.str.startswith("NN"), "Neural network", "Linear"
    )
    baseline["hidden_layers"] = baseline.model.map({"NN3": 3, "NN4": 4}).astype("Int64")
    rows = []
    for (period, weighting), data in baseline.groupby(
        ["period", "weighting"], sort=False
    ):
        trade, gross = data.mean_traded_fraction, data.mean_gross
        rows.append(
            {
                "period": period,
                "weighting": weighting,
                "models": len(data),
                "pearson_turnover_mean_return": (
                    trade.corr(gross)
                    if trade.nunique() > 1 and gross.nunique() > 1
                    else np.nan
                ),
                "spearman_turnover_mean_return": (
                    trade.rank().corr(gross.rank())
                    if trade.nunique() > 1 and gross.nunique() > 1
                    else np.nan
                ),
            }
        )
    return baseline, pd.DataFrame(rows)


def flat_signal_diagnostic(monthly):
    """Flag when forecast rankings carry no cross-sectional information.

    Preserve the original strategy and evaluation months. This is descriptive
    only; dropping such months would change the investment experiment.
    """
    rows = []
    for (period, weighting, model), part in monthly.groupby(GROUPS[:3], sort=False):
        known = part.flat_signal.notna()
        flat = part.flat_signal.eq(True).fillna(False)
        rows.append(
            {
                "period": period,
                "model": model,
                "weighting": weighting,
                "flag_known_months": int(known.sum()),
                "flat_signal_months": int(flat.sum()) if known.all() else np.nan,
                "common_flat_signal_months": (
                    int((flat & part.comparable).sum()) if known.all() else np.nan
                ),
                "common_months": int(part.comparable.sum()),
            }
        )
    return pd.DataFrame(rows)


def run(
    handoff_dir, output, *, turnover_units, source_ref, fixture=False, preview=False
):
    """Write the cost-analysis package only after validation of all inputs."""
    from gkx_monthly_cost_report import write_results

    source, output = Path(handoff_dir).resolve(), Path(output).resolve()
    if output == source or output in source.parents or source in output.parents:
        raise ValueError("Write derived results to a separate output directory")
    if fixture and preview:
        raise ValueError("Choose either synthetic fixture or historical preview")
    if (source / "README_PREVIEW_NOTICE.txt").is_file() and not preview:
        raise ValueError("The provider marked this handoff as a preview; use --preview")
    status = "fixture" if fixture else "preview" if preview else "historical"
    prior = output / "cost_run_summary.json"
    if prior.is_file():
        previous = json.loads(prior.read_text(encoding="utf-8"))
        previous_status = previous.get(
            "result_status", "fixture" if previous.get("fixture") else "historical"
        )
        if previous_status != status:
            raise ValueError(
                "Use separate directories for fixture, preview and historical results"
            )
    handoff = load_handoff(
        source, turnover_units=turnover_units, source_ref=source_ref, fixture=fixture
    )
    if prior.is_file() and (
        previous.get("input_sha256") != handoff.metadata["input_sha256"]
        or previous.get("turnover_units") != turnover_units
        or previous.get("source_ref") != source_ref
    ):
        raise ValueError(
            "Existing results use a different source run or units; choose a new output directory"
        )
    monthly = apply_costs(handoff.monthly)
    summary, paths = summarize_costs(monthly)
    comparison, association = turnover_performance(summary)
    flat_signals = flat_signal_diagnostic(handoff.monthly)
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "cost_monthly": monthly,
        "cost_summary": summary,
        "cost_paths": paths,
        "turnover_performance": comparison,
        "turnover_return_association": association,
        "flat_signal_diagnostic": flat_signals,
        "table8_reconciliation": handoff.reconciliation,
    }
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    metadata = handoff.metadata | {
        "result_status": status,
        "cost_bps": list(COST_GRID),
        "comparison_calendar": "common finite gross return and total traded fraction across the four models and both weightings",
        "missing_policy": "no imputation; wealth never bridges an internal gap or nonpositive wealth factor",
        "cost_model": "fixed-trade proportional cost, gross exposure 2 per unit reference capital",
        "table8_checks_passed": int(handoff.reconciliation.passed.sum()),
        "table8_checks_total": len(handoff.reconciliation),
        "flat_signal_months": {
            period: {
                row.model: int(row.flat_signal_months)
                for row in part.loc[
                    part.weighting.eq("VW") & part.flat_signal_months.notna()
                ].itertuples()
            }
            for period, part in flat_signals.groupby("period")
        },
        "common_months": {
            period: int(group.loc[group.comparable, "target_date"].nunique())
            for period, group in handoff.monthly.groupby("period")
        },
    }
    write_results(output, summary, paths, comparison, metadata)
    # Write the receipt last, after every table and chart has been rendered.
    (output / "cost_run_summary.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--handoff",
        type=Path,
        required=True,
        help="Combined replication run containing the nine files",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Separate directory for derived results"
    )
    parser.add_argument(
        "--turnover-units", choices=("one-way", "buys-plus-sells"), required=True
    )
    parser.add_argument(
        "--source-ref",
        required=True,
        help="Provider-confirmed replication code/run identifier",
    )
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="Allow only the explicitly synthetic monthly-cost demo",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Label results from a provisional historical handoff; never use for final publication",
    )
    args = parser.parse_args()
    metadata = run(
        args.handoff,
        args.out,
        turnover_units=args.turnover_units,
        source_ref=args.source_ref,
        fixture=args.fixture,
        preview=args.preview,
    )
    print(f"MONTHLY_COSTS_COMPLETED: {args.out.resolve()}")
    print(
        json.dumps(
            {
                key: metadata[key]
                for key in (
                    "sample",
                    "result_status",
                    "source_ref",
                    "common_months",
                    "table8_checks_passed",
                    "table8_checks_total",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
