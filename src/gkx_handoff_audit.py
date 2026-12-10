"""Read-only aggregate audit for a complete final GKX appendix handoff.

This is deliberately independent of WRDS and the model training pipeline. It
checks the delivered forecast counts, deciles, turnover, and published
statistics. It does not attest to the underlying stock-level returns, original
holdings, or every annual optimizer checkpoint (none is in the handoff).
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gkx_cost_inputs import HANDOFF_FILES, PERIODS, WEIGHTINGS, _canonical_hash

ALL_MODELS = (
    "OLS",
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
PORTFOLIO_MODELS = ALL_MODELS[1:]
DECILES = tuple(str(n) for n in range(1, 11)) + ("H-L",)
FEES = (0, 5, 10, 25, 50)
TOL = 1e-8  # Absolute tolerance in the units reported in each table.
KEYS = ["target_date", "model", "weighting"]
PAIR = ["model", "weighting"]


def _require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def _close(actual, reference, label, tolerance=TOL):
    values = np.asarray(actual, dtype=float)
    target = np.asarray(reference, dtype=float)
    _require(
        np.allclose(values, target, rtol=0, atol=tolerance, equal_nan=True),
        f"{label}: numerical reconciliation failed",
    )
    return int(values.size)


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _csv(path):
    table = pd.read_csv(path, dtype={"decile": str, "target_date": str})
    _require(not table.empty, f"Empty table: {path}")
    _require(
        not set(table.columns.str.lower())
        & {"permno", "permco", "gvkey", "cusip", "ncusip"},
        f"Only aggregate tables are allowed: {path}",
    )
    return table


def _grid(frame, columns, values, label):
    expected = pd.MultiIndex.from_product(values, names=columns)
    actual = pd.MultiIndex.from_frame(frame[columns])
    _require(actual.is_unique, f"{label}: duplicate keys")
    _require(
        len(actual) == len(expected) and actual.difference(expected).empty,
        f"{label}: missing or unexpected keys",
    )
    return frame.set_index(columns).reindex(expected).reset_index()


def _finite(data, fields, label):
    for field in fields:
        _require(
            np.isfinite(pd.to_numeric(data[field])).all(), f"{label}: invalid {field}"
        )


def _counts(data, fields):
    _finite(data, fields, "counts")
    for field in fields:
        _require(
            data[field].ge(0).all() and data[field].mod(1).eq(0).all(),
            f"Invalid count: {field}",
        )


def _compare_table(actual, expected, keys, columns, label):
    a = actual.set_index(keys).sort_index()
    b = expected.set_index(keys).sort_index()
    _require(
        a.index.is_unique and b.index.is_unique and a.index.equals(b.index),
        f"{label}: keys differ",
    )
    return sum(_close(a[c], b[c], f"{label}/{c}") for c in columns)


def _wealth_metrics(values):
    returns = np.asarray(values, dtype=float)
    _require(np.isfinite(returns).all() and (returns > -1).all(), "Invalid wealth path")
    wealth = np.r_[1.0, np.cumprod(1.0 + returns)]
    log_wealth = np.log(wealth)
    return (
        float(np.max(1 - wealth / np.maximum.accumulate(wealth))),
        float(np.max(np.maximum.accumulate(log_wealth) - log_wealth)),
        float(wealth[-1] - 1),
    )


def audit(handoff, publication, *, publication_ref):
    """Reconcile all 13 forecast models and all 12 portfolio model outputs.

    A final handoff must contain complete original and update decile grids, no
    missing paired portfolio months other than initial turnover, and explicit
    full-turnover fields. The flexible preview/fixture reader remains separate.
    The publication directory must be from the named, pinned reference commit.
    """
    handoff, publication = Path(handoff), Path(publication)
    _require(
        bool(str(publication_ref).strip()), "Supply a pinned publication reference"
    )
    manifests = [
        json.loads((path / "run_summary.json").read_text(encoding="utf-8"))
        for path in (handoff, publication)
    ]
    m, public = manifests
    _require(
        m.get("sample") == "Historical sample" and m.get("profile") == "appendix",
        "Expected a final historical appendix handoff",
    )
    _require(
        not (handoff / "README_PREVIEW_NOTICE.txt").exists(), "Preview is not final"
    )
    _require(m.get("binary_mode") == "zero_one", "Expected zero_one binary encoding")
    for key in ("sample", "profile", "committed_end_return", "periods"):
        _require(m[key] == public[key], f"Published manifest disagrees: {key}")
    _require(
        m["committed_end_return"] == PERIODS["update"][1], "Wrong committed end month"
    )
    _require(m["forecast_inputs"]["profile"] == "appendix", "Forecast profile mismatch")
    _require(
        m["forecast_inputs"]["panel_revision"] == m["panel_sha256"],
        "Panel revision mismatch",
    )
    _require(
        (
            m.get("first_training_return"),
            m.get("first_validation"),
            m.get("first_test"),
            m.get("original_end"),
        )
        == ("1957-03", 1975, 1987, "2016-12"),
        "Unexpected initial training/validation/test dates",
    )
    _require(
        set(m["periods"]) == set(PERIODS)
        and all(
            set(m["periods"][period]["r2_oos_pct"]) == set(ALL_MODELS)
            for period in PERIODS
        ),
        "Incomplete manifest model list",
    )

    receipt = {
        "status": "passed",
        "scope": "Final historical aggregate integrity and publication reconciliation; not independent stock-level replication",
        "publication_ref": str(publication_ref),
        "profile": m["profile"],
        "turnover_units": "one-way",
        "full_turnover_rule": "full_turnover = 2 * turnover; use reported full_turnover for cost",
        "input_sha256": {name: _hash(handoff / name) for name in HANDOFF_FILES},
        "forecast_inputs": {
            key: value
            for key, value in m["forecast_inputs"].items()
            if key
            in (
                "prepared_sha256",
                "panel_revision",
                "model_sha256",
                "training_sha256",
                "cuda_splines_sha256",
                "uv_lock_sha256",
                "checkpoint_version",
                "profile",
                "nn_macro_scale",
            )
        },
        "periods": {},
    }
    for period, (first, last) in PERIODS.items():
        months = list(
            pd.period_range(first, last, freq="M")
            .to_timestamp("M")
            .strftime("%Y-%m-%d")
        )
        trades_months = months[1:] if period == "original" else months
        src, published = handoff / period, publication / period
        info = m["periods"][period]
        _require(
            (info["first_return"], info["last_return"], info["forecast_months"])
            == (first, last, len(months)),
            f"{period}: wrong calendar",
        )
        counts = _grid(
            _csv(src / "forecast_counts.csv"),
            KEYS[:2],
            [months, ALL_MODELS],
            f"{period} forecast counts",
        )
        fields = [
            "forecast_rows",
            "finite_forecasts",
            "realized_returns",
            "eligible",
            "realized",
        ]
        _counts(counts, fields)
        _require(
            counts.eligible.gt(0).all()
            and counts.forecast_rows.eq(counts.eligible).all()
            and counts.finite_forecasts.eq(counts.eligible).all()
            and counts.realized_returns.eq(counts.realized).all()
            and counts.realized.le(counts.eligible).all(),
            f"{period}: incomplete forecasts",
        )
        _require(
            counts.groupby("target_date")[["eligible", "realized"]]
            .nunique()
            .le(1)
            .all(axis=None),
            f"{period}: model-specific forecast universe",
        )
        by_model = counts.groupby("model")[["eligible", "realized"]].sum()

        t1 = _grid(
            _csv(published / "table_01.csv"),
            ["universe", "model"],
            [("all", "top_1000", "bottom_1000"), ALL_MODELS],
            f"{period} Table 1",
        )
        actual_t1 = t1[t1.universe.eq("all")].set_index("model").reindex(ALL_MODELS)
        t1_check = _close(
            actual_t1.r2_oos_pct,
            pd.Series(info["r2_oos_pct"]).reindex(ALL_MODELS),
            f"{period} manifest R2",
            tolerance=1e-10,
        )
        t1_check += _close(
            actual_t1.stock_months,
            by_model.realized.reindex(ALL_MODELS),
            f"{period} Table 1 stock months",
            tolerance=0,
        )
        t1_check += _close(
            t1.months,
            np.full(len(t1), len(months)),
            f"{period} Table 1 months",
            tolerance=0,
        )

        portfolios = _grid(
            _csv(src / "portfolio_monthly.csv"),
            KEYS + ["decile"],
            [months, PORTFOLIO_MODELS, WEIGHTINGS, DECILES],
            f"{period} deciles",
        )
        _finite(
            portfolios,
            [
                "prediction",
                "formation_prediction",
                "excess_return",
                "weight_coverage",
                "min_leg_weight_coverage",
            ],
            period,
        )
        _counts(portfolios, ["n_stocks", "n_stocks_observed"])
        _require(
            portfolios.n_stocks.gt(0).all()
            and portfolios.n_stocks_observed.le(portfolios.n_stocks).all(),
            f"{period}: invalid holdings counts",
        )
        _require(
            portfolios.weight_coverage.between(0.95 - 1e-12, 1 + 1e-12).all()
            and portfolios.min_leg_weight_coverage.ge(0.95 - 1e-12).all()
            and portfolios.min_leg_weight_coverage.le(
                portfolios.weight_coverage + 1e-12
            ).all(),
            f"{period}: unsupported leg coverage",
        )
        _require(
            set(portfolios.flat_signal.unique()).issubset({True, False}),
            f"{period}: invalid flat-signal flag",
        )
        _require(
            portfolios.groupby(KEYS[:2]).flat_signal.nunique().eq(1).all(),
            f"{period}: inconsistent flat-signal flag across the portfolios",
        )
        piv = portfolios.pivot(index=KEYS, columns="decile")
        spread_checks = 0
        for field in ("excess_return", "prediction", "formation_prediction"):
            spread_checks += _close(
                piv[(field, "H-L")],
                piv[(field, "10")] - piv[(field, "1")],
                f"{period}: H-L {field}",
                tolerance=1e-10,
            )
        for field in ("n_stocks", "n_stocks_observed"):
            spread_checks += _close(
                piv[(field, "H-L")],
                piv[(field, "10")] + piv[(field, "1")],
                f"{period}: H-L {field}",
                tolerance=0,
            )
        membership = (
            portfolios[portfolios.decile.ne("H-L")]
            .groupby(KEYS[:2] + ["weighting"])[["n_stocks", "n_stocks_observed"]]
            .sum()
            .reset_index()
            .merge(counts, on=KEYS[:2], validate="many_to_one")
        )
        _require(
            membership.n_stocks.le(membership.eligible).all()
            and membership.n_stocks_observed.le(membership.realized).all(),
            f"{period}: holdings exceed eligibility",
        )
        # In some releases a positive-cap filter can reduce the investible
        # universe. Compare the actual member counts, not assert equality to
        # the entire return-prediction population.
        vw = portfolios[portfolios.weighting.eq("VW")]
        ew = portfolios[portfolios.weighting.eq("EW")]
        spread_checks += _compare_table(
            vw,
            ew,
            ["target_date", "model", "decile"],
            ["n_stocks", "n_stocks_observed"],
            f"{period} VW/EW membership",
        )

        trades = _grid(
            _csv(src / "turnover_monthly.csv"),
            KEYS,
            [trades_months, PORTFOLIO_MODELS, WEIGHTINGS],
            f"{period} turnover",
        )
        _finite(trades, ["turnover", "full_turnover", "lagged_weight_coverage"], period)
        _require(
            trades.turnover.ge(0).all()
            and trades.lagged_weight_coverage.between(0.95 - 1e-12, 1 + 1e-12).all(),
            f"{period}: invalid trading or coverage",
        )
        unit_checks = _close(
            trades.full_turnover,
            2 * trades.turnover,
            f"{period}: full turnover",
            tolerance=1e-12,
        )

        table7 = _grid(
            _csv(published / "table_07.csv"),
            ["model", "decile"],
            [PORTFOLIO_MODELS, DECILES],
            f"{period} Table 7",
        )
        rec7 = (
            vw.groupby(["model", "decile"])
            .agg(
                pred_pct=("formation_prediction", "mean"),
                paired_pred_pct=("prediction", "mean"),
                avg_pct=("excess_return", "mean"),
                sd_pct=("excess_return", "std"),
                months=("excess_return", "count"),
                forecast_months=("formation_prediction", "count"),
                flat_months=("flat_signal", "sum"),
                min_leg_weight_coverage=("min_leg_weight_coverage", "min"),
            )
            .reset_index()
        )
        rec7["sharpe"] = np.sqrt(12) * rec7.avg_pct / rec7.sd_pct
        rec7[["pred_pct", "paired_pred_pct", "avg_pct", "sd_pct"]] *= 100
        rec7["missing_months"] = len(months) - rec7.months
        rec7 = rec7.merge(
            vw.assign(adjusted_months=vw.weight_coverage.lt(1))
            .groupby(["model", "decile"], as_index=False)
            .adjusted_months.sum(),
            on=["model", "decile"],
            validate="one_to_one",
        )
        n7 = _compare_table(
            rec7,
            table7,
            ["model", "decile"],
            [c for c in rec7 if c not in {"model", "decile"}],
            f"{period} Table 7",
        )

        table8 = _grid(
            _csv(src / "table_08.csv"),
            PAIR,
            [PORTFOLIO_MODELS, WEIGHTINGS],
            f"{period} Table 8",
        )
        public8 = _csv(published / "table_08.csv")
        pub8_checks = _compare_table(
            table8,
            public8,
            PAIR,
            [c for c in table8 if c not in PAIR],
            f"{period} published Table 8",
        )
        spread = portfolios[portfolios.decile.eq("H-L")]
        record8, cost_rows = [], []
        for (model, weighting), group in spread.groupby(PAIR, sort=False):
            g = group.sort_values("target_date")
            t = trades[
                trades.model.eq(model) & trades.weighting.eq(weighting)
            ].sort_values("target_date")
            r = g.excess_return.to_numpy()
            simple, log, _ = _wealth_metrics(r)
            record8.append(
                dict(
                    model=model,
                    weighting=weighting,
                    mean_ret_pct=100 * r.mean(),
                    turnover_pct=100 * t.turnover.mean(),
                    full_turnover_pct=100 * t.full_turnover.mean(),
                    months=len(r),
                    missing_months=0,
                    adjusted_months=int(g.weight_coverage.lt(1).sum()),
                    turnover_months=len(t),
                    turnover_missing_months=0,
                    turnover_adjusted_months=int(
                        t.lagged_weight_coverage.lt(1 - 1e-12).sum()
                    ),
                    max_drawdown_pct=100 * simple,
                    max_log_drawdown_pct=100 * log,
                    max_one_month_loss_pct=max(0.0, -100 * r.min()),
                )
            )
            matched = g.merge(t, on=KEYS, validate="one_to_one")
            gross, traded = matched.excess_return, matched.full_turnover
            for rate in FEES:
                net = gross - rate / 10_000 * traded
                dd, _, wealth = _wealth_metrics(net)
                cost_rows.append(
                    dict(
                        model=model,
                        weighting=weighting,
                        cost_bps=rate,
                        months=len(net),
                        full_turnover_pct=100 * traded.mean(),
                        gross_mean_pct=100 * gross.mean(),
                        net_mean_pct=100 * net.mean(),
                        gross_sharpe=np.sqrt(12) * gross.mean() / gross.std(ddof=1),
                        net_sharpe=np.sqrt(12) * net.mean() / net.std(ddof=1),
                        max_drawdown_pct=100 * dd,
                        cumulative_net_return=wealth,
                        break_even_bps=(
                            max(0.0, 10_000 * gross.mean() / traded.mean())
                            if traded.mean() > 0
                            else np.nan
                        ),
                    )
                )
        rec8 = pd.DataFrame(record8)
        n8 = _compare_table(
            rec8,
            table8,
            PAIR,
            [c for c in rec8 if c not in PAIR],
            f"{period} Table 8 reconstructed",
        )
        cost = pd.DataFrame(cost_rows)
        cost["sharpe_rank"] = cost.groupby(["weighting", "cost_bps"]).net_sharpe.rank(
            ascending=False, method="min"
        )
        pub_cost = _grid(
            _csv(published / "table_costs.csv"),
            PAIR + ["cost_bps"],
            [PORTFOLIO_MODELS, WEIGHTINGS, FEES],
            f"{period} published costs",
        )
        nc = _compare_table(
            cost,
            pub_cost,
            PAIR + ["cost_bps"],
            [c for c in cost if c not in PAIR + ["cost_bps"]],
            f"{period} published costs",
        )
        val = _csv(published / "validation.csv")
        checks = {str(k): int(v) for k, v in val.status.value_counts().items()}
        _require(
            checks == info["validation"],
            f"{period}: published validation counts differ",
        )
        flat = (
            spread[spread.weighting.eq("VW")]
            .groupby("model")
            .flat_signal.sum()
            .astype(int)
            .to_dict()
        )
        receipt["periods"][period] = {
            "months": len(months),
            "forecast_models": len(ALL_MODELS),
            "model_years_with_complete_forecast_counts": len(ALL_MODELS)
            * (len(months) // 12),
            "forecast_count_rows": len(counts),
            "eligible_stock_months_per_model": int(by_model.eligible.iloc[0]),
            "realized_stock_months_per_model": int(by_model.realized.iloc[0]),
            "missing_realized_stock_months_per_model": int(
                (by_model.eligible - by_model.realized).iloc[0]
            ),
            "missing_forecast_rows": 0,
            "portfolio_rows": len(portfolios),
            "turnover_rows": len(trades),
            "common_cost_months": len(trades_months),
            "minimum_portfolio_leg_coverage": float(
                portfolios.min_leg_weight_coverage.min()
            ),
            "minimum_lagged_total_weight_coverage": float(
                trades.lagged_weight_coverage.min()
            ),
            "flat_signal_months": {k: int(v) for k, v in flat.items()},
            "table1_checks": t1_check,
            "spread_and_membership_checks": spread_checks,
            "turnover_unit_checks": unit_checks,
            "table7_checks": n7,
            "table8_checks": n8,
            "published_table8_checks": pub8_checks,
            "published_cost_checks": nc,
            "table8_sha256": _hash(src / "table_08.csv"),
            "published_table8_sha256": _canonical_hash(published / "table_08.csv"),
            "replication_validation": checks,
            "full_ols_r2_pct": float(actual_t1.loc["OLS", "r2_oos_pct"]),
            "r2_oos_pct": {
                model: float(value) for model, value in info["r2_oos_pct"].items()
            },
        }
    receipt["limitations"] = [
        "Aggregate counts do not prove stock-level prediction correctness or that all individual training checkpoints satisfy the paper's estimator.",
        "FF5+momentum regression fields in Table 8 are compared to published values, not independently re-estimated: factor series are not in this handoff.",
        "The original first month has no prior turnover; matched cost statistics start February 1987. Values with flat forecasts use upstream deterministic tie-breaking, not economically informative ranking.",
        "Replication validation against the paper is separate: passing internal checks does not mean all published cells were reproduced within tolerance.",
    ]
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--publication", type=Path, required=True)
    parser.add_argument("--publication-ref", required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="New audit JSON; never overwrite"
    )
    args = parser.parse_args()
    report = audit(args.handoff, args.publication, publication_ref=args.publication_ref)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
