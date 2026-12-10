"""Trace OLS forecast errors to characteristics with limited training support."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.linalg import lstsq
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gkx_panel import CHARACTERISTICS, MACRO_PREDICTORS  # noqa: E402

FEATURES = {
    "convind": 1987,
    "securedind": 1994,
    "secured": 1994,
    "ps": 2001,
    "ms": 2001,
}
MONTHS = (
    "1987-01-31",
    "1993-01-31",
    "1994-01-31",
    "1994-12-31",
    "1995-01-31",
    "2001-01-31",
    "2002-01-31",
    "2011-01-31",
)


def score_checkpoints(checkpoints):
    """Recompute zero-benchmark R² and measure the error concentration."""
    annual, monthly, largest_errors, start_years = [], [], [], {}
    for year in range(1987, 2017):
        directory = checkpoints / str(year) / "OLS"
        selection = json.loads((directory / "selection.json").read_text())
        if (selection["model"], selection["year"]) != ("OLS", year) or selection[
            "profile"
        ] not in {"course", "appendix"}:
            raise ValueError(f"Expected a course or appendix OLS checkpoint for {year}")
        start_years[year] = (
            year
            if selection.get("validation_rows", 0) == 0
            else selection["first_validation_year"]
        )
        fit = pd.read_parquet(
            directory / "predictions.parquet",
            columns=["target_date", "excess_return", "prediction"],
        ).dropna(subset=["excess_return"])
        target = fit.excess_return.to_numpy(np.float64)
        fit["sse"] = np.square(target - fit.prediction.to_numpy(np.float64))
        fit["zero_forecast_sse"] = np.square(target)
        largest_errors.append(fit.sse.nlargest(1_000))
        by_month = fit.groupby(fit.target_date.dt.strftime("%Y-%m")).agg(
            scored_rows=("sse", "size"),
            sse=("sse", "sum"),
            zero_forecast_sse=("zero_forecast_sse", "sum"),
            forecast_mean=("prediction", "mean"),
            forecast_sd=("prediction", "std"),
        )
        monthly.append(by_month)
        sse, zero = fit[["sse", "zero_forecast_sse"]].sum()
        annual.append(
            {
                "year": year,
                "scored_rows": len(fit),
                "sse": sse,
                "zero_forecast_sse": zero,
                "oos_r2_pct": 100 * (1 - sse / zero),
                "validation_mse": selection["validation_mse"],
                "forecast_min": fit.prediction.min(),
                "forecast_max": fit.prediction.max(),
            }
        )
    annual = pd.DataFrame(annual)
    sse, zero = annual[["sse", "zero_forecast_sse"]].sum()
    annual["share_total_sse"] = annual.sse / sse
    largest_months = pd.concat(monthly).reset_index().nlargest(15, "sse")
    outside_top = pd.concat(largest_errors).nlargest(1_000).sum()
    return (
        {
            "oos_r2_pct": 100 * (1 - sse / zero),
            "scored_rows": int(annual.scored_rows.sum()),
            "sse": sse,
            "zero_forecast_sse": zero,
            "sse_share_outside_top_1000_error_rows": 1 - outside_top / sse,
            "annual": annual.to_dict("records"),
            "largest_months_by_sse": largest_months.to_dict("records"),
        },
        start_years,
    )


def effective_slopes(panel, checkpoints):
    """Recover effective slopes by exploiting the fixed macro values in each month."""
    results = []
    for date in map(pd.Timestamp, MONTHS):
        predictions = pd.read_parquet(
            checkpoints / str(date.year) / "OLS" / "predictions.parquet",
            columns=["permno", "prediction"],
            filters=[("target_date", "==", date)],
        )
        observed = panel.to_table(
            columns=["permno", "sic2", *CHARACTERISTICS],
            filter=ds.field("target_date") == date,
            use_threads=False,
        ).to_pandas()
        month = observed.merge(predictions, on="permno", validate="one_to_one")
        if len(month) != len(observed) or len(month) != len(predictions):
            raise ValueError(f"Forecasts and prepared panel differ in {date:%Y-%m}")
        sic = pd.get_dummies(month.sic2, prefix="sic2", dtype=np.float64)
        design = np.column_stack(
            [np.ones(len(month)), month[list(CHARACTERISTICS)], sic]
        )
        forecast = month.prediction.to_numpy(np.float64)
        coefficients, _, rank, _ = lstsq(design, forecast, cond=1e-8)
        recon_rmse = float(
            np.sqrt(np.mean(np.square(design @ coefficients - forecast)))
        )
        if recon_rmse > 1e-6:
            raise ValueError(f"Unable to reconstruct {date:%Y-%m} forecasts")
        slopes = pd.DataFrame(
            {
                "effective_slope": coefficients,
                "rank_mean": design.mean(axis=0),
                "rank_sd": design.std(axis=0),
            },
            index=["intercept", *CHARACTERISTICS, *sic.columns],
        )
        slopes["mean_contribution"] = slopes.effective_slope * slopes.rank_mean
        # Contributions to forecast variance are not additive when features correlate.
        slopes["sd_of_contribution"] = slopes.effective_slope.abs() * slopes.rank_sd
        ranked = slopes.nlargest(7, "sd_of_contribution")
        results.append(
            {
                "month": date.strftime("%Y-%m"),
                "forecast_rows": len(forecast),
                "forecast_mean": float(forecast.mean()),
                "reconstruction_rmse": recon_rmse,
                "monthly_design_rank": rank,
                "named_characteristics": slopes.loc[list(FEATURES)].to_dict("index"),
                "largest_sd_of_contribution": ranked.to_dict("index"),
            }
        )
    return results


def training_support(panel, start_years):
    """Measure training date support and singular values for each feature block."""
    date = ds.field("target_date")
    realized = ds.field("excess_return").is_valid()
    latest = pd.Timestamp(max(start_years[year] for year in FEATURES.values()), 1, 1)
    train = panel.to_table(
        columns=["target_date", *FEATURES, *MACRO_PREDICTORS],
        filter=(date < latest) & realized,
        use_threads=False,
    ).to_pandas()
    macros = train.drop_duplicates("target_date").set_index("target_date")
    conditions = []
    for feature, year in FEATURES.items():
        end = pd.Timestamp(start_years[year], 1, 1)
        history = train.loc[train.target_date.lt(end), ["target_date", feature]].copy()
        history["rank_squared"] = np.square(history[feature].astype(np.float64))
        grouped = history.groupby("target_date", sort=True)
        support = grouped.agg(
            rank_squared_sum=("rank_squared", "sum"), unique_ranks=(feature, "nunique")
        )
        support = support.loc[support.rank_squared_sum.gt(0)]
        states = np.column_stack(
            [np.ones(len(support)), macros.loc[support.index, list(MACRO_PREDICTORS)]]
        )
        # In real arithmetic each feature block is rank-one within each date.
        singular = np.linalg.svd(
            np.sqrt(support.rank_squared_sum.to_numpy())[:, None] * states,
            compute_uv=False,
        )
        state_rank = int(np.linalg.matrix_rank(states))
        conditions.append(
            {
                "feature": feature,
                "forecast_year": year,
                "training_ends_before": end.strftime("%Y-%m"),
                "nonzero_months": len(support),
                "months_with_cross_sectional_variation": int(
                    support.unique_ranks.gt(1).sum()
                ),
                "feature_block_columns": states.shape[1],
                "feature_block_rank": state_rank,
                "relative_singular_values": (singular / singular[0]).tolist(),
                "column_scaled_state_condition": (
                    float(np.linalg.cond(states / np.linalg.norm(states, axis=0)))
                    if state_rank == states.shape[1]
                    else None
                ),
                "monthly_support": (
                    support.set_axis(support.index.strftime("%Y-%m")).to_dict("index")
                ),
            }
        )
    return conditions


def audit(panel_path, checkpoints):
    """Combine measured error, forecast reconstruction, support, and source evidence."""
    panel = ds.dataset(panel_path)
    predictions, start_years = score_checkpoints(checkpoints)
    with threadpool_limits(limits=2):
        slopes = effective_slopes(panel, checkpoints)
        support = training_support(panel, start_years)
    return {
        "checkpoint_run": checkpoints.name,
        "forecast_errors": predictions,
        "monthly_effective_slopes": slopes,
        "training_support": support,
        "methods_and_sources": {
            "paper": {
                "url": "https://dachxiu.chicagobooth.edu/download/ML.pdf#page=28",
                "evidence": (
                    "Table 1 labels pooled all-feature OLS as OLS+H. "
                    "Footnote 30 describes monthly cross-sectional median imputation."
                ),
            },
            "author_q_and_a": {
                "url": "https://www.dropbox.com/s/4vsc4hakwvz2j31/ML_QandA.pdf?dl=1",
                "evidence": (
                    "The Q&A describes zero imputation for missing firm "
                    "characteristics and removal of rows with missing returns."
                ),
            },
            "green_hand_zhang_characteristics": {
                "url": (
                    "https://drive.google.com/file/d/0BwwEXkCgXEdRQWZreUpKOHBXOUU/view"
                    "?resourcekey=0-1xjZ8fAc0sTybVC6RADDCA"
                ),
                "evidence": {
                    "securedind": (
                        "SAS lines 193–194 set the raw indicator to zero when DM is "
                        "missing and preserve DM/DLTT as a separate variable."
                    ),
                    "convind": (
                        "SAS lines 90–92 and 195 set the raw indicator to zero "
                        "when eligible debt amounts are absent and construct DC "
                        "using DCVT, DCPSTK and PSTK."
                    ),
                    "ps": (
                        "SAS lines 204–205 sum nine comparisons, whose semantics "
                        "include the SAS ordering of numeric missing values."
                    ),
                },
                "local_difference": (
                    "src/gkx_accounting_features.py propagates missing raw debt "
                    "inputs through _flag and requires all nine comparisons for "
                    "the local Piotroski score. The later monthly ranking imputes "
                    "missing ranks at the median. The saved Compustat extract "
                    "contains DC and is missing DCVT and DCPSTK."
                ),
            },
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.panel, args.checkpoints)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
