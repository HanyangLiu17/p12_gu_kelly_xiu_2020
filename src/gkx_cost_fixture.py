"""Generate a tiny, explicitly synthetic nine-file handoff for offline testing."""

import argparse
import json
from pathlib import Path
from statistics import mean

import pandas as pd

from gkx_cost_inputs import MODELS, SYNTHETIC_SAMPLE, TURNOVER_MULTIPLIER, WEIGHTINGS
from gkx_monthly_costs import run

FIXTURE_GROSS = {
    "OLS-3": (0.012, -0.040, 0.035, 0.005, 0.024, 0.018),
    "ENet": (0.008, -0.018, 0.030, -0.005, 0.015, 0.004),
    "NN3": (0.030, -0.025, 0.050, 0.010, 0.038, 0.016),
    "NN4": (0.035, -0.032, 0.045, 0.015, 0.040, 0.021),
}
FIXTURE_TRADE = {"OLS-3": 0.7, "ENet": 1.4, "NN3": 1.2, "NN4": 1.25}


def write_handoff(directory, turnover_units="one-way"):
    """Write constructed returns, counts and known aggregate checks; no WRDS access."""
    directory = Path(directory)
    manifest_path = directory / "run_summary.json"
    if directory.exists() and any(directory.iterdir()):
        if (
            not manifest_path.is_file()
            or json.loads(manifest_path.read_text(encoding="utf-8")).get("sample")
            != SYNTHETIC_SAMPLE
        ):
            raise ValueError("Choose a separate directory for the synthetic handoff")
    multiplier = TURNOVER_MULTIPLIER[turnover_units]
    manifest = {
        "sample": SYNTHETIC_SAMPLE,
        "profile": "fixture",
        "committed_end_return": "2017-06",
        "periods": {},
    }
    for period, first in [("original", "2016-07"), ("update", "2017-01")]:
        calendar = pd.period_range(first, periods=6, freq="M").to_timestamp("M")
        manifest["periods"][period] = {
            "first_return": first,
            "last_return": calendar[-1].strftime("%Y-%m"),
            "forecast_months": len(calendar),
        }
        portfolios, trades, counts, table8 = [], [], [], []
        for model in MODELS:
            for month in calendar:
                counts.append(
                    {
                        "target_date": month,
                        "model": model,
                        "eligible": 100,
                        "realized": 100,
                        "forecast_rows": 100,
                        "finite_forecasts": 100,
                        "realized_returns": 100,
                    }
                )
            for weighting in WEIGHTINGS:
                gross_values, reported_values = [], []
                for j, month in enumerate(calendar):
                    gross = FIXTURE_GROSS[model][j] * (
                        1.15 if weighting == "EW" else 1.0
                    )
                    if period == "update":
                        gross -= 0.004
                    portfolios.append(
                        {
                            "target_date": month,
                            "model": model,
                            "weighting": weighting,
                            "decile": "H-L",
                            "excess_return": gross,
                            "prediction": 0.01,
                            "formation_prediction": 0.01,
                            "weight_coverage": 1.0,
                            "min_leg_weight_coverage": 1.0,
                            "n_stocks": 20,
                            "n_stocks_observed": 20,
                        }
                    )
                    gross_values.append(gross)
                    if period == "original" and j == 0:
                        continue  # No preceding holdings have been supplied.
                    traded = (
                        FIXTURE_TRADE[model]
                        + 0.05 * j
                        + (0.1 if weighting == "EW" else 0)
                    )
                    reported = traded / multiplier
                    trades.append(
                        {
                            "target_date": month,
                            "model": model,
                            "weighting": weighting,
                            "turnover": reported,
                            "lagged_weight_coverage": 1.0,
                        }
                    )
                    reported_values.append(reported)
                table8.append(
                    {
                        "model": model,
                        "weighting": weighting,
                        "mean_ret_pct": 100 * mean(gross_values),
                        "turnover_pct": 100 * mean(reported_values),
                        "months": len(gross_values),
                        "turnover_months": len(reported_values),
                    }
                )
        folder = directory / period
        folder.mkdir(parents=True, exist_ok=True)
        for name, records in [
            ("portfolio_monthly", portfolios),
            ("turnover_monthly", trades),
            ("forecast_counts", counts),
            ("table_08", table8),
        ]:
            pd.DataFrame(records).to_csv(folder / f"{name}.csv", index=False)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_handoff(args.out / "handoff")
    run(
        args.out / "handoff",
        args.out / "results",
        turnover_units="one-way",
        source_ref="synthetic-fixture",
        fixture=True,
    )
    print(f"SYNTHETIC_DEMO_COMPLETED: {args.out.resolve() / 'results/RESULTS.html'}")


if __name__ == "__main__":
    main()
