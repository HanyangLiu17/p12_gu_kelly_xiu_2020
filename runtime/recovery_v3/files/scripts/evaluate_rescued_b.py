"""Generate complete Tables 1/3/5 from reviewed original and rescued neural forecasts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gkx.artifacts import file_sha256
from gkx.evaluation import MODEL_ORDER, table3_from_monthly_losses
from gkx.fixed_portfolios import FixedPortfolioWeights, PORTFOLIOS
from gkx.neural_rescue_runs import matching_forecasts, verify_forecast
from gkx.numerical_protocols import validate_budget_policy
from gkx.streaming_evaluation import StreamingEvaluation
from gkx.training_inputs import PanelSnapshot

MODEL_FILES = ["model_runs.py", "annual_models.py", "nonlinear_models.py", "linear_models.py", "spline_design.py",
               "industry_design.py", "training_inputs.py", "splits.py"]


def complete_forecasts(panel, protocol):
    outputs, missing = {}, []
    for year in range(1987, int(panel.report["last_target_month"][:4])+1):
        for model in MODEL_ORDER:
            matches = matching_forecasts(ROOT, panel.cache.key, protocol, year, model)
            if not matches:
                missing.append({"year": year, "model": model})
            elif len(matches) != 1:
                raise ValueError(f"Multiple complete forecasts for {year} {model}; choose the reviewed run first.")
            else:
                path, report = matches[0]
                verify_forecast(path, report)
                outputs[(year, model)] = (path, report)
    return outputs, missing


def save_csv(path, frame, index=False):
    with path.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=index, float_format="%.12g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--panel-report", type=Path)
    source.add_argument("--panel-job")
    args = parser.parse_args()
    if args.panel_job:
        matches = [path for path in (ROOT / "_data/panel_prepared").glob("*/panel_complete_*.json")
                   if str(json.loads(path.read_text(encoding="utf-8")).get("slurm_job_id")) == args.panel_job]
        if len(matches) != 1:
            raise ValueError("Require one exact panel completion report for this job.")
        args.panel_report = matches[0]
    panel = PanelSnapshot(args.panel_report)
    protocol_file = ROOT / "config/estimation_protocol.json"
    protocol_sha = file_sha256(protocol_file)
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    runs, missing = complete_forecasts(panel, protocol_sha)
    if missing:
        print(json.dumps({"ready_for_final_tables": False, "completed_cases": len(runs), "missing_cases": len(missing),
                          "missing_by_model": {model: [case["year"] for case in missing if case["model"] == model]
                                               for model in MODEL_ORDER}}, indent=2), flush=True)
        raise SystemExit("Complete all 13 models and required years before generating final-period tables.")
    fields = ["permno", "asof_month", "target_month", "market_equity_lag", "portfolio_eligible", "exchcd", "sp500",
              "sort_bm", "sort_inv", "sort_op", "sort_mom", "y_true"]
    formation = pd.concat(panel.shards(columns=fields), ignore_index=True)
    constructor = FixedPortfolioWeights(formation)
    engine = StreamingEvaluation(constructor)
    lineage = []
    for year in range(1987, int(panel.report["last_target_month"][:4])+1):
        year_frame = formation.loc[formation.target_month.between(f"{year}-01", f"{year}-12")].sort_values(
            ["target_month", "permno"]).reset_index(drop=True)
        predictions = np.empty((len(year_frame), len(MODEL_ORDER)))
        keys = ["target_month", "permno"]
        for j, model in enumerate(MODEL_ORDER):
            path, report = runs[(year, model)]
            values = pd.read_parquet(path.parent/report["forecast_file"]).sort_values(keys).reset_index(drop=True)
            if len(values) != len(year_frame) or not values[keys].equals(year_frame[keys]):
                raise ValueError(f"Forecast universe differs from A: {year} {model}")
            if not np.array_equal(values.y_true.to_numpy(), year_frame.y_true.to_numpy(), equal_nan=True):
                raise ValueError(f"Realized outcomes differ between A and {year} {model}.")
            if not np.array_equal(values.market_equity_lag.to_numpy(), year_frame.market_equity_lag.to_numpy(), equal_nan=True):
                raise ValueError("Formation capitalization differs between model outputs.")
            predictions[:, j] = values.y_pred.to_numpy(dtype=float)
            lineage.append({"year": year, "model": model, "completion_report": str(path),
                            "report_sha256": file_sha256(path),
                            "actual_protocol_sha256": report["identity"]["protocol_sha256"],
                             "solver": report["identity"].get("solver", "original_frozen_runner")})
        for month, positions in year_frame.groupby("target_month", sort=True).indices.items():
            engine.add_month(year_frame.iloc[positions], predictions[positions])
        print(f"Aggregated common forecasts and 30 portfolios: {year}", flush=True)
    directory = ROOT / "_output/b_tables" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8])
    directory.mkdir(parents=True)
    periods = [("original_1987_2016", "1987-01", "2016-12")]
    if panel.report["last_target_month"] >= "2017-01":
        periods.append(("update_2017_2024", "2017-01", panel.report["last_target_month"]))
    for label, first, last in periods:
        tables = engine.tables(first, last, nw_lags=protocol["dm_newey_west_lags"])
        for name, frame in tables.items():
            save_csv(directory/f"{name}_{label}.csv", frame)
        display1 = tables["table1"].pivot(index="sample", columns="model", values="r2_percent").reindex(
            index=["All", "Top 1000", "Bottom 1000"], columns=MODEL_ORDER)
        save_csv(directory/f"table1_display_{label}.csv", display1, index=True)
        display3 = pd.DataFrame(np.nan, index=MODEL_ORDER, columns=MODEL_ORDER)
        for row in tables["table3"].itertuples(index=False):
            display3.loc[row.row_model, row.column_model] = row.dm
        save_csv(directory/f"table3_display_{label}.csv", display3, index=True)
        display5 = tables["table5"].pivot(index="portfolio", columns="model", values="r2_percent").reindex(
            index=PORTFOLIOS, columns=MODEL_ORDER)
        save_csv(directory/f"table5_all13_display_{label}.csv", display5, index=True)
        # Published Table 5 omits the high-dimensional OLS baseline; keep it in
        # the all-13 export while matching the paper's 12 display columns here.
        save_csv(directory/f"table5_paper_display_{label}.csv", display5.drop(columns="OLS+H"), index=True)
        losses = tables["monthly_stock_loss"].set_index("target_month")
        for lag in protocol["dm_lag_sensitivity"]:
            save_csv(directory/f"table3_lag{lag}_{label}.csv", table3_from_monthly_losses(losses, lag))
    numerical_policies = []
    used_protocols = {value["actual_protocol_sha256"] for value in lineage}
    for path in (ROOT/"_output/numerical_policies").glob("*/policy.json"):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("derived_protocol_sha256") in used_protocols:
            policy, _ = validate_budget_policy(path, ROOT, protocol_sha)
            numerical_policies.append({"policy_file": str(path), "policy_sha256": file_sha256(path),
                                       "derived_protocol_sha256": policy["derived_protocol_sha256"]})
    report = {"complete": True, "source_origin": "original_wrds_rebuild", "panel_report": str(args.panel_report),
              "panel_identity": panel.cache.key, "protocol_sha256": protocol_sha, "annual_runs": lineage,
              "model_count": 13, "portfolio_count": 30,
               "numerical_implementations": sorted({r["solver"] for r in lineage}), "original_months": 360, "numerical_budget_policies": numerical_policies,
              "r2_display_units": "percent; underlying r2 also saved", "directory": str(directory),
              "outputs_sha256": {path.name: file_sha256(path) for path in directory.glob("*.csv")}}
    with (directory/"complete.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"B_TABLES_COMPLETED: {directory/'complete.json'}", flush=True)


if __name__ == "__main__":
    main()
