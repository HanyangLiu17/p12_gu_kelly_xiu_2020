"""Write comparable paper cells and interim exhibits from verified annual forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow.parquet import ParquetFile

from gkx_diagnostics import REFERENCE_FILE, TABLE_1, importance_exhibits
from gkx_exhibits import (
    MODEL_ORDER,
    STOCK_FIELDS,
    generate_exhibits,
    stock_forecast_scores,
)
from gkx_training import _read_forecasts


def periods(meta):
    first = meta["first_test"]
    last = int(meta["committed_end_return"][:4])
    split = int(meta["original_end"][:4])
    yield "original", first, min(split, last)
    if last > split:
        yield "update", split + 1, last


def partial_exhibits(prepared, by_year, destination, meta):
    """Only models covering an entire period enter its aggregate comparisons."""
    if not any(by_year.values()):
        return
    monthly = pd.read_parquet(prepared / "monthly.parquet")
    panel_file = prepared / "panel.parquet"
    fields = ParquetFile(panel_file).schema_arrow.names
    panel = pd.read_parquet(
        panel_file,
        columns=["date", "permno", *(n for n in STOCK_FIELDS if n in fields)],
    )
    for period, first, last in periods(meta):
        models = [
            m
            for m in MODEL_ORDER
            if all(m in by_year.get(y, {}) for y in range(first, last + 1))
        ]
        folder = destination / period
        folder.mkdir(parents=True, exist_ok=True)
        if not models:
            continue
        paths = {y: {m: by_year[y][m] for m in models} for y in range(first, last + 1)}
        end = (
            meta["original_end"]
            if period == "original"
            else meta["committed_end_return"]
        )
        forecasts = _read_forecasts(paths, f"{first}-01", end)
        size = 1000 if meta.get("historical", True) else 12
        if models == ["OLS"]:
            stock_forecast_scores(forecasts, panel, size).to_csv(
                folder / "table_01.csv", index=False
            )
            continue
        prior_models = {
            m: p for m, p in by_year.get(first - 1, {}).items() if m in models
        }
        prior = None
        if period == "update" and prior_models:
            month = f"{first - 1}-12"
            prior = _read_forecasts({first - 1: prior_models}, month, month)
        generate_exhibits(
            forecasts,
            monthly,
            folder,
            formation_panel=panel,
            size_count=size,
            prior_predictions=prior,
            plot_label=f"{period} | complete model calendars only",
        )
        importance = [
            pd.read_parquet(p / "importance.parquet")
            for items in paths.values()
            for p in items.values()
        ]
        importance = [f for f in importance if not f.empty]
        if importance:
            importance_exhibits(
                pd.concat(importance, ignore_index=True), folder, period
            )


def compare_exhibits(destination, meta):
    """Align 1,285 paper cells per period. Unavailable estimates remain blank."""
    rows = [
        {
            "exhibit": "table_01",
            "keyname": "universe",
            "row": universe,
            "model": model,
            "metric": "r2_oos_pct",
            "published": value,
            "tolerance": 2.0 if model == "OLS" else 0.25,
        }
        for universe, values in TABLE_1.items()
        for model, value in zip(MODEL_ORDER, values, strict=True)
    ]
    template = pd.concat(
        [pd.DataFrame(rows), pd.read_csv(REFERENCE_FILE, dtype={"row": str})],
        ignore_index=True,
    )
    frames = []
    for period, first, last in periods(meta):
        frame = template.copy()
        frame["period"] = period
        if not meta.get("historical", True) or (first, last) != (1987, 2016):
            frame[["published", "tolerance"]] = np.nan
        if not meta.get("historical", True):
            frame["row"] = frame["row"].replace(
                {"top_1000": "top_12", "bottom_1000": "bottom_12"}
            )
        for who, root in (
            ("jerry", destination / "authors/jerry"),
            ("ivonne", destination / "authors/ivonne"),
            ("selected", destination),
        ):
            frame[who] = np.nan
            for name, group in frame.groupby("exhibit", sort=False):
                path = root / period / (name + ".csv")
                if not path.is_file():
                    continue
                key = group.keyname.iloc[0]
                table = pd.read_csv(path, dtype={key: str})
                model_col = "column_model" if name == "table_03" else "model"
                if name == "table_04":
                    values = table.set_index(key).stack().to_dict()
                    frame.loc[group.index, who] = [
                        values.get((r.row, r.model), np.nan) for r in group.itertuples()
                    ]
                else:
                    values = table.set_index([key, model_col]).stack().to_dict()
                    frame.loc[group.index, who] = [
                        values.get((r.row, r.model, r.metric), np.nan)
                        for r in group.itertuples()
                    ]
            frame[who + "_minus_paper"] = frame[who] - frame.published
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(
        destination / "comparison_to_paper.csv", index=False
    )


def stock_history_table(destination, meta, rows, ledger):
    """Pool paired sums only for complete model calendars."""
    candidates = {(r["year"], r["model"], r["author"]): r for r in rows}
    selected = {(r["year"], r["model"]): r["source"] for r in ledger}
    universes = (
        ("all", "top_1000", "bottom_1000")
        if meta.get("historical", True)
        else ("all", "top_12", "bottom_12")
    )
    result = []
    for period, first, last in periods(meta):
        years = range(first, last + 1)
        for name in ("jerry", "ivonne", "selected"):
            for model in MODEL_ORDER:
                annual = [
                    candidates.get(
                        (
                            y,
                            model,
                            selected.get((y, model)) if name == "selected" else name,
                        ),
                        {},
                    )
                    for y in years
                ]
                for universe in universes:
                    losses = [x for x in annual if x.get("forecast_available")]
                    complete = len(losses) == len(years)
                    denom = sum(r[universe + "_history_baseline_sse"] for r in losses)
                    error = sum(r[universe + "_history_sse"] for r in losses)
                    count = sum(r[universe + "_history_stock_months"] for r in losses)
                    result.append(
                        dict(
                            period=period,
                            source=name,
                            model=model,
                            universe=universe,
                            period_complete=complete,
                            available_years=len(losses),
                            total_years=len(years),
                            paired_stock_months=count,
                            r2_history_pct=100 * (1 - error / denom)
                            if complete and denom > 0
                            else np.nan,
                        )
                    )
    pd.DataFrame(result).to_csv(
        Path(destination) / "stock_history_benchmark.csv", index=False
    )
