"""Compare Jerry's archived tables, Ivonne's publication and the GKX paper."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from gkx_diagnostics import REFERENCE_FILE, TABLE_1  # noqa: E402
from gkx_exhibits import MODEL_ORDER  # noqa: E402

TABLE7 = {"Pred": "pred_pct", "Avg": "avg_pct", "SD": "sd_pct", "SR": "sharpe"}
TABLE8 = {
    "Max DD(%)": "max_log_drawdown_pct",
    "Max 1M loss(%)": "max_one_month_loss_pct",
    "Turnover(%)": "turnover_pct",
    "Mean ret.": "mean_ret_pct",
    "FF5+Mom α": "alpha_pct",
    "t(α)": "alpha_t",
    "R²": "r2_pct",
    "IR": "ir",
}
GROUPS = {"bm": "value", "inv": "investment", "op": "profitability", "mom": "momentum"}


def cell(table, keys, column):
    row = keys[0]
    if table == "01":
        return (
            {"All": "all", "Top 1,000": "top_1000", "Bottom 1,000": "bottom_1000"}[row],
            column,
            "r2_oos_pct",
        )
    if table == "03":
        return row, column, "dm"
    if table == "04":
        return "macro_" + row, column, "share_pct"
    if table == "05":
        if "/" in row:
            group, side = row.split("/")
            size, style = side.lower().split()
            row = "_".join([size, GROUPS[group], style])
        return row, column, "r2_oos_pct"
    if table == "07":
        decile = {"Low(L)": "1", "High(H)": "10"}.get(keys[1], keys[1])
        return decile, row, TABLE7[column]
    return row, column, TABLE8[keys[1]]


def compare(archive, publication, output):
    refs = (
        pd.read_csv(REFERENCE_FILE, dtype={"row": str})
        .set_index(["exhibit", "row", "model", "metric"])
        .published.to_dict()
    )
    for universe, values in TABLE_1.items():
        refs.update(
            {
                ("table_01", universe, m, "r2_oos_pct"): v
                for m, v in zip(MODEL_ORDER, values, strict=True)
            }
        )
    records = []
    with ZipFile(archive) as z:
        meta = json.loads(z.read("manifest.json"))
        for period in ("original", "update"):
            for number in ("01", "03", "04", "05", "07", "08"):
                exhibit = "table_" + number
                keys = {
                    "01": "universe",
                    "03": "row_model",
                    "04": "variable",
                    "05": "portfolio",
                    "07": "decile",
                    "08": "weighting",
                }
                frame = pd.read_csv(
                    publication / period / (exhibit + ".csv"), dtype={keys[number]: str}
                )
                index = (
                    [keys[number]]
                    if number == "04"
                    else [keys[number], "column_model" if number == "03" else "model"]
                )
                native = frame.set_index(index, verify_integrity=True)
                key_count = 2 if number in ("07", "08") else 1
                with z.open(f"{period}/{exhibit}.csv") as stream:
                    jerry = pd.read_csv(stream, dtype=str)
                with z.open(f"original/vs_paper/{exhibit}_published.csv") as stream:
                    printed = pd.read_csv(stream, dtype=str)
                jerry = jerry.set_index(
                    list(jerry.columns[:key_count]), verify_integrity=True
                )
                printed = printed.set_index(
                    list(printed.columns[:key_count]), verify_integrity=True
                )
                if not jerry.index.equals(printed.index) or not jerry.columns.equals(
                    printed.columns
                ):
                    raise ValueError(f"Archived table layout changed: {exhibit}")
                for key in jerry.index:
                    for column in jerry.columns:
                        paper = printed.at[key, column]
                        if pd.isna(paper):
                            continue
                        row, model, metric = cell(
                            number, key if isinstance(key, tuple) else (key,), column
                        )
                        if float(paper) != refs[exhibit, row, model, metric]:
                            raise ValueError(
                                f"Published reference mismatch: {exhibit}/{row}/{model}"
                            )
                        record = (
                            native.loc[row]
                            if number == "04"
                            else native.loc[(row, model)]
                        )
                        ivonne = record[model if number == "04" else metric]
                        raw = pd.to_numeric(jerry.at[key, column])
                        note = ""
                        if number == "05":
                            note = (
                                "Jerry archive uses zero. Ivonne uses the "
                                "prior portfolio mean."
                            )
                        if number == "08" and metric == "turnover_pct":
                            note = (
                                "Jerry archive full two-way; Ivonne displayed one-way"
                            )
                        if number == "03":
                            note = "Jerry and Ivonne use different HAC lag rules"
                        records.append(
                            dict(
                                period=period,
                                table=number,
                                row=row,
                                model=model,
                                metric=metric,
                                paper=float(paper) if period == "original" else None,
                                jerry_archive=raw,
                                ivonne_v4=ivonne,
                                jerry_minus_paper=raw - float(paper)
                                if period == "original" and not note
                                else None,
                                ivonne_minus_paper=ivonne - float(paper)
                                if period == "original"
                                else None,
                                comparable_ivonne_sensitivity=record.get(
                                    "zero_r2_oos_pct"
                                )
                                if number == "05"
                                else record.get("full_turnover_pct")
                                if metric == "turnover_pct"
                                else None,
                                archive_convention=note,
                            )
                        )
    frame = pd.DataFrame(records)
    if not all(len(part) == len(refs) for _, part in frame.groupby("period")):
        raise ValueError("Paper cell counts differ")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    print(
        meta["created_utc"],
        meta["archived_and_checked"],
        "checked model-years;",
        len(frame),
        "table cells;",
        output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--publication", type=Path, default=ROOT / "publication/p12")
    args = p.parse_args()
    compare(args.archive, args.publication, args.output)
