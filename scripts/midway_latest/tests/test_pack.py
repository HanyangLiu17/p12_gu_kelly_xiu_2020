"""Source coverage integration with 376 typed annual COPYs and two independently dated calendars."""

import csv
import datetime as dt
import os
import shutil
import sys
import zipfile
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if os.getenv("GKX_REPO"):
    sys.path.insert(0, str(Path(os.environ["GKX_REPO"]) / "src"))
import common, sources
from wrds_format import catalog


def test_native_pack_calendar(tmp_path, monkeypatch):
    for mod in (common, sources):
        monkeypatch.setattr(mod, "RUN", tmp_path)
    raw = tmp_path / "_data/transfers"
    inp = tmp_path / "_data/inputs"
    raw.mkdir(parents=True)
    inp.mkdir()
    monkeypatch.setattr(sources, "RAW", raw)
    monkeypatch.setattr(sources, "INPUT", inp)
    common.save(tmp_path / "run.json", {"asof": "2026-12-07"})
    common.set_clock("2026-12-07")
    public = os.environ.get("GKX_TEST_PUBLIC")
    if public:
        for f in Path(public).iterdir():
            shutil.copy2(f, inp / f.name)
    else:
        months = pd.period_range("1953-01", "2025-12", freq="M")
        g = pd.DataFrame({"yyyymm": months.strftime("%Y%m")})
        for k in [
            "d12",
            "e12",
            "index",
            "tbl",
            "b/m",
            "svar",
            "ntis",
            "lty",
            "baa",
            "aaa",
            "crsp_spvw",
        ]:
            g[k] = 1.0
        g.to_excel(inp / "goyal.xlsx", sheet_name="Monthly", index=False)
        for name, n in [("ff3", 4), ("ff5", 6), ("mom", 1)]:
            with zipfile.ZipFile(inp / (name + ".zip"), "w") as z:
                z.writestr(
                    "sample.csv",
                    "\n".join(
                        x.strftime("%Y%m") + (",1" * n)
                        for x in pd.period_range("1953-01", "2026-09", freq="M")
                    ),
                )
        for name, col, end in [
            ("usrec", "USREC", "2026-11"),
            ("cpi", "CPIAUCNS", "2026-10"),
        ]:
            m = pd.period_range("1913-01", end, freq="M")
            pd.DataFrame(
                {"date": m.to_timestamp(), col: 0 if col == "USREC" else 100}
            ).to_csv(inp / (name + ".csv"), index=False)
    common.save(
        raw / "public.json",
        {p.name: {"sha256": common.digest(p)} for p in inp.iterdir()},
    )
    queries, indexes = catalog()
    inv = {"asof": "2026-12-07", "annual": {}, "index": {}}
    all_days = pd.bdate_range(
        "1953-01-01", "2026-12-07"
    )  # artificial exchanges coincide in this fixture

    def write(q, y, rows, fields):
        stem = f"{q.prefix}_{y or 'index'}"
        dst = raw / (stem + ".csv")
        with dst.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([x[0] for x in fields])
            w.writerows(rows)
        first = y or q.first
        last = y or q.last
        common.save(
            raw / (stem + ".json"),
            {
                "fields": fields,
                "query": q.sql,
                "sha256": common.digest(dst),
                "rows": len(rows),
                "bytes": dst.stat().st_size,
                "lo": f"{first}-01-01",
                "hi": min(f"{last + 1}-01-01", "2026-12-08"),
            },
        )
        return stem

    dates_by = {y: d for y, d in all_days.to_series().groupby(all_days.year)}
    for q in queries:
        arr = []
        for y in q.years():
            dates = dates_by.get(y, [])
            yrend = min(pd.Timestamp(y, 12, 31), pd.Timestamp("2026-12-07"))
            months = pd.period_range(f"{y}-01", yrend.to_period("M"), freq="M")
            if q.name == "daily":
                fields = [("date", 1082), ("listed", 16)]
                rows = [(d.date(), "t") for d in dates]
            elif q.name == "monthly":
                fields = [("date", 1082), ("ret", 701), ("exchcd", 23)]
                rows = [
                    (d.end_time.date(), 0.01, 1)
                    for d in months
                    if d.end_time.date() <= yrend.date()
                ]
            elif q.name == "ccm":
                fields = [("linkdt", 1082), ("linkenddt", 1082)]
                rows = [("1950-01-01", "#GKX_NULL#")]
            elif q.name == "funda":
                fields = [("datadate", 1082)]
                rows = [
                    (d.end_time.date(),)
                    for d in months
                    if d.month == 12 and d.end_time.date() <= yrend.date()
                ]
            else:
                fields = [("datadate", 1082), ("rdq", 1082)]
                rows = [
                    (d.end_time.date(), (d + 2).end_time.date())
                    for d in months
                    if d.month % 3 == 0
                    and (d + 2).end_time.date() <= dt.date(2026, 12, 7)
                ]
            arr.append(write(q, y, rows, fields))
        inv["annual"][q.name] = arr
    q = indexes[0]
    inv["index"][q.name] = write(
        q,
        None,
        [(d.date(), 0.01) for d in all_days],
        [("date", 1082), ("mkt_ret", 701)],
    )
    common.save(raw / "inventory.json", inv)
    cutoff = sources.pack()
    assert (
        cutoff["train_end"],
        cutoff["report_end"],
        cutoff["closed_calendar_month"],
    ) == ("2026-01", "2025-12", "2026-11")
    audit = pd.read_csv(tmp_path / "coverage-months.csv").set_index("target")
    assert (
        "macro_dp" in audit.at["2026-02", "training_missing"]
        and "sp500_return" in audit.at["2026-01", "additional_report_missing"]
    )
    assert len(list((inp / "wrds").glob("*.parquet"))) == sum(
        len(q.years()) for q in queries
    )
