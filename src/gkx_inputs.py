"""Download public P12 inputs and parse monthly series with explicit units."""

import argparse
import csv
import hashlib
import json
import re
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

GOYAL = "https://docs.google.com/spreadsheets/d/1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ/export?format=xlsx"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
PUBLIC_SOURCES = {
    "goyal.xlsx": GOYAL,
    "ff5.zip": FRENCH + "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "momentum.zip": FRENCH + "F-F_Momentum_Factor_CSV.zip",
    "recession.csv": FRED + "USREC",
    "cpi.csv": FRED + "CPIAUCNS",
}
MACRO_COLUMNS = (
    "macro_dp",
    "macro_ep",
    "macro_bm",
    "macro_ntis",
    "macro_tbl",
    "macro_tms",
    "macro_dfy",
    "macro_svar",
)
REALIZED_COLUMNS = (
    "rf",
    "sp500_return",
    "mktrf",
    "smb",
    "hml",
    "rmw",
    "cma",
    "mom",
    "recession",
)


def _download(url, target):
    """Download atomically so retries never consume a partial input."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "FINM32800 P12 research pipeline"}
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            path = Path(temporary.name)
            try:
                while chunk := response.read(1024 * 1024):
                    temporary.write(chunk)
                temporary.flush()
                path.replace(target)
            finally:
                path.unlink(missing_ok=True)


def _dated(frame, column="date", fmt=None):
    result = frame.copy()
    result["date"] = (
        pd.to_datetime(result.pop(column), format=fmt)
        .dt.to_period("M")
        .dt.to_timestamp("M")
    )
    if result.date.isna().any() or result.date.duplicated().any():
        raise ValueError("Expected exactly one valid row per source month")
    return result.sort_values("date").reset_index(drop=True)


def _french_factors(path, columns):
    with zipfile.ZipFile(path) as archive:
        (filename,) = [
            name for name in archive.namelist() if name.lower().endswith(".csv")
        ]
        lines = archive.read(filename).decode("latin1").splitlines()
    rows = [
        row
        for row in csv.reader(lines)
        if row and re.fullmatch(r"\d{6}", row[0].strip())
    ]
    if not rows:
        raise ValueError(f"No monthly factor observations in {path.name}")
    frame = pd.DataFrame(rows, columns=["date", *columns])
    frame[list(columns)] = (
        frame[list(columns)].apply(pd.to_numeric).replace([-99.99, -999], np.nan) / 100
    )
    return _dated(frame, fmt="%Y%m")


def _fred_series(path, name):
    data = pd.read_csv(path, na_values=["."])
    data.columns = ["date", name]
    return _dated(data)


def _goyal_monthly(path):
    workbook = pd.read_excel(path, sheet_name="Monthly")
    workbook.columns = workbook.columns.str.strip().str.lower()
    date = pd.to_numeric(workbook["yyyymm"], errors="coerce").dropna().astype(int)
    d = workbook.loc[date.index].apply(pd.to_numeric, errors="coerce")
    dp = d["d12"].where(d.d12.gt(0)) / d["index"].where(d["index"].gt(0))
    ep = d["e12"].where(d.e12.gt(0)) / d["index"].where(d["index"].gt(0))
    return _dated(
        pd.DataFrame(
            {
                "date": date.astype(str),
                "macro_dp": np.log(dp),
                "macro_ep": np.log(ep),
                "macro_bm": d["b/m"],
                "macro_ntis": d.ntis,
                "macro_tbl": d.tbl,
                "macro_tms": d.lty - d.tbl,
                "macro_dfy": d.baa - d.aaa,
                "macro_svar": d.svar,
                "rf": d.rfree,
                "sp500_return": d.crsp_spvw,
            }
        ),
        fmt="%Y%m",
    )


def read_public(directory):
    """Read cached downloads and return monthly predictors, controls and CPI."""
    directory = Path(directory)
    monthly = _goyal_monthly(directory / "goyal.xlsx")
    ff5 = _french_factors(
        directory / "ff5.zip", ("mktrf", "smb", "hml", "rmw", "cma", "french_rf")
    )
    mom = _french_factors(directory / "momentum.zip", ("mom",))
    recession = _fred_series(directory / "recession.csv", "recession")
    for series in (ff5, mom, recession):
        monthly = monthly.merge(series, on="date", how="outer", validate="one_to_one")
    return monthly.sort_values("date").reset_index(drop=True), _fred_series(
        directory / "cpi.csv", "cpi"
    )


def public_coverage(monthly, first_return, first_oos="1987-01"):
    """Find the last consecutive month with training or evaluation inputs as applicable."""
    first = pd.Period(first_return, freq="M").to_timestamp("M")
    last = monthly.date.max()
    calendar = pd.date_range(first - pd.offsets.MonthEnd(1), last, freq="ME")
    data = (
        monthly.set_index("date").reindex(calendar).replace([np.inf, -np.inf], np.nan)
    )
    training = data[list(MACRO_COLUMNS)].shift().notna().all(axis=1) & data.rf.notna()
    evaluation = data[list(REALIZED_COLUMNS)].notna().all(axis=1)
    first_test = pd.Period(first_oos, freq="M").to_timestamp("M")
    available = training & ((data.index < first_test) | evaluation)
    covered = available.loc[first:].cummin()
    if not covered.any():
        raise ValueError(
            f"Public inputs do not cover the first return month {first:%Y-%m}"
        )
    return covered.index[covered][-1]


def fetch_public(directory, *, refresh=False):
    """Cache public files, output SHA-256s, and report coverage without authenticating."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for name, url in PUBLIC_SOURCES.items():
        path = directory / name
        if refresh or not path.exists():
            _download(url, path)
        receipts[name] = {
            "url": url,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    monthly, cpi = read_public(directory)
    monthly.to_parquet(directory / "monthly.parquet", index=False)
    cpi.to_parquet(directory / "cpi.parquet", index=False)
    date_info = {
        "latest_month_by_series": {
            col: monthly.loc[monthly[col].notna(), "date"].max().strftime("%Y-%m")
            for col in (*MACRO_COLUMNS, *REALIZED_COLUMNS, "french_rf")
        },
        "last_joint_public_return_month": public_coverage(monthly, "1957-03").strftime(
            "%Y-%m"
        ),
        "last_cpi_observation": cpi.loc[cpi.cpi.notna(), "date"]
        .max()
        .strftime("%Y-%m"),
    }
    manifest = {"sources": receipts, **date_info}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    """Run the public-data preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    print(json.dumps(fetch_public(args.directory, refresh=args.refresh), indent=2))


if __name__ == "__main__":
    main()
