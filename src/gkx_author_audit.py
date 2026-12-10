"""Compare the prepared panel with complete months from the authors' public data."""

import argparse
import hashlib
import io
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from gkx_accounting_features import _ANNUAL_CORE, attach_accounts
from gkx_panel import CHARACTERISTICS

KEYS = ["target_date", "permno"]
SOURCE = "https://dachxiu.chicagobooth.edu/download/datashare.zip"


def _read_author_prefix(archive):
    """Read complete lines from the first DEFLATE member of the public ZIP."""
    raw = archive.read_bytes()
    header = struct.unpack_from("<4s5H3L2H", raw)
    signature, method = header[0], header[3]
    name_length, extra_length = header[-2:]
    name_end = 30 + name_length
    if (
        signature != b"PK\x03\x04"
        or method != 8
        or raw[30:name_end] != b"datashare.csv"
    ):
        raise ValueError("Expected datashare.csv as the first deflated member")
    content = zlib.decompressobj(-15).decompress(raw[name_end + extra_length :])
    source = pd.read_csv(io.BytesIO(content[: content.rindex(b"\n") + 1]))
    source["target_date"] = (
        pd.to_datetime(source.pop("DATE"), format="%Y%m%d")
        .dt.to_period("M")
        .dt.to_timestamp("M")
    )
    if not source.target_date.is_monotonic_increasing:
        raise ValueError("Author records must be sorted by month")
    complete = source.target_date.lt(source.target_date.max())
    return source.loc[complete], len(raw), hashlib.sha256(raw).hexdigest()


def _raw_asset_growth(panel, snapshot, cutoff):
    """Rebuild the assets ratio directly from date-valid Compustat records."""
    annual = pd.read_parquet(
        snapshot / "annual.parquet",
        columns=list(dict.fromkeys(["gvkey", "datadate", "rdq", "sic", *_ANNUAL_CORE])),
        filters=[("datadate", "<", cutoff)],
    )
    annual["gvkey"] = annual.gvkey.astype("string")
    annual["datadate"] = pd.to_datetime(annual.datadate)
    annual["rdq"] = pd.to_datetime(annual.rdq)
    invalid_rdq = annual["rdq"].notna() & annual["rdq"].lt(annual["datadate"])
    if invalid_rdq.any():
        annual.loc[invalid_rdq, "rdq"] = pd.NaT
    core = [name for name in _ANNUAL_CORE if name in annual]
    if core:
        annual = annual.loc[annual[core].notna().any(axis=1)]
    annual = annual.sort_values(["gvkey", "datadate"])
    position = annual.datadate.dt.year * 12 + annual.datadate.dt.month
    gap = position.groupby(annual.gvkey).diff().between(11, 13)
    prior = annual.groupby("gvkey")["at"].shift()
    annual["raw_growth"] = annual["at"].div(prior.where(prior.ne(0) & gap)).sub(1)
    links = pd.read_parquet(snapshot / "links.parquet")
    links["gvkey"] = links.gvkey.astype("string")
    links["linkdt"] = pd.to_datetime(links.linkdt).fillna(pd.Timestamp("1900-01-01"))
    links["linkenddt"] = pd.to_datetime(links.linkenddt)
    if "linktype" in links:
        links = links.loc[links.linktype.isin(["LC", "LU"])]
    if "linkprim" in links:
        links = links.loc[links.linkprim.isin(["P", "C"])]
    observed = attach_accounts(
        panel[["date", *KEYS]],
        links,
        "annual",
        annual[["gvkey", "datadate", "rdq", "raw_growth", "sic"]],
    )
    if not observed.annual_datadate.equals(panel.annual_datadate):
        raise ValueError(
            "The reconciliation used a different fiscal date from the panel"
        )
    return observed[[*KEYS, "raw_growth", "sic"]]


def audit(archive, prepared, snapshot, output, start="1957-03"):
    """Record stock coverage, monthly rank agreement, and selected raw definitions."""
    author, byte_count, checksum = _read_author_prefix(archive)
    author = author.loc[author.target_date.ge(pd.Period(start).to_timestamp("M"))]
    if author.empty:
        raise ValueError("The archive bytes contain no complete months after the start")
    first, last = author.target_date.min(), author.target_date.max()
    panel = pd.read_parquet(
        prepared / "panel.parquet",
        columns=[*KEYS, "date", "annual_datadate", "sic2", *CHARACTERISTICS],
        filters=[("target_date", ">=", first), ("target_date", "<=", last)],
    )
    joined = author.merge(
        panel,
        on=KEYS,
        how="outer",
        suffixes=("_author", "_local"),
        indicator=True,
        validate="1:1",
    )
    population = joined.groupby(["target_date", "_merge"], observed=True).size()
    pairs = joined.loc[joined._merge.eq("both")]
    paired_sic = pairs[["sic2_author", "sic2_local"]].dropna()
    by_month = list(pairs.groupby("target_date", sort=True))
    rank_rows = []
    for characteristic in CHARACTERISTICS:
        columns = [f"{characteristic}_{source}" for source in ("author", "local")]
        correlations = []
        for _, month in by_month:
            values = month[columns].replace([np.inf, -np.inf], np.nan).dropna()
            if len(values) > 2 and values.nunique().min() > 1:
                correlations.append(values.rank().corr().iloc[0, 1])
        rank_rows.append(
            {
                "characteristic": characteristic,
                "comparable_months": len(correlations),
                "median_monthly_spearman": (
                    np.median(correlations) if correlations else np.nan
                ),
            }
        )
    ranks = pd.DataFrame(rank_rows)
    raw = _raw_asset_growth(panel, snapshot, last)
    definition = pairs[[*KEYS, "agr_author", "sic2_author"]].merge(raw, on=KEYS)
    growth = (
        definition[["agr_author", "raw_growth"]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    growth = growth.loc[growth.raw_growth.ne(-1)]
    computed = growth.raw_growth.to_numpy()
    actual = growth.agr_author.to_numpy()
    candidates = {
        "assets_current_over_prior_minus_one": computed,
        "negative_assets_growth": -computed,
        "assets_prior_over_current_minus_one": 1 / (1 + computed) - 1,
        "assets_prior_over_current": 1 / (1 + computed),
    }
    sic_from_accounts = pd.to_numeric(definition.sic, errors="coerce").floordiv(100)
    sic_available = definition.sic2_author.notna() & sic_from_accounts.notna()
    compustat_sic_agreement = definition.sic2_author[sic_available].eq(
        sic_from_accounts[sic_available]
    )
    report = {
        "source": SOURCE,
        "compressed_byte_range": [0, byte_count - 1],
        "sha256": checksum,
        "first_month": first.strftime("%Y-%m"),
        "last_month": last.strftime("%Y-%m"),
        "author_rows": len(author),
        "local_rows": len(panel),
        "matched_rows": len(pairs),
        "matched_author_pct": 100 * len(pairs) / len(author),
        "crsp_sic_paired_rows": len(paired_sic),
        "crsp_sic_matching_pct": 100
        * paired_sic.sic2_author.eq(paired_sic.sic2_local).mean(),
        "compustat_sic_paired_rows": int(sic_available.sum()),
        "compustat_sic_matching_pct": (
            100 * compustat_sic_agreement.mean()
            if len(compustat_sic_agreement)
            else None
        ),
        "features_with_comparable_ranks": int(ranks.comparable_months.gt(0).sum()),
        "features_above_0_95": int(ranks.median_monthly_spearman.ge(0.95).sum()),
        "asset_growth_paired_rows": len(growth),
        "asset_growth_exact_match_rates": {
            name: float(np.isclose(actual, prediction, rtol=1e-4, atol=1e-5).mean())
            for name, prediction in candidates.items()
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    population.unstack(fill_value=0).to_csv(output / "author_population.csv")
    ranks.to_csv(output / "author_ranks.csv", index=False)
    (output / "author_crosscheck.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "prepared", "snapshot", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
