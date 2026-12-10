"""Read small forecast metadata and acquisition receipts on demand on the login node."""

import csv
import math
from pathlib import Path

from catalog import manifest, read, sha
from trials import request_paths
from workspace import existing_json


def campaign_score(run, year, model):
    """Pool already-published monthly loss sums over the selected return year."""
    path = run / "scores-monthly.csv"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["model"] == model and r["date"].startswith(str(year) + "-")
        ]
    if not rows:
        return None
    zero = sum(float(r["zero_sse"]) for r in rows)
    sse = sum(float(r["sse"]) for r in rows)
    return dict(
        months=len(rows),
        rows=sum(int(r["n"]) for r in rows),
        r2_percent=100 * (1 - sse / zero) if zero else None,
    )


def forecasts(project, payload):
    from legacy_staging import check_model

    from gkx.models import MODEL_NAMES, model_grid

    year, model, profile = payload["year"], payload["model"], payload["profile"]
    if (
        type(year) is not int
        or not 1900 <= year <= 2200
        or model not in MODEL_NAMES
        or profile not in ("midway", "strict")
    ):
        raise ValueError("Select a forecast year, model and profile.")
    selected = project.source(payload["source"]) if payload.get("source") else None
    groups, seen = {}, set()

    def record(folder, origin, context, snapshot=None, marker=None, oos=None):
        if selected and snapshot and selected["id"] != snapshot:
            return
        file = folder / "fit.json"
        if not file.is_file() or file.resolve() in seen:
            return
        try:
            if (
                marker
                and existing_json(folder.parent / "complete.json", {}).get("signature")
                != marker
            ):
                return
            check_model(folder, year, model)
            meta = read(file)
            if meta["profile"] != profile or (
                selected and meta["debug"] != selected["debug"]
            ):
                return
            defaults = {
                tuple(sorted(p.items()))
                for p in model_grid(model, profile, meta["debug"])
            }
            bucket = groups.setdefault(
                context,
                {
                    "origin": origin,
                    "context": context,
                    "snapshot": snapshot,
                    "default_total": len(defaults),
                    "rows": [],
                },
            )
            for score in meta["validation_scores"]:
                loss = score["validation_mse"]
                if math.isfinite(loss):
                    p = score["params"]
                    bucket["rows"].append(
                        dict(
                            params=p,
                            mse=loss,
                            default=tuple(sorted(p.items())) in defaults,
                            selected=p == meta["selected"],
                            oos=oos if p == meta["selected"] else None,
                            path=str(file),
                        )
                    )
            seen.add(file.resolve())
        except (KeyError, TypeError, ValueError, OSError):
            return

    for f in request_paths(project.spool):
        s = read(f)
        if (s["year"], s["model"], s["profile"]) != (year, model, profile):
            continue
        result = existing_json(f.parent / "finished.json")
        if result:
            record(
                Path(result["path"]),
                "Console trials",
                f"{s['science'][:12]} · seed {s['seed']} · {s['snapshot'][:12]}",
                s["snapshot"],
                result["signature"],
                result.get("oos"),
            )
    for run in project.campaigns():
        ready = existing_json(run / "ready.json", {})
        source = ready.get("models", {}).get(model)
        if source:
            mf = Path(ready["snapshot"]) / "manifest.json"
            sid = sha(mf) if mf.is_file() else None
            realized = campaign_score(run, year, model)
            for p, sig in [
                (source["path"], source["signature"]),
                (ready["experiment"], ready["signature"]),
            ]:
                record(
                    Path(p) / "years" / str(year) / model,
                    "Published campaign",
                    str(run),
                    sid,
                    sig,
                    realized,
                )
    # Old trees have no authoritative link to a selected snapshot. Display each fit separately.
    for workspace in dict.fromkeys(
        [
            project.base,
            *(r.parent for r in project.repositories() if r.parent != project.space),
        ]
    ):
        for mode in ("real", "debug"):
            base = workspace / "_output" / mode / profile
            for pattern in (
                f"years/{year}/{model}/fit.json",
                f"spec-*/years/{year}/{model}/fit.json",
                f"years/.{year}-*/{year}/{model}/fit.json",
            ):
                for f in base.glob(pattern):
                    origin = (
                        "Unpublished legacy fit"
                        if any(x.startswith(f".{year}-") for x in f.parts)
                        else "Historical fit"
                    )
                    record(f.parent, origin, str(f.parent))
    limit = 30
    page = max(0, int(payload.get("page", 0)))
    result = []
    for group in groups.values():
        rows = sorted(group.pop("rows"), key=lambda s: s["mse"])
        result.append(
            dict(
                group,
                count=len(rows),
                best=rows[0] if rows else None,
                defaults_scored=len(
                    {tuple(sorted(r["params"].items())) for r in rows if r["default"]}
                ),
                rows=rows[page * limit : (page + 1) * limit],
            )
        )
    return {"groups": result, "page": page, "size": limit}


# Provider, observation key, research use, on-disk file pattern, observed-coverage fields.
SOURCES = [
    (
        "CRSP CIZ monthly + S&P membership",
        "PERMNO × month",
        "Returns, size, index membership and forecast labels",
        "wrds/monthly_*.parquet",
        ("monthly",),
    ),
    (
        "CRSP CIZ daily",
        "PERMNO × session",
        "Volatility, liquidity and trading measures",
        "wrds/daily_*.parquet",
        ("daily_listed",),
    ),
    (
        "CRSP equal-weight index",
        "Trading date",
        "Daily market adjustment for stock signals",
        "market_daily.parquet",
        ("ewindex_ciz", "ewindex"),
    ),
    (
        "CCM link history",
        "GVKEY × PERMNO × interval",
        "Link security returns to financial statements",
        "wrds/ccm_*.parquet",
        ("CCM_effective_through",),
    ),
    (
        "Compustat annual",
        "GVKEY × fiscal end",
        "Lagged annual balance sheet and income variables",
        "wrds/funda_*.parquet",
        ("funda",),
    ),
    (
        "Compustat quarterly",
        "GVKEY × fiscal end",
        "Quarterly accounting and dated earnings signals",
        "wrds/fundq_*.parquet",
        ("fundq",),
    ),
    (
        "Welch–Goyal",
        "Calendar month",
        "Eight macro predictors and S&P total return",
        "goyal.xlsx",
        (
            "macro_dp",
            "macro_ep",
            "macro_bm",
            "macro_ntis",
            "macro_tbl",
            "macro_tms",
            "macro_dfy",
            "macro_svar",
            "sp500_return",
        ),
    ),
    (
        "Kenneth French · three factors",
        "Calendar month",
        "Risk-free rate for excess returns",
        "ff3.zip",
        ("rf",),
    ),
    (
        "Kenneth French · five factors",
        "Calendar month",
        "Risk adjustment for portfolio exhibits",
        "ff5.zip",
        ("mktrf", "smb", "hml", "rmw", "cma"),
    ),
    (
        "Kenneth French · momentum",
        "Calendar month",
        "Momentum factor for performance attribution",
        "mom.zip",
        ("mom",),
    ),
    (
        "FRED CPIAUCNS",
        "Calendar month",
        "Price-level adjustment for accounting characteristics",
        "cpi.csv",
        ("CPIAUCNS",),
    ),
    (
        "FRED USREC",
        "Calendar month",
        "Recession shading in Figure 9",
        "usrec.csv",
        ("recession",),
    ),
]


def lineage(project):
    rows = []
    bases = dict.fromkeys(
        [
            *(r / "_data" for r in project.campaigns()),
            project.data,
            project.base / "_data",
        ]
    )
    for data in bases:
        if data.name == "inputs":
            data = data.parent
        inputs = data / "inputs"
        if not inputs.is_dir():
            continue
        coverage = existing_json(data.parent / "coverage.json", {})
        last = coverage.get("last_observed", {})
        inventory = existing_json(data / "transfers/inventory.json", {})
        receipts = existing_json(data / "transfers/public.json", {})
        for name, key, use, pattern, columns in SOURCES:
            files = sorted(inputs.glob(pattern))
            receipt = receipts.get(pattern, {})
            example = files[-1] if files else None
            stem = None
            if example and pattern.startswith("wrds/"):
                stem = example.stem
            elif pattern == "market_daily.parquet":
                stem = inventory.get("index", {}).get(coverage.get("index"))
            if stem and Path(stem).name == stem:
                receipt = existing_json(data / "transfers" / (stem + ".json"), {})

            rows.append(
                dict(
                    source=name,
                    key=key,
                    use=use,
                    root=str(data),
                    path=str(inputs / pattern),
                    files=len(files),
                    bytes=sum(p.stat().st_size for p in files),
                    example=str(files[-1]) if files else None,
                    observed={k: last[k] for k in columns if k in last},
                    retrieved=receipt.get("retrieved_utc"),
                    receipt_file=stem + ".csv" if stem else pattern,
                    receipt_rows=receipt.get("rows"),
                    digest=receipt.get("sha256"),
                    transfers=str(data / "transfers"),
                )
            )
    return rows


def inspect_snapshot(project, ident):
    import pyarrow.parquet as pq

    src = project.source(ident)
    path = Path(src["path"])
    meta = manifest(path / "manifest.json")
    result = []
    for name, expected in meta["sha256"].items():
        f = path / name
        footer = pq.read_metadata(f) if f.suffix == ".parquet" else None
        result.append(
            dict(
                name=name,
                bytes=f.stat().st_size,
                rows=footer.num_rows if footer else None,
                groups=footer.num_row_groups if footer else None,
                sha256=expected,
            )
        )
    return dict(
        source=meta["source"],
        files=result,
        observed=meta.get("last_nonmissing_public_month", {}),
        partition_count=len(meta.get("WRDS_partitions", {})),
        path=str(path),
    )
