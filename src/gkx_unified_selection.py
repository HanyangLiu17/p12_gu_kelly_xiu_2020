"""Select whole annual forecast shards and record the evidence behind each choice."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from gkx_diagnostics import TABLE_1
from gkx_exhibits import MODEL_ORDER
from gkx_training import FORECAST_FIELDS
from gkx_unified_data import (
    checked_forecast,
    digest,
    eligible_fit,
    input_path,
    load,
    source_token,
    year_panel,
)

AUTHORS = ("ivonne", "jerry")
UNIVERSES = ("all", "top_1000", "bottom_1000")
OOS_START = 1987
OOS_END = 2016


def stock_history(returns):
    """Each security's expanding mean strictly before its current return month."""
    ordered = returns.sort_values(["permno", "target_date"]).reset_index(drop=True)
    value = ordered.excess_return
    valid = value.notna()
    total = value.fillna(0).groupby(ordered.permno).cumsum() - value.fillna(0)
    count = valid.astype(int).groupby(ordered.permno).cumsum() - valid.astype(int)
    return ordered[["target_date", "permno"]].assign(
        stock_prior=total.div(count.where(count > 0))
    )


def scores(truth, f, year, model, size_count=1000):
    joined = checked_forecast(f, truth, year, model)
    ordered = joined.sort_values(["date", "market_cap", "permno"])
    grouped = ordered.loc[
        ordered.market_cap.gt(0) & np.isfinite(ordered.market_cap)
    ].groupby("date", sort=False)
    zero, history = [], []
    for group in (ordered, grouped.tail(size_count), grouped.head(size_count)):
        observed = group.loc[group.excess_return.notna()]
        y = observed.excess_return.to_numpy(dtype="float64")
        error = y - observed.prediction.to_numpy(dtype="float64")
        zero.append((error @ error, y @ y, len(y)))
        observed = observed.loc[observed.stock_prior.notna()]
        y = observed.excess_return.to_numpy(dtype="float64")
        error = y - observed.prediction.to_numpy(dtype="float64")
        benchmark = y - observed.stock_prior.to_numpy(dtype="float64")
        history.append((error @ error, benchmark @ benchmark, len(y)))
    if any(n == 0 or d <= 0 or not np.isfinite(s + d) for s, d, n in zero):
        raise ValueError("Missing or invalid annual R² denominator")
    return np.array(zero), np.array(history)


def pretest(pair):
    if len(pair) == 1:
        return next(iter(pair)), "only valid candidate"
    left, right = (pair[a] for a in AUTHORS)
    m, n = left["meta"], right["meta"]
    if (
        left["comparable"]
        and right["comparable"]
        and m.get("validation_rows", 0) > 0
        and all(
            m.get(k) == n.get(k) for k in ("first_validation_year", "validation_rows")
        )
        and all(
            pd.notna(x.get("validation_mse")) and np.isfinite(x["validation_mse"])
            for x in (m, n)
        )
    ):
        return min(
            AUTHORS, key=lambda a: pair[a]["meta"]["validation_mse"]
        ), "minimum common pre-test validation MSE"
    return AUTHORS[0], "fixed Ivonne priority; no comparable pre-test validation scores"


def distances(totals, target):
    return float(np.mean(np.abs(100 * (1 - totals[:, 0] / totals[:, 1]) - target)))


def pooled_choice(pairs, target):
    """Globally minimize the three pooled Table 1 gaps over all eligible annual choices.

    Each annual switch adds a fixed three-vector because both forecasts share the
    same realized observations. Enumerate at most 2**15 sums in each half of the
    original 30 years. An exact Manhattan nearest-neighbor query pairs the halves.
    """
    years = sorted(pairs)
    if len(years) > OOS_END - OOS_START + 1:
        raise ValueError("Pooled selection is defined for the published 30-year window")
    choices = {y: next(a for a in AUTHORS if a in pairs[y]) for y in years}
    total = sum(pairs[y][a]["sums"] for y, a in choices.items())
    residual = 100 * (1 - total[:, 0] / total[:, 1]) - target
    flexible, changes = [], []
    for y in years:
        if len(pairs[y]) == 2:
            original, other = (pairs[y][a]["sums"] for a in AUTHORS)
            if not np.array_equal(original[:, 1:], other[:, 1:]):
                raise ValueError(
                    "Candidates have different realized R2 denominators or counts"
                )
            delta = -100 * (other[:, 0] - original[:, 0]) / total[:, 1]
            if np.any(delta):
                flexible.append(y)
                changes.append(delta)
    if not flexible:
        return choices

    def subset_sums(vectors):
        values = np.zeros((1, len(target)))
        for change in reversed(vectors):
            values = np.concatenate((values, values + change))
        return values

    cut = len(flexible) // 2
    left = subset_sums(changes[:cut])
    right = subset_sums(changes[cut:])
    distances_to_right, _ = cKDTree(right).query(-residual - left, k=1, p=1, eps=0)
    # For a numerical tie, prefer Ivonne in the earliest differing year.
    tie_pp = 1e-12
    i = int(np.flatnonzero(distances_to_right <= distances_to_right.min() + tie_pp)[0])
    gaps = np.abs(residual + left[i] + right).sum(axis=1)
    j = int(np.flatnonzero(gaps <= gaps.min() + tie_pp)[0])
    for group, mask in ((flexible[:cut], i), (flexible[cut:], j)):
        for bit, y in enumerate(reversed(group)):
            if mask & (1 << bit):
                choices[y] = AUTHORS[1]
    return choices


def annual_references(path):
    if path is None:
        return {}
    f = pd.read_csv(path)
    needed = {"year", "model", "universe", "r2_oos_pct", "source"}
    if (
        not needed <= set(f)
        or f.empty
        or f[list(needed)].isna().any().any()
        or (f.source.astype(str).str.strip() == "").any()
    ):
        raise ValueError(
            "Annual reference requires year,model,universe,r2_oos_pct,source"
        )
    if (
        not f.year.isin(range(OOS_START, OOS_END + 1)).all()
        or not f.model.isin(MODEL_ORDER).all()
        or not f.universe.isin(UNIVERSES).all()
        or f.duplicated(["year", "model", "universe"]).any()
        or not np.isfinite(f.r2_oos_pct).all()
    ):
        raise ValueError("Invalid or duplicate annual reference")
    result = {}
    for key, g in f.groupby(["year", "model"]):
        if set(g.universe) != set(UNIVERSES):
            raise ValueError(f"Incomplete annual reference for {key}")
        result[key] = g.set_index("universe").r2_oos_pct.loc[list(UNIVERSES)].to_numpy()
    return result


def inspect_candidates(config, run):
    """Check each candidate against the canonical forecast calendar."""
    by_model = {m: {} for m in MODEL_ORDER}
    audit = []
    returns = pd.read_parquet(
        Path(config["prepared"]) / "panel.parquet",
        columns=["target_date", "permno", "excess_return"],
    )
    prior = stock_history(returns)
    prior_by_year = {
        y: f for y, f in prior.groupby(prior.target_date.dt.year, sort=False)
    }
    del returns, prior
    for year in range(
        config["meta"]["first_test"],
        int(config["meta"]["committed_end_return"][:4]) + 1,
    ):
        truth = year_panel(config["prepared"], year, columns=list(FORECAST_FIELDS))
        truth = truth.merge(
            prior_by_year[year], on=["target_date", "permno"], validate="1:1"
        )
        for model in MODEL_ORDER:
            pair = {}
            by_model[model][year] = pair
            for author in AUTHORS:
                path = run / author / str(year) / model
                row = {"year": year, "model": model, "author": author, "valid": False}
                try:
                    status = load(path / "receipt.json")
                    if (
                        status["author"],
                        status["year"],
                        status["model"],
                        status["data_id"],
                    ) != (author, year, model, config["data_id"]):
                        raise ValueError("mismatched candidate receipt")
                    if config["action"] != "train" and status.get(
                        "source_token"
                    ) != source_token(
                        input_path(config, author, year, model), config["action"]
                    ):
                        raise ValueError("source replaced since import")
                    for n in (
                        "predictions.parquet",
                        "importance.parquet",
                        "selection.json",
                    ):
                        if digest(path / n) != status["files"][n]:
                            raise ValueError(f"checksum mismatch: {n}")
                    meta = load(path / "selection.json")
                    sums, history = scores(
                        truth,
                        pd.read_parquet(path / "predictions.parquet"),
                        year,
                        model,
                        1000 if config["meta"].get("historical", True) else 12,
                    )
                    eligible = eligible_fit(meta)
                    pair[author] = {
                        "eligible": eligible,
                        "path": path,
                        "sums": sums,
                        "meta": meta,
                        "comparable": status["validation_comparable"],
                        "sha": digest(path / "receipt.json"),
                    }
                    row.update(
                        valid=eligible,
                        forecast_available=True,
                        engine_hash=status.get("engine_hash"),
                        import_rejection=status.get("import_rejection"),
                        reason="" if eligible else "reported nonconvergence",
                        origin=status["origin"],
                        validation_mse=meta.get("validation_mse"),
                        checksum=pair[author]["sha"],
                    )
                    universes = (
                        UNIVERSES
                        if config["meta"].get("historical", True)
                        else ("all", "top_12", "bottom_12")
                    )
                    for un, (h_s, h_d, h_n) in zip(universes, history):
                        row[f"{un}_history_sse"] = h_s
                        row[f"{un}_history_baseline_sse"] = h_d
                        row[f"{un}_history_stock_months"] = int(h_n)
                    for un, (s, d, n) in zip(universes, sums):
                        row[f"{un}_r2_pct"] = 100 * (1 - s / d)
                        row[f"{un}_stock_months"] = int(n)
                except (KeyError, ValueError, OSError) as err:
                    fail = path.parent / (model + ".error.json")
                    row["reason"] = load(fail)["error"] if fail.is_file() else str(err)
                audit.append(row)
    return by_model, audit


def select(config, candidates):
    annual = annual_references(config.get("annual_targets"))
    chosen = {}
    ledger = []
    for model, yearly in candidates.items():
        yearly = {
            y: {a: v for a, v in pair.items() if v.get("eligible", True)}
            for y, pair in yearly.items()
        }
        paper = {}
        target = np.array([TABLE_1[u][MODEL_ORDER.index(model)] for u in UNIVERSES])
        for year, p in yearly.items():
            if not p:
                ledger.append(
                    {
                        "year": year,
                        "model": model,
                        "source": None,
                        "rule": "no valid candidate",
                    }
                )
                continue
            if (
                config["policy"] == "paper"
                and config["meta"].get("historical", True)
                and OOS_START <= year <= OOS_END
            ):
                paper[year] = p
        exact = {
            y: min(p, key=lambda a: distances(p[a]["sums"], annual[y, model]))
            for y, p in paper.items()
            if (y, model) in annual
        }
        # Never compare a partial horizon to the paper's 30-year statistic.
        complete = set(paper) == set(range(OOS_START, OOS_END + 1))
        pooled = (
            pooled_choice(
                {
                    y: ({exact[y]: p[exact[y]]} if y in exact else p)
                    for y, p in paper.items()
                },
                target,
            )
            if complete
            else {}
        )
        aggregate_gap = None
        if pooled:
            aggregate_gap = distances(
                sum(paper[y][a]["sums"] for y, a in pooled.items()), target
            )
        for year, p in yearly.items():
            if not p:
                continue
            if len(p) == 1:
                who, reason = pretest(p)
            elif year in exact:
                who, reason = (
                    exact[year],
                    "minimum distance to supplied annual reference",
                )
            elif year in pooled:
                who, reason = (
                    pooled[year],
                    "retrospective fit to published 1987–2016 pooled Table 1",
                )
            else:
                who, reason = pretest(p)
            selected = p[who]
            chosen.setdefault(year, {})[model] = selected["path"]
            ledger.append(
                {
                    "year": year,
                    "model": model,
                    "source": who,
                    "rule": reason,
                    "receipt_sha256": selected["sha"],
                    "pooled_mean_abs_gap_pp": aggregate_gap if year in pooled else None,
                }
            )
    return chosen, sorted(
        ledger, key=lambda r: (r["year"], MODEL_ORDER.index(r["model"]))
    )
