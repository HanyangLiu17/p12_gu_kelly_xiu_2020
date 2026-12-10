"""Collect both implementations' exhibits and reconcile their pooled Table 1 scores."""

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from catalogue import write_catalogue
from filelock import FileLock
from handoff import ROOT, TABLES, audit
from monthly import compare

UNIVERSES = {"All": "all", "Top 1,000": "top_1000", "Bottom 1,000": "bottom_1000"}


def table1(frame):
    return (
        frame.rename(columns={frame.columns[0]: "universe"})
        .melt(id_vars="universe", var_name="model", value_name="jerry_r2_pct")
        .replace({"universe": UNIVERSES})
    )


def load_status(path):
    if not path:
        return {}, None
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    rows = {}
    if text.lstrip().startswith("{"):
        snapshot = json.loads(text)
        if "tasks" in snapshot and "controller_poll_utc" in snapshot:
            for key, record in snapshot["tasks"].items():
                year, model = key.split("/")
                rows[int(year), model] = {
                    "ledger": record["state"],
                    "job": record.get("job"),
                    "reason": record.get("reason"),
                }
            return rows,snapshot["controller_poll_utc"]
        jobs = {
            j["job"]: j["state"] for j in (snapshot.get("slurm") or {}).get("jobs", [])
        }
        for row in snapshot["model_years"]:
            key = int(row["year"]), row["model"]
            if key in rows:
                raise ValueError(f"Duplicate live model-year {key}")
            job = row.get("job")
            state = row["state"]
            if state in ("SUBMITTED", "INTENT", "UNKNOWN"):
                state = jobs.get(str(job), state)
            rows[key] = dict(
                ledger=state,
                job=job,
                reason=row.get("detail"),
                decision=row["decision"],
                replay=row["replay_status"],
                source=row["source"],
            )
        return rows, snapshot["observed_utc"]
    for y, names in re.findall(r"^\s*(\d{4}):\s*\d+/13\s+([^\r\n]+)", text, re.M):
        for m in names.split(", "):
            rows[int(y), m.strip()] = {"ledger": "DONE"}
    for y, m, why, job in re.findall(
        r"^(\d{4})/(\w+) BLOCKED (.*?); see logs/[^\r\n]*?-(\d+)\.log", text, re.M
    ):
        rows[int(y), m] = {"ledger": "BLOCKED", "job": job, "reason": why}
    for y, m, job, state in re.findall(
        r"^(\d{4})/(\w+) (\d+) \S+ (RUNNING|PENDING|CONFIGURING|COMPLETING)", text, re.M
    ):
        rows[int(y), m] = {"ledger": state, "job": job}
    stamp = re.search(r"Last poll: ([^\r\n]+)", text)
    return rows, stamp.group(1) if stamp else None


def interim(archive, jerry, comparison, live_status):
    read_csv = lambda name: pd.read_csv(archive.open(name))
    manifest = json.loads(archive.read("manifest.json"))
    coverage = read_csv("coverage.csv").set_index(
        ["year", "model"], verify_integrity=True
    )
    fits = read_csv("model_parameters.csv").set_index(
        ["year", "model"], verify_integrity=True
    )
    inv = read_csv("model_archive.csv").set_index(
        ["year", "model"], verify_integrity=True
    )
    scores = read_csv("validation_scores.csv")
    winners = scores[scores.chosen].set_index(["year", "model"], verify_integrity=True)
    minima = scores.groupby(["year", "model"]).validation_mse.min()
    idx = fits.index
    if not winners.index.sort_values().equals(
        idx.sort_values()
    ) or not inv.index.sort_values().equals(idx.sort_values()):
        raise ValueError("Fit, archive, and validation winner keys differ")
    np.testing.assert_allclose(fits.validation_mse, minima.loc[idx], rtol=1e-10)
    if not (
        winners.loc[idx].parameters.map(json.loads)
        == fits.selected_json.map(json.loads)
    ).all():
        raise ValueError("Selected parameters differ from winner file")
    if (
        len(idx) != manifest["archived_and_checked"]
        or coverage.used.sum() != manifest["verified_forecasts"]
        or not inv[["archived", "pickle_structure", "params_ok"]].all().all()
    ):
        raise ValueError("Archive inventory disagrees with manifest")
    states, asof = load_status(live_status)
    rows = []
    for (year, model), c in coverage.iterrows():
        key = (year, model)
        live = states.get(key, {})
        state = live.get("ledger", c.ledger_state)
        opt = {}
        if key in fits.index and model in ("ENet", "GLM"):
            opt = json.loads(fits.at[key, "optimizer"])
        if live.get("source") == "repair" and live.get("decision") == "accept":
            action = "refresh export with accepted repair"
        elif live.get("decision") == "inspect":
            action = "inspect repair receipt or replay"
        elif opt.get("converged") is False:
            action = "refit selected solver"
        elif state == "BLOCKED":
            action = "diagnose and repair"
        elif state in ("SUBMITTED", "PENDING", "RUNNING"):
            action = "monitor existing job"
        elif state == "DONE" and not c.used:
            action = "refresh table export"
        elif c.used:
            action = "available in table export"
        else:
            action = "inspect ledger"
        rows.append(
            dict(
                year=year,
                model=model,
                state_at_table_export=c.ledger_state,
                forecast_in_export=c.used,
                optimizer_converged=opt.get("converged"),
                iterations=opt.get("iterations"),
                latest_known_state=state,
                latest_decision=live.get("decision"),
                latest_replay=live.get("replay"),
                job=live.get("job"),
                reason=live.get("reason"),
                action=action,
            )
        )
    work = pd.DataFrame(rows)
    work.to_csv(comparison / "model_year_status.csv", index=False)
    stock = pd.read_csv(
        archive.open("audit/stock_losses.csv.gz"),
        compression="gzip",
        parse_dates=["date"],
    )
    stock["universe"] = stock.universe.map(UNIVERSES)
    if (
        stock[["date", "model", "universe", "n", "sse", "zero_sse"]].isna().any().any()
        or stock.duplicated(["date", "model", "universe"]).any()
        or (stock[["n", "sse", "zero_sse"]] < 0).any().any()
    ):
        raise ValueError("Invalid or duplicate monthly sufficient statistics")
    stock["year"] = stock.date.dt.year
    annual = stock.groupby(["year", "model", "universe"], as_index=False).agg(
        stock_months=("n", "sum"),
        sse=("sse", "sum"),
        zero_sse=("zero_sse", "sum"),
        months=("date", "nunique"),
    )
    annual["r2_pct"] = 100 * (1 - annual.sse / annual.zero_sse.replace(0, np.nan))
    annual.to_csv(comparison / "jerry_annual_accuracy.csv", index=False)
    all_scores = []
    for period in ("original", "update"):
        target = jerry / period
        target.mkdir()
        win = json.loads(archive.read(period + "/window.json"))
        observed = stock[
            stock.date.between(
                pd.Timestamp(win["lo"], 1, 1), pd.Period(win["end"], freq="M").end_time
            )
        ]
        expected = pd.period_range(f"{win['lo']}-01", win["end"], freq="M")
        for n in TABLES:
            for suffix in (".csv", "_counts.csv"):
                name = f"table_{n:02d}{suffix}"
                (target / name).write_bytes(archive.read(period + "/" + name))
        (target / "window.json").write_bytes(archive.read(period + "/window.json"))
        (jerry / (period + ".pdf")).write_bytes(archive.read(period + ".pdf"))
        sums = observed.groupby(["model", "universe"], as_index=False).agg(
            jerry_stock_months=("n", "sum"),
            jerry_sse=("sse", "sum"),
            jerry_zero_sse=("zero_sse", "sum"),
            jerry_months=("date", "nunique"),
        )
        tab = table1(pd.read_csv(target / "table_01.csv"))
        tab = tab.merge(
            sums, on=["universe", "model"], how="left", validate="one_to_one"
        )
        valid = tab.jerry_r2_pct.notna()
        recomputed = 100 * (
            1 - tab.jerry_sse / tab.jerry_zero_sse.where(tab.jerry_zero_sse > 0)
        )
        np.testing.assert_allclose(
            tab.loc[valid, "jerry_r2_pct"], recomputed[valid], atol=1e-9
        )
        if not tab.loc[valid, "jerry_months"].eq(len(expected)).all():
            raise ValueError("Published a partial window as complete")
        affected = (
            work[
                work.year.between(win["lo"], expected[-1].year)
                & work.optimizer_converged.eq(False)
            ]
            .groupby("model")
            .size()
        )
        tab["jerry_unconverged_selected_fits"] = (
            tab.model.map(affected).fillna(0).astype(int)
        )
        all_scores.append(tab.assign(period=period))
    if "all13/window.json" in archive.namelist():
        extra = jerry / "all13"
        extra.mkdir()
        for n in TABLES:
            for suffix in (".csv", "_counts.csv"):
                name = f"table_{n:02d}{suffix}"
                (extra / name).write_bytes(archive.read("all13/" + name))
        (extra / "window.json").write_bytes(archive.read("all13/window.json"))
        (jerry / "all13.pdf").write_bytes(archive.read("all13.pdf"))
    for name in (
        "model_parameters.csv",
        "validation_scores.csv",
        "model_archive.csv",
        "coverage.csv",
        "manifest.json",
    ):
        (jerry / name).write_bytes(archive.read(name))
    return pd.concat(all_scores), dict(
        type="interim",
        created_utc=manifest["created_utc"],
        status_asof=asof,
        ledger_done_at_export=manifest["ledger_done"],
        profile=manifest["profile"],
        signature=manifest["signature"],
        source=manifest["source_head"],
        panel_sha256=manifest["snapshot_hashes"]["panel.parquet"],
    )


def collect(ivonne, jerry_input, output, handoff=None, status=None, costs=None):
    output = output.resolve()
    for inp in (ivonne, jerry_input, handoff, status, costs):
        if inp is not None and (
            output == inp.resolve()
            or output in inp.resolve().parents
            or inp.resolve() in output.parents
        ):
            raise ValueError("Input and collection directories must be disjoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        FileLock(str(output) + ".lock"),
        tempfile.TemporaryDirectory(dir=output.parent) as td,
    ):
        if output.exists() and (
            not (output / "manifest.json").is_file()
            or json.loads((output / "manifest.json").read_bytes()).get("schema")
            != "gkx-team-collection-v1"
        ):
            raise ValueError(f"Choose a new collection directory: {output}")
        root = Path(td) / "result"
        root.mkdir()
        i = root / "ivonne"
        j = root / "jerry"
        c = root / "comparison"
        i.mkdir()
        j.mkdir()
        c.mkdir()
        im = json.loads((ivonne / "run_summary.json").read_bytes())
        itables = []
        if handoff:
            audit(handoff, ivonne).to_csv(c / "ivonne_handoff_checks.csv", index=False)
        for period in im["periods"]:
            dest = i / period
            dest.mkdir()
            src = ivonne / period
            for n in TABLES:
                shutil.copyfile(src / f"table_{n:02d}.csv", dest / f"table_{n:02d}.csv")
            for n in (
                "validation.csv",
                "figure_04.png",
                "figure_05.png",
                "figure_09.png",
                "figure_04_data.csv",
                "figure_05_data.csv",
                "figure_09.csv",
            ):
                shutil.copyfile(src / n, dest / n)
            itables.append(
                pd.read_csv(dest / "table_01.csv")
                .rename(
                    columns={
                        "r2_oos_pct": "ivonne_r2_pct",
                        "months": "ivonne_months",
                        "stock_months": "ivonne_stock_months",
                    }
                )
                .assign(period=period)
            )
        # Public summaries are intentionally restricted to study identity and aggregate period statistics.
        clean = {
            k: im[k] for k in ("sample", "profile", "committed_end_return", "periods")
        }
        (i / "run_summary.json").write_text(json.dumps(clean, indent=2))
        if jerry_input.is_file():
            if im["sample"] != "Historical sample":
                raise ValueError(
                    "Interim historical results require a historical Ivonne run"
                )
            with ZipFile(jerry_input) as z:
                jtab, jmeta = interim(z, j, c, status)
                raw = pd.read_csv(z.open("original/vs_paper/table_01_published.csv"))
                paper = (
                    table1(raw)
                    .rename(columns={"jerry_r2_pct": "paper_r2_pct"})
                    .assign(period="original")
                )
                jtab = jtab.merge(
                    paper,
                    on=["model", "universe", "period"],
                    how="left",
                    validate="one_to_one",
                )
            if handoff:
                compare(handoff, jerry_input, c)
        else:
            jmeta = json.loads((jerry_input / "manifest.json").read_bytes())
            synthetic = jmeta.get("fixture", False)
            if synthetic == (im["sample"] == "Historical sample"):
                raise ValueError("Mixed synthetic and historical inputs")
            if synthetic and (jerry_input.parent / "fixture_replay.json").is_file():
                shutil.copyfile(
                    jerry_input.parent / "fixture_replay.json",
                    j / "fixture_replay.json",
                )
            jtabs = []
            for period, src in (
                [("fixture", jerry_input)]
                if synthetic
                else [(p, jerry_input / p) for p in im["periods"]]
            ):
                dest = j / period
                dest.mkdir()
                for n in TABLES:
                    shutil.copyfile(
                        src / f"table_{n:02d}.csv", dest / f"table_{n:02d}.csv"
                    )
                for n in (
                    "manifest.json",
                    "report.pdf",
                    "validation.csv",
                    "figure_04.png",
                    "figure_05.png",
                    "figure_09.png",
                    "figure_04.csv",
                    "figure_05.csv",
                    "figure_09.csv",
                ):
                    if (src / n).is_file():
                        shutil.copyfile(src / n, dest / n)
                if not synthetic:
                    a = pd.read_csv(src / "table1_coverage.csv")
                    jtabs.append(
                        table1(pd.read_csv(src / "table_01.csv"))
                        .merge(a, on=["universe", "model"], validate="one_to_one")
                        .assign(period=period, jerry_unconverged_selected_fits=0)
                    )
            jtab = pd.concat(jtabs) if jtabs else None
            if not synthetic:
                for n in ("manifest.json", "model_year_status.csv"):
                    shutil.copyfile(jerry_input / n, j / n)
        if jtab is not None:
            tab = pd.concat(itables).merge(
                jtab,
                on=["period", "universe", "model"],
                how="left",
                validate="one_to_one",
            )
            if "paper_r2_pct" not in tab and "original" in im["periods"]:
                reference = pd.read_csv(i / "original/validation.csv")
                source = reference[reference.check.str.startswith("Table 1 / ")].copy()
                source[["universe", "model"]] = (
                    source.check.str.split(" / ", expand=True).iloc[:, 1:].to_numpy()
                )
                source = source.rename(columns={"reference": "paper_r2_pct"}).assign(
                    period="original"
                )
                tab = tab.merge(
                    source[["period", "universe", "model", "paper_r2_pct"]],
                    on=["period", "universe", "model"],
                    how="left",
                    validate="one_to_one",
                )
            same_window = (
                tab.ivonne_months.eq(tab.jerry_months) & tab.jerry_r2_pct.notna()
            )
            tab["jerry_minus_ivonne_pp"] = (tab.jerry_r2_pct - tab.ivonne_r2_pct).where(
                same_window
            )
            tab["comparison"] = np.select(
                [~same_window, tab.jerry_unconverged_selected_fits.gt(0)],
                ["incomplete Jerry period", "same calendar; Jerry solver flagged"],
                default="same calendar; independent universes",
            )
            tab.to_csv(c / "table_01_comparison.csv", index=False)
        else:
            (c / "fixture.txt").write_text(
                "The two generated fixtures have different dates and observations. Both implementations produced six tables.\n"
            )
        manifest = dict(schema="gkx-team-collection-v1", ivonne=clean, jerry=jmeta)
        if costs is not None:
            sys.path.insert(0, str(ROOT / "src"))
            from gkx_transaction_costs import REVIEW_FILES

            receipt = json.loads((costs / "run_summary.json").read_bytes())
            for key in ("sample", "profile", "periods"):
                if receipt[key] != im[key]:
                    raise ValueError(f"Extension and Ivonne inputs disagree on {key}")
            dest = root / "transaction_costs"
            dest.mkdir()
            for name in REVIEW_FILES:
                shutil.copyfile(costs / name, dest / name)
            # The cumulative-wealth figure has an underlying monthly aggregate table in a full build.
            for name in ("cost_paths.csv", "RESULTS.html"):
                if (costs / name).is_file():
                    shutil.copyfile(costs / name, dest / name)
            manifest["transaction_costs"] = {
                k: receipt[k]
                for k in ("source_kind", "source_ref", "cost_bps", "common_months")
            }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        write_catalogue(root)
        if output.exists():
            old = Path(td) / "old"
            output.rename(old)
            try:
                root.rename(output)
            except BaseException:
                old.rename(output)
                raise
        else:
            root.rename(output)
    print(output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ivonne", default=ROOT / "publication/p12", type=Path)
    p.add_argument("--jerry", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--handoff", type=Path)
    p.add_argument("--status", type=Path)
    p.add_argument("--costs", type=Path)
    a = p.parse_args()
    collect(a.ivonne, a.jerry, a.output, a.handoff, a.status, a.costs)
