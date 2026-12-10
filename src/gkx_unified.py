"""Select annual forecasts from both GKX engines and publish the course study."""

import argparse
import os
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from filelock import FileLock

from gkx_models import MODEL_NAMES
from gkx_training import assemble_checkpoints
from gkx_unified_data import (
    ROOT,
    digest,
    eligible_fit,
    fingerprint,
    input_path,
    load,
    prepared_source,
    save,
    source_token,
    year_panel,
)
from gkx_unified_exhibits import compare_exhibits, partial_exhibits, stock_history_table
from gkx_unified_fit import produce
from gkx_unified_selection import AUTHORS, inspect_candidates, select


def code_id(*, training=False):
    """Identify the exact sources and packages, including uncommitted edits."""
    import importlib.metadata

    files = [
        *sorted((ROOT / "src").glob("gkx_*.py")),
        *sorted((ROOT / "replications/jerry/src/gkx").glob("*.py")),
        *sorted((ROOT / "replications/jerry/acceleration").glob("*.py")),
        *sorted((ROOT / "replications/jerry/acceleration").glob("*.cpp")),
        ROOT / "uv.lock",
        ROOT / "scripts/team/repair.py",
        ROOT / "replications/jerry/scripts/midway_latest/resume_fit.py",
    ]
    if training:
        files = [
            p
            for p in files
            if p.parent != ROOT / "src"
            or p.stem
            in {"gkx_unified_fit", "gkx_unified_data", "gkx_models", "gkx_cuda_splines"}
        ]
    return fingerprint(
        [[str(p.relative_to(ROOT)), digest(p)] for p in files]
        + [
            [n, importlib.metadata.version(n)]
            for n in ("numpy", "pandas", "torch", "scipy", "scikit-learn", "pyarrow")
        ]
    )


def stage_data(args):
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    panel, meta, data_id = prepared_source(
        directory,
        args.snapshot.resolve(),
        args.public.resolve(),
        args.end,
        args.fixture,
        args.prepared,
    )
    roots = {
        a: str(Path(v).resolve()) if v else None
        for a, v in (("jerry", args.jerry_source), ("ivonne", args.ivonne_source))
    }
    if args.action in {"weights", "forecasts"} and not any(roots.values()):
        raise ValueError("Provide jerry_source or ivonne_source for replay")
    if args.action == "train" and any(roots.values()):
        raise ValueError(
            "Use action=resume, weights or forecasts to read supplied candidates"
        )
    training_hash = code_id(training=True)
    conf = {
        "engine_hash": training_hash,
        "meta": meta,
        "prepared": str(panel),
        "data_id": data_id,
        "action": args.action,
        "sources": roots,
        "device": args.device,
        "jobs": args.jobs,
        "profiles": {
            "jerry": "midway",
            "ivonne": "smoke" if args.fixture else args.profile,
        },
        "policy": args.policy,
        "annual_targets": str(args.annual_targets.resolve())
        if args.annual_targets
        else None,
    }
    # Each source shard is checked on import and can arrive independently.
    cache = fingerprint(
        [
            data_id,
            training_hash,
            args.action,
            roots,
            conf["profiles"],
            args.device,
            args.jobs,
            os.getenv("GKX_NN_MACRO_SCALE", "0"),
        ]
    )[:24]
    run = directory / "candidates" / cache
    run.mkdir(parents=True, exist_ok=True)
    conf["run"] = str(run)
    conf["work"] = str(directory)
    # Cluster workers for different plans may share candidate files.
    cfg = directory / "plans" / (fingerprint(conf)[:24] + ".json")
    save(cfg, conf)
    save(directory / "active_plan.json", {"plan": str(cfg)})
    return cfg


def reusable_shard(path, config, author, year, model, token):
    """Use the same receipt checks before skipping a local fit or a Slurm allocation."""
    try:
        receipt = load(path / "receipt.json")
        identity = (
            receipt["author"],
            receipt["year"],
            receipt["model"],
            receipt["data_id"],
            receipt["engine_hash"],
        )
        if identity != (author, year, model, config["data_id"], config["engine_hash"]):
            return False
        files = receipt["files"]
        if receipt.get("source_token") != token or not {
            "selection.json",
            "predictions.parquet",
            "importance.parquet",
        }.issubset(files):
            return False
        if config["action"] == "resume" and not eligible_fit(
            load(path / "selection.json")
        ):
            return False
        return all(
            (path / name).is_file() and digest(path / name) == checksum
            for name, checksum in files.items()
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def worker(cfg, author, year, models):
    config = load(cfg)
    run = Path(config["run"])
    panel = None
    for model in models:
        path = run / author / str(year) / model
        path.parent.mkdir(parents=True, exist_ok=True)
        src = input_path(config, author, year, model)
        error = path.parent / (model + ".error.json")
        with FileLock(str(path) + ".lock"):
            start = time.monotonic()
            try:
                token = source_token(src, config["action"])
                if reusable_shard(path, config, author, year, model, token):
                    error.unlink(missing_ok=True)
                    print(f"REUSE {author} {year} {model}", flush=True)
                    continue
                if path.exists():
                    # A superseded result must never compete after a failed replacement.
                    prior = (
                        run / "retired" / author / str(year) / model / uuid.uuid4().hex
                    )
                    prior.parent.mkdir(parents=True, exist_ok=True)
                    path.rename(prior)
                save(
                    path.parent / (model + ".running.json"),
                    {"started_utc": time.time(), "pid": os.getpid()},
                )
                print(f"START {author} {year} {model} ({config['action']})", flush=True)
                mode = config["action"]
                imported_error = None
                if mode in ("forecasts", "weights") and (
                    src is None or not src.is_dir()
                ):
                    raise FileNotFoundError("source shard unavailable")
                if panel is None:
                    history = mode in ("train", "resume") or (
                        mode == "weights" and author == "jerry"
                    )
                    panel = year_panel(config["prepared"], year, history=history)
                with TemporaryDirectory(dir=path.parent) as tmp:
                    staged = Path(tmp) / "result"
                    solver = run / "solver" / str(year) / model
                    if mode == "resume":
                        mode = "train"
                        if src is not None and src.is_dir():
                            proposal = Path(tmp) / "import"
                            proposal.mkdir()
                            try:
                                produce(
                                    proposal,
                                    panel,
                                    year,
                                    model,
                                    author,
                                    {**config, "action": "forecasts"},
                                    src,
                                    solver,
                                )
                                if not eligible_fit(load(proposal / "selection.json")):
                                    raise ValueError(
                                        "archived fit reported nonconvergence"
                                    )
                                proposal.rename(staged)
                            except (OSError, ValueError, KeyError) as exc:
                                imported_error = str(exc)
                                print(
                                    f"REFIT {author} {year} {model}: {exc}", flush=True
                                )
                    if not staged.is_dir():
                        staged.mkdir()
                        produce(
                            staged,
                            panel,
                            year,
                            model,
                            author,
                            {**config, "action": mode},
                            src,
                            solver,
                        )
                    receipt = load(staged / "receipt.json")
                    if imported_error:
                        receipt["import_rejection"] = imported_error
                    receipt["engine_hash"] = config["engine_hash"]
                    receipt["source_token"] = token
                    receipt["fit_seconds"] = round(time.monotonic() - start, 3)
                    save(staged / "receipt.json", receipt)
                    staged.rename(path)
                error.unlink(missing_ok=True)
                print(
                    f"DONE  {author} {year} {model} {time.monotonic() - start:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                # Per-pair failure is eligible for the other implementation's fallback.
                save(
                    error,
                    {
                        "author": author,
                        "year": year,
                        "model": model,
                        "error": f"{type(exc).__name__}: {exc}",
                        "seconds": round(time.monotonic() - start, 3),
                    },
                )
                print(f"FAILED {author} {year} {model}: {exc}", flush=True)
            finally:
                (path.parent / (model + ".running.json")).unlink(missing_ok=True)


def run_workers(cfg, args):
    conf = load(cfg)
    run = Path(conf["run"])
    years = list(
        range(
            conf["meta"]["first_test"],
            int(conf["meta"]["committed_end_return"][:4]) + 1,
        )
    )
    script = str(Path(__file__).resolve())
    env = dict(os.environ)
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "GKX_THREADS",
    ):
        env[name] = str(args.jobs)
    if args.backend == "slurm":
        if not shutil.which("sbatch"):
            raise RuntimeError(
                "Slurm needs sbatch and a shared checkout on the submitting node."
            )
        logs = run / "slurm"
        logs.mkdir(exist_ok=True)
        # Keep Slurm indices stable; cached shards need no new cluster allocation.
        commands = []
        for author in AUTHORS:
            needed = []
            for year in years:
                for index, model in enumerate(MODEL_NAMES):
                    folder = run / author / str(year) / model
                    token = source_token(input_path(conf, author, year, model), conf["action"])
                    if not reusable_shard(folder, conf, author, year, model, token):
                        needed.append((year - years[0]) * len(MODEL_NAMES) + index)
            if not needed:
                continue
            ranges = []
            for index in needed:
                if ranges and index == ranges[-1][1] + 1:
                    ranges[-1][1] = index
                else:
                    ranges.append([index, index])
            indices = ",".join(str(i) if i == j else f"{i}-{j}" for i, j in ranges)
            cmd = [
                "sbatch",
                "--wait",
                "--parsable",
                f"--cpus-per-task={args.jobs}",
                f"--array={indices}%{args.parallel}",
                "--output",
                str(logs / (author + "-%A_%a.log")),
                "--job-name",
                "gkx-" + author,
            ]
            if args.slurm_account:
                cmd += ["--account", args.slurm_account]
            if args.slurm_partition:
                cmd += ["--partition", args.slurm_partition]
            if args.walltime:
                cmd += ["--time", args.walltime]
            if args.slurm_memory:
                cmd += ["--mem", args.slurm_memory]
            if args.slurm_gres:
                cmd += ["--gres", args.slurm_gres]
            cmd.extend(
                [
                    str(ROOT / "scripts/team/unified-worker.sbatch"),
                    sys.executable,
                    script,
                    str(cfg),
                    author,
                ]
            )
            commands.append(subprocess.Popen(cmd, env=env))
        for command in commands:
            if command.wait():
                print(
                    "Slurm reported failed tasks. Checking completed shards.",
                    flush=True,
                )
        if not any(run.glob("*/*/*/receipt.json")):
            print(f"No Slurm worker produced a candidate. See {logs}. Continuing to the model-year audit.", flush=True)
        return

    def execute(task):
        year, author, models = task
        cmd = [
            sys.executable,
            "-u",
            script,
            "worker",
            str(cfg),
            author,
            str(year),
            *models,
        ]
        label = f"{author} {year} {' '.join(models)}".strip()
        try:
            result = subprocess.run(cmd, env=env, timeout=args.timeout or None)
            if result.returncode:
                print(f"Worker exited {result.returncode}: {label}", flush=True)
        except subprocess.TimeoutExpired:
            folder = run / author / str(year)
            folder.mkdir(parents=True, exist_ok=True)
            model = models[0]
            with FileLock(str(folder / model) + ".lock"):
                (folder / (model + ".running.json")).unlink(missing_ok=True)
                if not (folder / model / "receipt.json").is_file():
                    save(
                        folder / (model + ".error.json"),
                        {"error": f"timeout after {args.timeout} seconds"},
                    )
            print(f"TIMEOUT {label} ({args.timeout}s)", flush=True)

    # The default reuses each annual panel in a single worker. A specified budget
    # isolates individual models so one timeout cannot consume the remainder of a year.
    groups = [(m,) for m in MODEL_NAMES] if args.timeout else [()]
    tasks = [(y, a, ms) for y in years for a in AUTHORS for ms in groups]
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        list(pool.map(execute, tasks))


def author_exhibits(destination, conf, pairs, rows):
    for author in AUTHORS:
        dest = destination / "authors" / author
        dest.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([r for r in rows if r["author"] == author]).to_csv(
            dest / "annual_scores_and_status.csv", index=False
        )
        years = range(
            conf["meta"]["first_test"],
            int(conf["meta"]["committed_end_return"][:4]) + 1,
        )
        independent = {
            y: {
                m: annual[y][author]["path"]
                for m, annual in pairs.items()
                if author in annual[y]
            }
            for y in years
        }
        if all(set(models) == set(MODEL_NAMES) for models in independent.values()):
            assemble_checkpoints(
                Path(conf["prepared"]),
                dest,
                conf["profiles"][author],
                paths=independent,
                provenance={
                    "label": author + " independent",
                    "policy": "single implementation",
                    "dataset": conf["data_id"],
                    "source_run": Path(conf["run"]).name,
                    "description": (
                        "All available forecasts from one implementation, "
                        "including flagged fits."
                    ),
                },
            )
        else:
            partial_exhibits(Path(conf["prepared"]), independent, dest, conf["meta"])


def publish(cfg, args):
    conf = load(cfg)
    run = Path(conf["run"])
    out = Path(conf["work"])
    pairs, rows = inspect_candidates(conf, run)
    paths, ledger = select(conf, pairs)
    status = out / "audits" / (cfg.stem + "-" + fingerprint([rows, ledger])[:12])
    status.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(status / "candidates.csv", index=False)
    pd.DataFrame(ledger).to_csv(status / "model_year_selection.csv", index=False)
    stock_history_table(status, conf["meta"], rows, ledger)
    missing = [r for r in ledger if r["source"] is None]
    if missing:
        with FileLock(str(status) + ".lock"):
            if not (status / "comparison_to_paper.csv").exists():
                author_exhibits(status, conf, pairs, rows)
                partial_exhibits(Path(conf["prepared"]), paths, status, conf["meta"])
                compare_exhibits(status, conf["meta"])
        save(
            out / "latest_attempt.json",
            {"state": "incomplete", "audit": str(status), "missing": len(missing)},
        )
        raise ValueError(
            f"{len(missing)} missing model-years, including {missing[0]}. See {status}"
        )
    provenance = {
        "label": (
            "Synthetic fixture"
            if not conf["meta"].get("historical", True)
            else "Historical sample"
        )
        + (
            " | retrospective Table 1 calibration"
            if conf["policy"] == "paper" and conf["meta"].get("historical", True)
            else " | pre-test selection"
        ),
        "policy": conf["policy"],
        "description": (
            (
                "Table 1 pools the 1987–2016 forecasts. Annual sources are "
                "chosen using realized original-sample returns and three "
                "published scores. Retrospective calibration cannot measure "
                "independent accuracy. Supplied annual targets take precedence. "
                if conf["policy"] == "paper" and conf["meta"].get("historical", True)
                else ""
            )
            + "Other years use comparable pre-test validation loss. "
            "Ivonne has priority when these losses are unavailable. "
            "A single valid fit supplies the year. Update outcomes are withheld. "
            "The author audit includes both fits and convergence flags."
        ),
        "dataset": conf["data_id"],
        "source_run": run.name,
        "manifest_sha256": digest(status / "model_year_selection.csv"),
        "annual_reference_sha256": digest(conf["annual_targets"])
        if conf["annual_targets"]
        else None,
    }
    release = (
        out
        / "results"
        / fingerprint(
            [
                provenance,
                rows,
                args.cost_bps,
                code_id(),
                digest(ROOT / "chartbook.toml"),
            ]
        )[:24]
    )
    release.parent.mkdir(exist_ok=True)
    with FileLock(str(release) + ".lock"):
        if release.exists():
            receipt = (
                load(release / "complete.json")
                if (release / "complete.json").is_file()
                else {}
            )
            if not receipt or any(
                not (release / n).is_file() or digest(release / n) != h
                for n, h in receipt.items()
            ):
                retired = (
                    out / "retired-results" / (release.name + "-" + uuid.uuid4().hex)
                )
                retired.parent.mkdir(exist_ok=True)
                release.rename(retired)
        if not (release / "complete.json").exists():
            with TemporaryDirectory(dir=release.parent) as temp:
                result = Path(temp) / "result"
                result.mkdir()
                shutil.copy2(
                    status / "model_year_selection.csv",
                    result / "model_year_selection.csv",
                )
                shutil.copy2(status / "candidates.csv", result / "candidates.csv")
                shutil.copy2(
                    status / "stock_history_benchmark.csv",
                    result / "stock_history_benchmark.csv",
                )
                author_exhibits(result, conf, pairs, rows)
                assemble_checkpoints(
                    Path(conf["prepared"]),
                    result,
                    conf["profiles"]["ivonne"],
                    paths=paths,
                    provenance=provenance,
                )
                compare_exhibits(result, conf["meta"])
                from gkx_transaction_costs import run as extension

                extension(
                    result / "transaction_costs",
                    assembled=result,
                    fixture=not conf["meta"].get("historical", True),
                    cost_grid=args.cost_bps.split(","),
                )
                from gkx_report import write_report, write_site

                write_report(result)
                write_site(result, ROOT / "chartbook.toml", result / "site")
                files = sorted(
                    p
                    for p in result.rglob("*")
                    if p.is_file()
                    and (
                        p.suffix in {".csv", ".pdf", ".ipynb", ".zip", ".png", ".json"}
                        or p.name == "index.html"
                    )
                )
                save(
                    result / "complete.json",
                    {p.relative_to(result).as_posix(): digest(p) for p in files},
                )
                result.rename(release)
        for name, h in load(release / "complete.json").items():
            if digest(release / name) != h:
                raise ValueError(f"Published result changed: {release / name}")
    save(
        out / "current.json",
        {
            "results": str(release),
            "candidate_root": str(run),
            "plan": str(cfg),
            "policy": conf["policy"],
            "selection": str(release / "model_year_selection.csv"),
        },
    )
    save(out / "latest_attempt.json", {"state": "complete", "results": str(release)})
    print(
        f"Results: {release}\nPDF: {release / 'report.pdf'}\n"
        f"ChartBook: {release / 'site/index.html'}",
        flush=True,
    )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        cfg, author, ys = sys.argv[2:5]
        c = load(cfg)
        idx = os.getenv("SLURM_ARRAY_TASK_ID")
        if ys == "array":
            task = int(idx)
            year = c["meta"]["first_test"] + task // len(MODEL_NAMES)
            models = [MODEL_NAMES[task % len(MODEL_NAMES)]]
        else:
            year = int(ys)
            models = sys.argv[5:] or MODEL_NAMES
        if (
            author not in AUTHORS
            or year
            not in range(
                c["meta"]["first_test"], int(c["meta"]["committed_end_return"][:4]) + 1
            )
            or not set(models) <= set(MODEL_NAMES)
        ):
            raise ValueError("Worker shard outside the configured plan")
        worker(cfg, author, year, models)
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["data", "fit", "publish", "all"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--prepared", type=Path)
    p.add_argument("--profile", choices=["course", "appendix"], default="appendix")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--backend", choices=["local", "slurm", "external"], default="local")
    p.add_argument(
        "--action", choices=["train", "resume", "weights", "forecasts"], default="train"
    )
    p.add_argument("--policy", choices=["paper", "validation"], default="paper")
    p.add_argument("--annual-targets", type=Path)
    p.add_argument("--jerry-source")
    p.add_argument("--ivonne-source")
    p.add_argument("--slurm-account")
    p.add_argument("--slurm-partition")
    p.add_argument("--slurm-gres")
    p.add_argument("--slurm-memory")
    p.add_argument("--walltime")
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--plan-record", type=Path)
    p.add_argument("--timeout", type=int, default=0)
    p.add_argument("--cost-bps", default="0,5,10,25,50")
    a = p.parse_args()
    if a.jobs < 1 or a.parallel < 1 or a.timeout < 0:
        p.error("jobs and parallel must be positive; timeout nonnegative")
    if a.plan_record and a.step in ("fit", "publish"):
        cfg = Path(load(a.plan_record)["plan"])
    else:
        cfg = stage_data(a)
        if a.plan_record:
            save(a.plan_record, {"plan": str(cfg)})
    print(f"Plan: {cfg}", flush=True)
    if a.step in ("fit", "all") and a.backend != "external":
        run_workers(cfg, a)
    if a.step in ("publish", "all"):
        publish(cfg, a)


if __name__ == "__main__":
    main()
