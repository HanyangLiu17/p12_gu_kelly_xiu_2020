"""Command line entry point. Defaults are offline and reproducible."""

import argparse
import json
import logging
from pathlib import Path

from settings import COST_GRID_BPS, config


def command_line():
    p = argparse.ArgumentParser(
        prog="python src/run_gkx.py", description="FINM 32800 • GKX replication"
    )
    actions = p.add_subparsers(dest="action", required=True)
    audit = actions.add_parser(
        "audit", help="enforce the validation tolerances of a rendered exhibit directory"
    )
    audit.add_argument("--exhibits", required=True, type=Path)
    for name, help_text in {
        "run": "prepare, train and produce exhibits",
        "prepare": "build a local data snapshot",
        "train": "fit annual models and write checkpoints",
        "plan": "list missing year/model tasks as tab-separated rows",
        "replay": "recompute predictions and importance from checkpoints",
        "report": "render exhibits from completed annual statistics",
        "status": "inspect the data and experiment directories",
        "serve": "open the local experiment terminal",
        "grid": "print candidate parameters for the selected models",
    }.items():
        a = actions.add_parser(name, help=help_text)
        a.add_argument(
            "--root",
            type=Path,
            default=None,
            help="isolated root containing _data and _output; otherwise use settings.py",
        )
        if name == "serve":
            a.add_argument("--port", type=int, default=8765)
            continue
        a.add_argument("--data", choices=("debug", "real"), default="debug")
        a.add_argument("--profile", choices=("midway", "strict"), default="midway")
        a.add_argument("--models", help="comma-separated model names; omit for all 13")
        a.add_argument(
            "--grid", type=Path, help="JSON object mapping model names to candidate lists"
        )
        a.add_argument("--seed", type=int, default=32800)
        if name in ("run", "prepare"):
            a.add_argument("--wrds-user", default=config("WRDS_USERNAME"))
            a.add_argument("--inputs", type=Path, help="directory for real source files")
        if name in ("run", "report"):
            a.add_argument(
                "--cost-bps",
                default=",".join(map(str, COST_GRID_BPS)),
                help="comma-separated costs per dollar traded, including zero",
            )
        if name == "report":
            a.add_argument(
                "--from-models", action="store_true",
                help="assemble verified single-model fits before reporting",
            )
        if name in ("run", "train", "replay", "report", "plan"):
            group = a.add_mutually_exclusive_group(required=name == "plan")
            group.add_argument("--year", type=int, help="one OOS return year")
            group.add_argument("--years", help="comma-separated OOS return years")
        if name in ("run", "train", "replay", "report"):
            a.add_argument(
                "--period",
                choices=("all", "original", "update"),
                default="all",
                help="real OOS period; sample update starts in 2017",
            )
            a.add_argument("--device", choices=("cpu", "auto", "cuda"), default="cpu")
    return p.parse_args()


def main():
    args = command_line()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    if args.action == "audit":
        from .validation import require_passes

        require_passes(args.exhibits / "validation.csv")
        print("All applicable checks passed.")
        return
    if args.action == "serve":
        from .terminal import serve

        serve(args.root, port=args.port)
        return
    from .pipeline import execute

    result = execute(args)
    if args.action == "plan":
        for year, model in result:
            print(year, model, sep="\t")
    elif result is not None:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
