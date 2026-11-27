"""Create, resume or replay each forecast year under its own lock."""

import logging
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from filelock import FileLock

from ..features import CHARS, MACROS
from .artifacts import _install_directory, _json, _read

LOG = logging.getLogger(__name__)


def model_directories(directory, names, require_checkpoint=True):
    files = sorted(directory.glob("*/fit.json"))
    if len(files) != len(names):
        raise ValueError(
            f"{directory}: expected {len(names)} fitted models; found {len(files)}"
        )
    required = ["predictions.csv", "importance.csv"]
    if require_checkpoint:
        required.append("checkpoint.pkl")
    for file in files:
        for item in required:
            if not (file.parent / item).is_file():
                raise FileNotFoundError(file.parent / item)
    return [f.parent for f in files]


def run_annual_jobs(panel, yrs, path, sig, names, args, custom):
    from ..training import replay_year, train_year

    fitroot = path / "years"
    fitroot.mkdir(parents=True, exist_ok=True)
    for year in yrs:
        final = fitroot / str(year)
        with FileLock(str(fitroot / f"{year}.lock"), timeout=5):
            marker = final / "complete.json"
            matches = marker.is_file() and _read(marker)["signature"] == sig
            if args.action == "replay" and not matches:
                raise ValueError(
                    f"{year}: checkpoint and source snapshot must match the selected experiment"
                )
            if matches and args.action != "replay":
                try:
                    model_directories(final, names)
                except (FileNotFoundError, ValueError) as exc:
                    LOG.warning("Rebuild incomplete artifacts for %s: %s", year, exc)
                else:
                    LOG.info("Reuse completed year %s", year)
                    continue
            LOG.info(
                "%s %s in %s",
                "Replay" if args.action == "replay" else "Train",
                year,
                args.profile,
            )
            with TemporaryDirectory(prefix=f".{year}-", dir=fitroot) as temporary:
                stage = Path(temporary)
                if args.action == "replay":
                    copytree(final, stage / str(year))
                    replay_year(panel, year=year, output=stage, models=names)
                else:
                    train_year(
                        panel,
                        year=year,
                        characteristics=CHARS,
                        macros=MACROS,
                        profile=args.profile,
                        debug=args.data == "debug",
                        output=stage,
                        seed=args.seed,
                        models=names,
                        device=args.device,
                        grid=custom,
                    )
                model_directories(stage / str(year), names)
                _json(
                    stage / str(year) / "complete.json",
                    {"year": year, "signature": sig, "models": names},
                )
                _install_directory(stage / str(year), final)
