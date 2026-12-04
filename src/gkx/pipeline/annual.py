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
    found = [file.parent.name for file in files]
    if set(found) != set(names):
        raise ValueError(f"{directory}: expected fitted models {names}, found {found}")
    required = ["predictions.csv", "importance.csv"]
    if require_checkpoint:
        required.append("checkpoint.pkl")
    for file in files:
        meta = _read(file)
        if not isinstance(meta, dict) or (
            meta.get("year"), meta.get("model")
        ) != (int(directory.name), file.parent.name):
            raise ValueError(f"Wrong year/model in {file}")
        for item in required:
            artifact = file.parent / item
            if not artifact.is_file():
                raise FileNotFoundError(artifact)
            if artifact.stat().st_size == 0:
                raise ValueError(f"Empty artifact: {artifact}")
    return [f.parent for f in files]


def _matches_year(directory, names, signature):
    try:
        marker = _read(directory / "complete.json")
    except (FileNotFoundError, ValueError):
        return False
    return (
        isinstance(marker, dict)
        and marker.get("year") == int(directory.name)
        and marker.get("models") == list(names)
        and marker.get("signature") == signature
    )


def completed_year(directory, names, signature):
    if not _matches_year(directory, names, signature):
        return False
    try:
        model_directories(directory, names)
    except (FileNotFoundError, ValueError):
        return False
    return True


def run_annual_jobs(panel, yrs, path, sig, names, args, custom):
    from ..training import replay_year, train_year

    fitroot = path / "years"
    fitroot.mkdir(parents=True, exist_ok=True)
    for year in yrs:
        final = fitroot / str(year)
        with FileLock(str(fitroot / f"{year}.lock"), timeout=5):
            if args.action == "replay":
                if not _matches_year(final, names, sig):
                    raise ValueError(
                        f"{year}: checkpoint and source snapshot must match "
                        "the selected experiment"
                    )
            elif completed_year(final, names, sig):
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
