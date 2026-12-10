"""Plan independent fits and publish them in the standard annual report layout."""

import logging
import os
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory

from filelock import FileLock

from .annual import completed_year, model_directories
from .artifacts import _install_directory, _json

LOG = logging.getLogger(__name__)


def missing_tasks(years, destination, signature, sources):
    names = tuple(sources)
    for year in years:
        if completed_year(destination / "years" / str(year), names, signature):
            continue
        for model, (path, model_signature) in sources.items():
            if not completed_year(
                path / "years" / str(year), (model,), model_signature
            ):
                yield year, model


def _link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        copy2(source, destination)


def assemble_years(years, destination, signature, sources):
    names = tuple(sources)
    fitroot = destination / "years"
    fitroot.mkdir(parents=True, exist_ok=True)
    for year in years:
        final = fitroot / str(year)
        with FileLock(str(fitroot / f"{year}.lock"), timeout=5):
            if completed_year(final, names, signature):
                continue
            with TemporaryDirectory(prefix=f".assemble-{year}-", dir=fitroot) as tmp:
                staged = Path(tmp) / str(year)
                for model, (path, model_signature) in sources.items():
                    source = path / "years" / str(year)
                    if source == final or not (source / "complete.json").is_file():
                        raise ValueError(f"Missing completed task: {year} {model}")
                    with FileLock(str(source.parent / f"{year}.lock"), timeout=5):
                        if not completed_year(source, (model,), model_signature):
                            raise ValueError(
                                f"Incomplete or incompatible task: {year} {model}"
                            )
                        copytree(
                            source / model, staged / model, copy_function=_link_or_copy
                        )
                model_directories(staged, names)
                _json(
                    staged / "complete.json",
                    {"year": year, "signature": signature, "models": names},
                )
                _install_directory(staged, final)
                LOG.info("Assembled %s models for %s", len(names), year)
