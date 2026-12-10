"""Inspect or retain model files from the old whole-year worker on Midway.

Run directly with Python (standard library only). A model's fit.json is the last
file the old worker writes. An archive keeps hard links to those closed files.
"""

import argparse
import errno
import json
import os
import tempfile
from pathlib import Path

MODEL_FILES = ("predictions.csv", "importance.csv", "checkpoint.pkl", "fit.json")
INVALID_MODEL = (FileNotFoundError, KeyError, TypeError, ValueError)


def check_model(folder, year, name):
    for filename in MODEL_FILES:
        path = folder / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"{name}: missing or empty {filename}")
    fit = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    if (fit["year"], fit["model"]) != (year, name):
        raise ValueError(f"{name}: wrong identity")


def retain(model, destination, year):
    """Publish all four links together. Reruns only accept the same original files."""

    def already_saved():
        check_model(destination, year, model.name)
        if not all((destination / f).samefile(model / f) for f in MODEL_FILES):
            raise ValueError(f"Archive collision: {destination}")
        return False

    if destination.exists():
        return already_saved()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "model"
        staged.mkdir()
        for filename in MODEL_FILES:
            os.link(model / filename, staged / filename)
        check_model(staged, year, model.name)
        try:
            staged.rename(destination)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return already_saved()
    return True


def inspect_staging(years, archive=None):
    """Return counts for unpublished attempts only. Published years use complete.json."""
    years = Path(years).resolve()
    if not years.is_dir():
        raise ValueError(f"Missing years directory: {years}")
    if archive is not None:
        archive = Path(archive).resolve()
        if archive.is_relative_to(years):
            raise ValueError("Choose an archive outside the original years directory.")
        archive.mkdir(mode=0o700, parents=True, exist_ok=True)
        if archive.stat().st_dev != years.stat().st_dev:
            raise ValueError("Choose an archive on the same filesystem for hard links.")
    ready = incomplete = saved = existing = 0
    for stage in sorted(years.glob(".[0-9][0-9][0-9][0-9]-*")):
        year = int(stage.name[1:5])
        complete_names, partial_names = [], []
        for model in sorted((stage / str(year)).glob("*")):
            if not model.is_dir():
                continue
            try:
                check_model(model, year, model.name)
            except INVALID_MODEL:
                partial_names.append(model.name)
                continue
            complete_names.append(model.name)
            if archive is not None:
                destination = archive / stage.name[1:] / str(year) / model.name
                if retain(model, destination, year):
                    saved += 1
                else:
                    existing += 1
        ready += len(complete_names)
        incomplete += len(partial_names)
        print(f"  Unpublished staging {stage}")
        print(
            f"    four files present: {', '.join(complete_names) or 'none'}"
            f" | incomplete: {', '.join(partial_names) or 'none'}"
        )
    if archive is not None:
        print(f"Archived in {archive}: {saved} saved, {existing} already present.")
    return ready, incomplete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=Path, help="The old experiment's years directory")
    parser.add_argument(
        "--save-to", type=Path, help="Retain complete sets on the same filesystem"
    )
    args = parser.parse_args()
    try:
        ready, incomplete = inspect_staging(args.years, args.save_to)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Staging inspection failed: {exc}\n")
    print(
        f"Observed {ready} structurally complete staged models and {incomplete} incomplete models."
    )
