"""Project discovery and immutable scientific inputs for interactive jobs."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from catalog import datasets, read, sha
from filelock import FileLock

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[1]
OPS = RELEASE / "scripts/midway_latest"


def atomic(path, obj):
    from tempfile import NamedTemporaryFile

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as f:
        try:
            json.dump(obj, f, allow_nan=False, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, path)


def identity(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def existing_json(file, default=None):
    return read(file) if file.is_file() else default


class Project:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base, self.run, self.data, self.space = (
            Path(cfg[k]) for k in ("base", "run", "data", "space")
        )
        self.campaign_root = Path(cfg.get("campaigns", self.space / "campaigns"))
        self.spool = (
            self.space
            / "experiments"
            / (
                cfg["commit"][:12]
                + "-"
                + identity(
                    {k: cfg[k] for k in ("base", "run", "data", "account", "python")}
                )[:12]
            )
        )

    def campaigns(self):
        extra = sorted(self.campaign_root.glob("*/run.json"))
        return list(dict.fromkeys([self.run, *(f.parent for f in extra)]))

    def repositories(self):
        roots = [
            self.base / "model-year-v1/repo",
            self.base / "repo",
            *(p / "repo" for p in sorted(self.base.glob("rf48-*"))),
            RELEASE,
        ]
        return list(dict.fromkeys(p for p in roots if p == RELEASE or (p / ".git").exists()))

    def sources(self):
        active = [
            Path(r["snapshot"])
            for c in self.campaigns()
            if (r := existing_json(c / "ready.json"))
        ]
        roots = [
            *active,
            self.data,
            self.space / "imports",
            self.base / "_data",
            *(p.parent / "_data" for p in self.repositories() if p != RELEASE),
        ]
        return datasets(dict.fromkeys(roots))

    def source(self, ident):
        for item in self.sources()[0]:
            if item["id"] == ident:
                return item
        raise ValueError("Snapshot not found. Refresh the source inventory.")

    def source_tree(self, source):
        """Identify the Midway research tree that actually constructed these features."""
        snapshot = Path(source["path"])
        cfg = read(snapshot / "manifest.json")["config"]
        wanted = cfg.get("construction_sha256")
        if not wanted or set(wanted) != {
            "accounting.py",
            "data.py",
            "features.py",
            "market_features.py",
        }:
            raise ValueError(
                "This snapshot has no verifiable feature construction signature."
            )
        preferred = []
        for c in self.campaigns():
            ready = existing_json(c / "ready.json")
            if ready and Path(ready["snapshot"]).resolve() == snapshot:
                preferred.append(c / "code/src")
        preferred += [p / "src" for p in self.repositories()]
        for src in dict.fromkeys(preferred):

            def matches(name, expected):
                f = src / "gkx" / name
                return (
                    f.is_file()
                    and hashlib.sha256(
                        f.read_text(encoding="utf-8").encode()
                    ).hexdigest()
                    == expected
                )

            if all(matches(n, h) for n, h in wanted.items()):
                return src
        raise ValueError(
            "No working tree matches this snapshot's feature code. Select a compatible snapshot or restore its original source tree."
        )

    def science(self, source):
        """Copy the compatible scientific tree into a content-addressed worker directory."""
        src = self.source_tree(source)
        files = {str(f.relative_to(src)): sha(f) for f in sorted(src.rglob("*.py"))}
        training = "gkx/training.py"
        upstream = "9603d740d1fe23155da45bf070eb441216a8fe331d4676bfdcc5d5343eca447f"
        override = {}
        estimator = "gkx/models.py"
        old_serial_rf = (
            "a2a20d7548ab5f14e60c6c6640ee3857875d7c0347cd37f32ad2600a07ef6052"
        )
        if files.get(estimator) == old_serial_rf:
            # The git diff from this exact estimator to the release changes only RF n_jobs.
            override[estimator] = RELEASE / "src" / estimator
            files[estimator] = sha(override[estimator])
        if files.get(training) == upstream and files.get("gkx/models.py") == sha(
            RELEASE / "src/gkx/models.py"
        ):
            # An exact known parent permits the tested OLS-3 projection in a private copy.
            override[training] = RELEASE / "src" / training
            files[training] = sha(override[training])
        key = identity(files)
        target = self.space / "science" / key
        target.parent.mkdir(exist_ok=True, parents=True)
        with FileLock(str(target) + ".lock"):
            if not target.is_dir():
                with tempfile.TemporaryDirectory(dir=target.parent) as td:
                    staged = Path(td) / "release"
                    for n, h in files.items():
                        dest = staged / "src" / n
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(override.get(n, src / n), dest)
                        if sha(dest) != h:
                            raise ValueError(
                                "Source changed during freeze. Submit again."
                            )
                    atomic(
                        staged / "source.json",
                        dict(
                            files=files,
                            origin=str(src),
                            release_overrides=list(override),
                        ),
                    )
                    staged.rename(target)
        return target, key


def tail(file, limit=3200):
    try:
        with Path(file).open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - limit))
            return f.read().decode("utf-8", "replace")
    except FileNotFoundError:
        return ""
