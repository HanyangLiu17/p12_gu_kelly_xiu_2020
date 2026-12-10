"""Identify complete GKX snapshots using their published manifests, locally or on Midway."""

import hashlib
import json
import re
from pathlib import Path

REQUIRED = {"panel.parquet", "monthly.parquet", "coverage.parquet"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(path):
    data = read(path)
    files = data["sha256"]
    if not REQUIRED <= files.keys() or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+\.(?:parquet|csv)", name)
        or not re.fullmatch(r"[0-9a-f]{64}", value)
        for name, value in files.items()
    ):
        raise ValueError(f"Invalid snapshot file inventory in {path}")
    cfg = data["config"]
    if not isinstance(cfg["debug"], bool) or not all(
        re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", cfg[k]) for k in ("start", "end")
    ):
        raise ValueError(f"Invalid sample dates in {path}")
    return data


def describe(folder):
    folder = Path(folder).resolve()
    meta = manifest(folder / "manifest.json")
    if not all(
        (folder / n).is_file() and (folder / n).stat().st_size for n in meta["sha256"]
    ):
        raise ValueError(f"Incomplete snapshot in {folder}")
    cfg = meta["config"]
    return dict(
        id=sha(folder / "manifest.json"),
        path=str(folder),
        start=cfg["start"],
        end=cfg["end"],
        debug=cfg["debug"],
        rows=meta.get("stock_months"),
        first=2003 if cfg["debug"] else 1987,
        last=int(cfg["end"][:4]),
    )


def discover(root):
    """Bound the search to native snapshot layouts. Never recurse through raw daily data."""
    root = Path(root)
    if root.is_file():
        return [root.parent] if root.name == "manifest.json" else []
    if (root / "manifest.json").is_file():
        return [root]
    return sorted(
        {
            f.parent
            for pattern in (
                "*/manifest.json",
                "real/*/manifest.json",
                "debug/*/manifest.json",
                "_data/real/*/manifest.json",
                "_data/debug/*/manifest.json",
            )
            for f in root.glob(pattern)
        }
    )


def datasets(roots):
    items, issues = {}, []
    for root in roots:
        for folder in discover(root):
            try:
                item = describe(folder)
                items.setdefault(item["id"], item)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                issues.append(str(exc))
    return list(items.values()), issues
