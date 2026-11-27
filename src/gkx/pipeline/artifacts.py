"""Read experiment metadata and publish completed files atomically."""

import hashlib
import json
from uuid import uuid4


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _json(path, value):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    tmp.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _install_directory(source, destination):
    """All writers hold the same target lock. A failed publish restores the last completed result."""
    backup = source.parent / ("previous-" + uuid4().hex)
    if destination.exists():
        destination.rename(backup)
    try:
        source.rename(destination)
    except BaseException:
        if backup.exists():
            backup.rename(destination)
        raise
