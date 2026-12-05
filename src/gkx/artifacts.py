"""Immutable stage artifacts; incomplete attempts are retained and never reused."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import pyarrow.parquet as pq


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ArtifactStore:
    def __init__(self, directory, identity):
        self.identity = identity
        self.key = signature(identity)
        self.directory = Path(directory) / self.key[:24]
        self.directory.mkdir(parents=True, exist_ok=True)

    def completed(self, name):
        matches = []
        directory = self.directory / name
        for receipt in sorted(directory.glob("complete_*.json")):
            try:
                metadata = json.loads(receipt.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if not metadata.get("complete") or metadata.get("identity_sha256") != self.key:
                continue
            filename = metadata.get("file", "")
            if not filename or Path(filename).name != filename:
                raise ValueError(f"Invalid artifact filename: {receipt}")
            path = directory / filename
            if not path.is_file() or file_sha256(path) != metadata["sha256"]:
                raise ValueError(f"Completed artifact was modified: {path}")
            if pq.ParquetFile(path).metadata.num_rows != metadata["rows"]:
                raise ValueError(f"Artifact row count does not match: {path}")
            matches.append({**metadata, "path": str(path)})
        if len(matches) > 1:
            raise ValueError(f"Multiple completed artifacts require review: {directory}")
        return matches[0] if matches else None

    def write(self, name, frame):
        if self.completed(name) is not None:
            raise FileExistsError(f"Completed artifact already exists: {name}")
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        path = directory / f"part_{token}.parquet"
        with path.open("xb") as stream:
            frame.to_parquet(stream, index=False)
        metadata = {"complete": True, "identity_sha256": self.key, "file": path.name,
                    "sha256": file_sha256(path), "rows": len(frame), "columns": list(frame.columns),
                    "created_utc": datetime.now(timezone.utc).isoformat()}
        with (directory / f"complete_{token}.json").open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2)
        return {**metadata, "path": str(path)}

    def read(self, name, columns=None):
        complete = self.completed(name)
        if complete is None:
            raise FileNotFoundError(f"No completed artifact: {name}")
        return pq.ParquetFile(complete["path"]).read(columns=columns).to_pandas()
