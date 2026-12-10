"""Preserve each expensive upstream formation-year calculation until the snapshot is published."""

import hashlib
import inspect
import json
import pandas as pd
from common import RUN, digest, events, read, save
from wrds_format import staged


def install(data, coverage):
    raw = RUN / "_data/transfers"
    info = read(raw / "inventory.json")
    stems = [s for parts in info["annual"].values() for s in parts] + list(
        info["index"].values()
    )
    lineage = {s: read(raw / (s + ".json"))["sha256"] for s in stems}
    lineage.update(
        {
            "public": coverage["public_sha256"],
            "last": coverage["train_end"],
            "market": coverage["index"],
            "code": read(RUN / "code/source.json")["files"],
        }
    )
    token = hashlib.sha256(json.dumps(lineage, sort_keys=True).encode()).hexdigest()[
        :24
    ]
    work = RUN / "work" / ("prepare-" + token)
    work.mkdir(parents=True, exist_ok=True)

    def saved(year, cache):
        path = work / f"{year}.pkl"
        marker = work / f"{year}.json"
        if not marker.is_file():
            return None
        meta = read(marker)
        if digest(path) != meta["sha256"]:
            raise ValueError(f"Corrupt private prepare checkpoint: {path}")
        cache.files.update(
            {cache.directory / k: v for k, v in meta["partitions"].items()}
        )
        events(f"Resuming prepared rows for {year}")
        return pd.read_pickle(path)

    def checkpoint(year, cache, rows):
        path = work / f"{year}.pkl"
        with staged(path) as t:
            rows.to_pickle(t, protocol=5)
        save(
            work / f"{year}.json",
            {
                "sha256": digest(path),
                "partitions": {p.name: v for p, v in cache.files.items()},
            },
        )
        events(f"Checkpointed feature rows for {year}")
        return rows

    source = inspect.getsource(data._real_batches)
    loop = "    for year in range(first.year, last.year + 1):"
    publish = "        yield raw[[*keys, *MACROS, *CHARS]]"
    if source.count(loop) != 1 or source.count(publish) != 1:
        events(
            "This source uses a different feature loop. Using its native atomic prepare."
        )
        return work
    source = source.replace(
        loop,
        loop
        + "\n        previous = saved(year, cache)\n        if previous is not None:\n            yield previous\n            continue",
    )
    source = source.replace(
        publish, "        yield checkpoint(year, cache, raw[[*keys, *MACROS, *CHARS]])"
    )
    ns = {**vars(data), "saved": saved, "checkpoint": checkpoint}
    exec(compile(source, "<gkx-formation-year-checkpoints>", "exec"), ns)
    data._real_batches = ns["_real_batches"]
    return work
