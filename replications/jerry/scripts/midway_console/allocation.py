"""Inspect and change the request shapes used for future console allocations."""

from copy import deepcopy

from filelock import FileLock
from workspace import atomic, existing_json


def policy(project):
    from controller import POLICY

    persisted = existing_json(project.spool / "policy.json")
    if persisted:
        return persisted
    defaults = deepcopy(existing_json(project.run / "policy.json", POLICY))
    defaults["account"] = project.cfg["account"]
    defaults["classes"].setdefault("OLS-3", [2, 12, 6])
    return defaults


def update(project, values):
    def integer(name, low, high):
        value = values.get(name)
        if type(value) != int or not low <= value <= high:
            raise ValueError(f"{name} must be an integer between {low} and {high}.")
        return value

    project.spool.mkdir(exist_ok=True, parents=True)
    with FileLock(str(project.spool / "policy.lock")):
        current = policy(project)
        category = values["category"]
        if category not in current["classes"] or category in ("prepare", "report"):
            raise ValueError("Choose a console training class.")
        current.update(
            inflight=integer("inflight", 0, 10000),
            submit_per_poll=integer("submit_per_poll", 1, 100),
            poll_seconds=integer("poll_seconds", 15, 3600),
        )
        current["classes"][category] = [
            integer("cpu", 1, 1024),
            integer("memory", 1, 32768),
            integer("hours", 1, 8760),
        ]
        atomic(project.spool / "policy.json", current)
    return current
