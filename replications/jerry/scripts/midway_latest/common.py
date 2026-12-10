"""The run manifest freezes the data date, selected research code and operational scripts."""

import datetime as dt
import hashlib
import importlib
import json
import os
import pwd
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

from filelock import FileLock

USER = os.environ.get("USER") or pwd.getpwuid(os.getuid()).pw_name
KIT = Path(__file__).resolve().parent
BASE = (
    Path(os.getenv("GKX_ROOT", f"/project/finm32800/{USER}/p12-gkx"))
    .expanduser()
    .resolve()
)
RUN = Path(os.getenv("GKX_RUN", str(BASE / "latest-run"))).expanduser().resolve()
PIN = "e2b1978d48ac1859ccf79903b5a8a407761dc6a6"
BRANCH = "jiarui/gkx-replication-v3"
NAMES = (
    "OLS",
    "OLS-3",
    "PLS",
    "PCR",
    "ENet",
    "GLM",
    "RF",
    "GBRT",
    "NN1",
    "NN2",
    "NN3",
    "NN4",
    "NN5",
)
OPS = (
    "gkx.sh",
    "worker.sh",
    "common.py",
    "sources.py",
    "controller.py",
    "engine.py",
    "legacy_staging.py",
    "resume_fit.py",
    "wrds_format.py",
    "nyse_month_ends.csv",
    "prepare_resume.py",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        try:
            json.dump(
                data, f, ensure_ascii=False, indent=2, allow_nan=False, default=str
            )
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, path)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cmd(*args, **kw):
    return subprocess.run(
        list(map(str, args)),
        text=True,
        capture_output=True,
        check=True,
        timeout=90,
        **kw,
    ).stdout.strip()


def today():
    return dt.datetime.now(ZoneInfo("America/Chicago")).date()


def config():
    return read(RUN / "run.json")


def set_clock(end):
    if str(RUN / "code/src") not in sys.path:
        sys.path.insert(0, str(RUN / "code/src"))
    from datetime import datetime

    import settings

    settings.END_DATE = datetime.fromisoformat(str(end)[:10])
    settings.defaults["END_DATE"] = settings.END_DATE


def events(message):
    stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"{stamp} {message}", flush=True)


def roots():
    candidates = [BASE, RUN]
    if BASE.is_dir():
        candidates.extend(sorted(BASE.iterdir()))
    return list(
        dict.fromkeys(p.resolve() for p in candidates if (p / "_output").is_dir())
    )


def initialize():
    forbidden = {BASE, Path.home().resolve(), Path("/")}
    if RUN in forbidden or (RUN / "repo/.git").is_dir() or (RUN / ".git").is_dir():
        raise ValueError(f"Choose a separate run directory: {RUN}")
    RUN.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RUN / "init.lock"), timeout=5):
        if (RUN / "run.json").exists():
            cfg = config()
            if os.getenv("GKX_ASOF", cfg["asof"]) != cfg["asof"]:
                raise ValueError("Select a new GKX_RUN for a different as-of date.")
            for name, h in cfg["ops"].items():
                if digest(RUN / "ops" / name) != h:
                    raise ValueError(f"Frozen ops file changed: {name}")
            return
        occupied = set(p.name for p in RUN.iterdir()) - {
            "init.lock",
            "code",
            "ops",
            "logs",
        }
        if (
            occupied
            or (RUN / "code").exists()
            and not (RUN / "code/source.json").is_file()
        ):
            raise ValueError(f"Run directory is already in use: {RUN}")
        asof = dt.date.fromisoformat(os.getenv("GKX_ASOF", str(today())))
        if not dt.date(2016, 12, 31) <= asof <= today():
            raise ValueError("Invalid GKX_ASOF")
        profile = os.getenv("GKX_PROFILE", "midway")
        if profile not in ("midway", "strict"):
            raise ValueError("Unknown GKX_PROFILE")
        repo = (
            Path(os.getenv("GKX_REPO", str(BASE / "model-year-v1/repo")))
            .expanduser()
            .resolve()
        )
        if not (repo / "src/gkx/pipeline/model_tasks.py").is_file():
            if "GKX_REPO" in os.environ:
                raise ValueError(f"Year/model entry point missing in {repo}")
            repo = BASE / "repo"
        with tempfile.TemporaryDirectory(dir=RUN) as td:
            tmp = Path(td)
            if not (repo / "src/gkx/pipeline/model_tasks.py").is_file():
                repo = tmp / "upstream"
                cmd(
                    "git",
                    "clone",
                    "--quiet",
                    "--single-branch",
                    "--branch",
                    BRANCH,
                    "https://github.com/HanyangLiu17/p12_gu_kelly_xiu_2020.git",
                    repo,
                )
                cmd("git", "-C", repo, "checkout", "--quiet", PIN)
            frozen = tmp / "code"
            frozen.mkdir()
            for name in ("src", "reports", "assets"):
                shutil.copytree(
                    repo / name,
                    frozen / name,
                    ignore=shutil.ignore_patterns(
                        "__pycache__", "*.pyc", ".env", "*.aux", "*.log"
                    ),
                )
            shutil.copy2(repo / "chartbook.toml", frozen / "chartbook.toml")
            origin = {
                "path": str(repo) if repo != tmp / "upstream" else "pinned upstream",
                "head": cmd("git", "-C", repo, "rev-parse", "HEAD"),
                "working_tree": cmd(
                    "git",
                    "-C",
                    repo,
                    "status",
                    "--short",
                    "--",
                    "src",
                    "reports",
                    "assets",
                    "chartbook.toml",
                ),
            }
            origin["files"] = {
                str(p.relative_to(frozen)): digest(p)
                for p in sorted(frozen.rglob("*"))
                if p.is_file()
            }
            save(frozen / "source.json", origin)
            if (RUN / "code").exists():
                if read(RUN / "code/source.json") != origin:
                    raise ValueError(
                        "Interrupted initialization uses different source. Choose a new GKX_RUN."
                    )
            else:
                frozen.rename(RUN / "code")
        (RUN / "ops").mkdir(exist_ok=True)
        for name in OPS:
            shutil.copy2(KIT / name, RUN / "ops" / name)
        (RUN / "logs").mkdir(exist_ok=True)
        save(
            RUN / "run.json",
            {
                "asof": str(asof),
                "base": str(BASE),
                "run": str(RUN),
                "profile": profile,
                "created_host": socket.getfqdn(),
                "python": sys.executable,
                "wrds_user": os.getenv("WRDS_USER") or os.getenv("WRDS_USERNAME", ""),
                "goyal_url": os.getenv("GKX_GOYAL_URL", ""),
                "ops": {n: digest(RUN / "ops" / n) for n in OPS},
                "source_head": origin["head"],
            },
        )
        print(
            f"Frozen working tree {origin['head']} from {origin['path']} through {asof}; profile {profile}",
            flush=True,
        )


def verify_code():
    for file, h in read(RUN / "code/source.json")["files"].items():
        if digest(RUN / "code" / file) != h:
            raise ValueError(f"Frozen source changed: {file}")


if __name__ == "__main__":
    if not (RUN / "run.json").is_file():
        if sys.version_info < (3, 11):
            sys.exit("Use the project's Python 3.12 environment.")
        for package in (
            "numpy",
            "pandas",
            "pyarrow",
            "sklearn",
            "torch",
            "filelock",
            "psycopg",
            "openpyxl",
            "decouple",
            "pypdf",
        ):
            try:
                importlib.import_module(package)
            except ImportError as exc:
                sys.exit(f"Cannot import {package} in {sys.executable}: {exc}")
    initialize()
    # Workers use the interpreter from the first initialization, even after a new SSH login.
    interpreter = RUN / "python.path"
    if not interpreter.exists():
        temporary = interpreter.with_name(f"python.path.{os.getpid()}")
        temporary.write_text(config()["python"] + "\n", encoding="utf-8")
        temporary.replace(interpreter)
    sys.path.insert(0, str(RUN / "ops"))
    from controller import policy

    policy()
