"""Local experiment launcher and browser for the files written by the CLI."""

import json
import mimetypes
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from shutil import copyfileobj
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

from settings import COST_GRID_BPS, run_dirs

from .data import snapshot_path


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def _write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _ts():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Experiments:
    def __init__(self, root):
        self.root = Path(root).resolve() if root is not None else None
        self.data_dir, self.output_dir = run_dirs(self.root)
        self.jobs = self.output_dir / "terminal"
        self.jobs.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.active = None

    def launch(self, request):
        from .models import MODEL_NAMES, check_candidates

        action = request.get("action", "run")
        mode = request.get("data", "debug")
        profile = request.get("profile", "midway")
        device = request.get("device", "cpu")
        if (
            action not in ("run", "train", "replay", "report", "prepare")
            or mode not in ("debug", "real")
            or profile not in ("midway", "strict")
        ):
            raise ValueError("Unknown action, data source, or profile.")
        if device not in ("cpu", "auto", "cuda"):
            raise ValueError("Unknown device.")
        models = request.get("models", [])
        if not isinstance(models, list) or any(m not in MODEL_NAMES for m in models):
            raise ValueError("Select model names from the list.")
        year = request.get("year")
        if year is not None and (type(year) is not int or not 1900 <= year <= 2200):
            raise ValueError("The prediction year must be a four-digit integer.")
        grid = request.get("grid") or {}
        if not isinstance(grid, dict) or any(
            m not in (models or MODEL_NAMES)
            or not isinstance(v, list)
            or not v
            or not all(isinstance(candidate, dict) for candidate in v)
            for m, v in grid.items()
        ):
            raise ValueError(
                "The grid must map selected model names to nonempty lists of candidate objects."
            )
        for model, candidates in grid.items():
            check_candidates(model, candidates)
        cost_args = []
        if action in ("run", "report"):
            from .costs import parse_cost_grid

            costs = parse_cost_grid(request.get("cost_bps", COST_GRID_BPS))
            cost_args = ["--cost-bps", ",".join(f"{value:g}" for value in costs)]
        if action == "prepare" and (models or grid or year):
            raise ValueError(
                "Preparation uses the entire panel. Clear model, grid, and year selections."
            )
        snapshot_args = []
        if mode == "real" and action in ("prepare", "run"):
            config = _read_json(snapshot_path(self.data_dir, False) / "manifest.json").get(
                "config", {}
            )
            if not all(config.get(key) for key in ("start", "end", "inputs")):
                raise ValueError(
                    "First prepare the real-data snapshot interactively using the CLI and your WRDS credentials."
                )
            snapshot_args = [
                "--inputs",
                config["inputs"],
            ]

        with self.lock:
            if self.active is not None:
                raise ValueError("A job is already running in this terminal.")
            identifier = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
            directory = self.jobs / identifier
            directory.mkdir()
            args = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve().parents[1] / "run_gkx.py"),
                action,
                "--data",
                mode,
                "--profile",
                profile,
                *(["--root", str(self.root)] if self.root is not None else []),
            ]
            args.extend(snapshot_args + cost_args)
            if action in ("train", "run", "replay"):
                args += ["--device", device]
            if models:
                args += ["--models", ",".join(dict.fromkeys(models))]
            if year:
                args += ["--year", str(year)]
            if grid:
                _write_json(directory / "grid.json", grid)
                args += ["--grid", str(directory / "grid.json")]
            meta = {
                "id": identifier,
                **{
                    k: v
                    for k, v in request.items()
                    if k in ("action", "data", "profile", "models", "year", "device")
                },
                "started": _ts(),
                "state": "running",
                "command": args[3:],
            }
            log = directory / "job.log"
            try:
                with log.open("ab") as output:
                    child = subprocess.Popen(
                        args,
                        stdin=subprocess.DEVNULL,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                    )
            except OSError as exc:
                _write_json(
                    directory / "job.json", {**meta, "state": "failed", "error": str(exc)}
                )
                raise ValueError(str(exc)) from exc
            _write_json(directory / "job.json", {**meta, "pid": child.pid})
            self.active = identifier

            def finish():
                code = child.wait()
                with self.lock:
                    _write_json(
                        directory / "job.json",
                        {
                            **meta,
                            "exit": code,
                            "state": "finished" if code == 0 else "failed",
                            "ended": _ts(),
                        },
                    )
                    self.active = None

            threading.Thread(target=finish, daemon=True).start()
            return identifier

    def status(self, identifier=None):
        entries = sorted(self.jobs.glob("*/job.json"), reverse=True)[:40]
        history = [_read_json(path) for path in entries]
        identifier = identifier or (history[0].get("id") if history else None)
        if identifier and identifier not in {job.get("id") for job in history}:
            raise ValueError("Unknown job.")
        tail = ""
        if identifier:
            log = self.jobs / identifier / "job.log"
            if log.exists():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 12000))
                    tail = stream.read().decode("utf-8", "replace")
        for job in history:
            if job.get("state") == "running" and job.get("id") != self.active:
                job["state"] = "detached"  # Previous terminal session owns the child.
        return {"jobs": history, "active": self.active, "log": tail}

    def summaries(self):
        import pyarrow.parquet as parquet
        from .features import CHARS

        rows = []
        for mode in ("debug", "real"):
            directory = snapshot_path(self.data_dir, mode == "debug")
            manifest = directory / "manifest.json"
            if not manifest.exists():
                continue
            tables = []
            for path in sorted(directory.glob("*.parquet")):
                metadata = parquet.read_metadata(path)
                tables.append(
                    {
                        "name": path.name,
                        "rows": metadata.num_rows,
                        "columns": metadata.num_columns,
                        "mb": round(path.stat().st_size / 1e6, 2),
                    }
                )
            coverage = (
                parquet.read_table(
                    directory / "coverage.parquet", columns=["date", "stocks", *CHARS]
                )
                .to_pandas()
                .sort_values("date")
            )
            last = coverage.iloc[-1]
            denominators = int(coverage["stocks"].sum()), int(last["stocks"])
            fractions = (
                {
                    name: [
                        round(int(coverage[name].sum()) / denominators[0], 4),
                        round(int(last[name]) / denominators[1], 4),
                    ]
                    for name in CHARS
                }
                if min(denominators) > 0
                else {}
            )
            rows.append(
                {
                    "data": mode,
                    "tables": tables,
                    "manifest": _read_json(manifest),
                    "last": str(last["date"])[:10],
                    "coverage": fractions,
                }
            )
        return rows

    def artifacts(self):
        base = self.output_dir
        if not base.is_dir():
            return []
        paths = [
            p
            for section in base.rglob("exhibits")
            if section.is_dir()
            for p in section.rglob("*")
            if p.is_file() and p.suffix.lower() in (".csv", ".json", ".png", ".pdf", ".tex")
        ]
        paths.extend(base.rglob("fit.json"))
        relative = (p.relative_to(base) for p in paths)
        return sorted(
            p.as_posix() for p in relative if not any(part.startswith(".") for part in p.parts)
        )


def serve(root, port=8765):
    from .models import MODEL_NAMES, model_grid

    app = Experiments(root)
    template = Path(__file__).with_suffix(".html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, content, mime="application/json"):
            payload = (
                content
                if isinstance(content, bytes)
                else json.dumps(content, ensure_ascii=False).encode()
            )
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def local_host(self):
            return self.headers.get("Host") in (
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            )

        def do_GET(self):
            if not self.local_host():
                return self.send_error(403)
            url = urlsplit(self.path)
            params = parse_qs(url.query)
            try:
                if url.path == "/":
                    self.respond(template, "text/html; charset=utf-8")
                elif url.path == "/api/models":
                    self.respond(list(MODEL_NAMES))
                elif url.path == "/api/grid":
                    model, profile, mode = (
                        params[key][0] for key in ("model", "profile", "data")
                    )
                    if (
                        model not in MODEL_NAMES
                        or profile not in ("strict", "midway")
                        or mode not in ("real", "debug")
                    ):
                        raise ValueError("Unknown grid selection.")
                    self.respond(model_grid(model, profile, mode == "debug"))
                elif url.path == "/api/status":
                    self.respond(app.status(params.get("job", [None])[0]))
                elif url.path == "/api/catalog":
                    self.respond({"data": app.summaries(), "artifacts": app.artifacts()})
                elif url.path.startswith("/result/"):
                    relative = unquote(url.path[len("/result/") :])
                    base = app.output_dir.resolve()
                    file = (base / relative).resolve()
                    if not file.is_relative_to(base) or relative not in app.artifacts():
                        return self.send_error(404)
                    self.send_response(200)
                    self.send_header(
                        "Content-Type",
                        mimetypes.guess_type(file)[0] or "application/octet-stream",
                    )
                    self.send_header("Content-Length", str(file.stat().st_size))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    with file.open("rb") as stream:
                        copyfileobj(stream, self.wfile)
                else:
                    self.send_error(404)
            except (ValueError, KeyError, OSError) as err:
                self.send_error(400, str(err).encode("ascii", "replace").decode())

        def do_POST(self):
            origin = self.headers.get("Origin")
            if not self.local_host() or (origin and origin != f"http://{self.headers['Host']}"):
                return self.send_error(403)
            if (
                self.path != "/api/jobs"
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send_error(400)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Request must contain at most 64 KiB of JSON.")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object.")
                self.respond({"id": app.launch(payload)})
            except (ValueError, TypeError) as err:
                self.respond({"error": str(err)})

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as httpd:
        print(f"Experiment terminal: http://127.0.0.1:{httpd.server_port}/", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
