"""Start the private English Midway console from the local project checkout."""

import argparse
import hmac
import json
import os
import secrets
import shlex
import subprocess
import sys
import threading
import time
import tomllib
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from catalog import datasets
from transport import Connection

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/console.css": ("console.css", "text/css"),
    "/console.js": ("console.js", "text/javascript"),
}
MODELS = (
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


class Service:
    def __init__(self, connection, local):
        self.link, self.local = connection, local
        self.cache, self.guard = {}, threading.RLock()
        self.transfer_lock = threading.Lock()
        self.transfer = {"state": "Idle"}
        self.attach = {}

    def cached(self, key, seconds):
        with self.guard:
            now = time.monotonic()
            if key not in self.cache or now - self.cache[key][0] >= seconds:
                self.cache[key] = now, self.link.rpc(key)
            return self.cache[key][1]

    def move(self, action, ident):
        if not self.transfer_lock.acquire(blocking=False):
            raise ValueError("A transfer is already in progress.")

        def update(name, current, total):
            self.transfer = {
                "state": "Transferring",
                "file": name,
                "bytes": current,
                "total": total,
            }

        self.transfer = {"state": "Starting"}

        def worker():
            try:
                if action == "upload":
                    item = next(
                        (s for s in datasets([self.local])[0] if s["id"] == ident), None
                    )
                    if not item:
                        raise ValueError(
                            "Select a published snapshot in the configured local directory."
                        )
                    result = self.link.upload(Path(item["path"]), update)
                else:
                    parent = (
                        self.local.parent
                        if (self.local / "manifest.json").is_file()
                        else self.local
                    )
                    result = (
                        self.link.results if action == "results" else self.link.download
                    )(ident, parent, update)
                self.transfer = {"state": "Complete", "path": result}
                with self.guard:
                    self.cache.pop("overview", None)
            except Exception as exc:
                self.transfer = {"state": "Failed", "error": str(exc)}
            finally:
                self.transfer_lock.release()

        threading.Thread(target=worker, daemon=True).start()
        return {"started": True}

    def handle(self, action, params):
        if action == "overview":
            data = dict(self.cached("overview", 25))
            local, issues = datasets([self.local])
            return dict(
                data,
                local=local,
                local_issues=issues,
                local_directory=str(self.local),
                transfer=self.transfer,
                models=MODELS,
                release=self.link.cfg["commit"][:12],
                account=self.link.cfg["account"],
            )
        if action in ("limits", "recent", "lineage"):
            return self.cached(action, 240 if action == "limits" else 60)
        if action == "transfer":
            return self.transfer
        if action in ("upload", "download", "results"):
            return self.move(action, params["id"])
        if action == "wrds":
            argv = self.attach.get(params["name"])
            if not argv:
                raise ValueError(
                    "Start or reconnect to the named refresh in this session first."
                )
            if os.name == "nt":
                subprocess.Popen(argv, creationflags=subprocess.CREATE_NEW_CONSOLE)
            return {
                "command": subprocess.list2cmdline(argv)
                if os.name == "nt"
                else shlex.join(argv)
            }
        if action not in (
            "policy",
            "set_policy",
            "performance",
            "inspect_source",
            "grid",
            "submit",
            "pause",
            "resume",
            "retry",
            "detail",
            "fresh",
            "reconnect",
        ):
            raise ValueError("Unknown operation.")
        result = self.link.rpc(action, params)
        if action == "fresh":
            self.attach[params["name"]] = [
                "ssh",
                "-tt",
                "-p",
                str(self.link.cfg["port"]),
                self.link.cfg["user"] + "@" + result["host"],
                result["command"],
            ]
            result["terminal"] = (
                subprocess.list2cmdline if os.name == "nt" else shlex.join
            )(self.attach[params["name"]])
        if action not in ("detail", "grid", "inspect_source", "performance", "policy"):
            with self.guard:
                self.cache.pop("overview", None)
        return result


def server(service, port, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, content_type="application/json"):
            if content_type == "application/json":
                body = json.dumps(body, allow_nan=False, default=str).encode()
            self.send_response(code)
            for k, v in {
                "Content-Type": content_type,
                "Content-Length": str(len(body)),
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'self'; connect-src 'self'; style-src 'self'; "
                "script-src 'self'; frame-ancestors 'none'; form-action 'none'; base-uri 'none'",
            }.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            return self.headers.get("Host") in {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }

        def do_GET(self):
            path = urlsplit(self.path).path
            if not self.valid_host() or path not in ASSETS:
                return self.send(404, {"error": "Not found"})
            name, mime = ASSETS[path]
            self.send(200, (HERE / name).read_bytes(), mime)

        def do_POST(self):
            origin = self.headers.get("Origin")
            if (
                not self.valid_host()
                or (origin and origin != "http://" + self.headers["Host"])
                or not hmac.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + token
                )
            ):
                return self.send(
                    403,
                    {
                        "error": "Open the private address printed by the local launcher."
                    },
                )
            if (
                self.path != "/api"
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send(404, {"error": "JSON endpoint not found."})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 1 <= size <= 131072:
                    raise ValueError("Invalid request size.")
                req = json.loads(self.rfile.read(size))
                self.send(200, service.handle(req["action"], req.get("params", {})))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                self.send(400, {"error": str(exc) or type(exc).__name__})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def options(argv=None):
    defaults = tomllib.loads((ROOT.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))[
        "tool"
    ]["gkx"]["midway_console"]
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "host",
        "user",
        "wrds_user",
        "account",
        "base",
        "run",
        "remote_data",
        "remote_python",
        "campaigns_dir",
    ):
        p.add_argument(
            "--" + name.replace("_", "-"),
            default=defaults[name],
            help=f"Default: {defaults[name]}",
        )
    p.add_argument(
        "--local-data",
        type=Path,
        default=ROOT / "_data",
        help="Local snapshot, data root, or download directory",
    )
    p.add_argument(
        "--port",
        type=int,
        default=defaults["http_port"],
        help="Local HTTP port (0 selects a free port)",
    )
    p.add_argument("--ssh-port", type=int, default=22)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument(
        "--inspect",
        action="store_true",
        help="Print discovery and resource limits, then exit",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = options(argv)
    if not args.user:
        args.user = os.environ.get("MIDWAY_USER", "")
        if not args.user and sys.stdin.isatty():
            args.user = input("Midway CNetID: ").strip()
        if not args.user:
            raise SystemExit("Supply your Midway CNetID with --user.")
    args.wrds_user = args.wrds_user or os.environ.get("WRDS_USERNAME", "")
    base = args.base.format(user=args.user).rstrip("/")
    cfg = dict(
        host=args.host,
        user=args.user,
        port=args.ssh_port,
        wrds_user=args.wrds_user,
        account=args.account,
        base=base,
        run=args.run.format(user=args.user, base=base),
        data=args.remote_data.format(user=args.user, base=base),
        campaigns=args.campaigns_dir.format(user=args.user, base=base),
        space=base + "/gkx-console",
        python=args.remote_python.format(user=args.user, base=base),
    )
    if (
        any(
            not cfg[k].startswith("/") or ".." in cfg[k].split("/")
            for k in ("base", "run", "data", "python", "campaigns")
        )
        or base == "/"
    ):
        raise SystemExit("Use absolute POSIX project, data and interpreter paths.")
    cfg["commit"] = subprocess.check_output(
        ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
    ).strip()
    local = args.local_data.expanduser().resolve()
    if local.name == "manifest.json" and local.is_file():
        local = local.parent
    print(
        f"Connecting to {cfg['user']}@{cfg['host']} · deploying Git {cfg['commit'][:12]}",
        flush=True,
    )
    link = Connection(cfg, ROOT)
    try:
        link.open()
        service = Service(link, local)
        if args.inspect:
            print(
                json.dumps(
                    {k: service.handle(k, {}) for k in ("overview", "limits")}, indent=2
                )
            )
            return
        link.rpc("reconnect")
        token = secrets.token_urlsafe(32)
        with server(service, args.port, token) as httpd:
            address = f"http://127.0.0.1:{httpd.server_port}/#{token}"
            print(
                f"Open this private link on this computer:\n{address}\nCtrl+C closes the local console.",
                flush=True,
            )
            if not args.no_browser:
                webbrowser.open(address)
            httpd.serve_forever()
    except KeyboardInterrupt:
        return
    finally:
        link.close()


if __name__ == "__main__":
    main()
