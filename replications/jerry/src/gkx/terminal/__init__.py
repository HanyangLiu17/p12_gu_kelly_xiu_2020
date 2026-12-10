"""Serve the local experiment interface and validate incoming requests."""

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copyfileobj
from urllib.parse import parse_qs, unquote, urlsplit

from .jobs import Experiments


def serve(root, port=8765):
    from ..models import MODEL_NAMES, model_grid

    app = Experiments(root)
    template = Path(__file__).with_name("index.html").read_bytes()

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
