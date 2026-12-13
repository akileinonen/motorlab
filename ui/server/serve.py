#!/usr/bin/env python3
"""Local web server for the motorlab UI.

    python ui/server/serve.py            # http://127.0.0.1:8765
    python ui/server/serve.py --port 9000 --open

Serves the built frontend (ui/server/static) and the JSON API:

    GET  /api/catalog
    POST /api/<route>     body: {"design": {...}, ...keyword options}

Responses are ``{"ok": true, "data": ...}`` or
``{"ok": false, "error": {"type": ..., "message": ...}}``.
Standard library only; binds to localhost by default.
"""
from __future__ import annotations

import argparse
import inspect
import json
import mimetypes
import sys
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))      # run from a checkout without installing

import api  # noqa: E402

STATIC = HERE / "static"
MAX_BODY = 2_000_000


def call_route(name: str, body: dict) -> dict:
    """Dispatch one API call; always returns the response envelope."""
    try:
        if name == "catalog":
            return {"ok": True, "data": api.catalog()}
        fn = api.ROUTES.get(name)
        if fn is None:
            return {"ok": False, "error": {"type": "not_found", "message": f"unknown route '{name}'"}}
        if not isinstance(body, dict):
            raise api.DesignError("request body must be a JSON object")
        params = inspect.signature(fn).parameters
        unknown = set(body) - set(params)
        if unknown:
            raise api.DesignError(f"unknown options for {name}: {sorted(unknown)}")
        return {"ok": True, "data": fn(**body)}
    except api.DesignError as e:
        return {"ok": False, "error": {"type": "design", "message": str(e)}}
    except Exception as e:  # noqa: BLE001 - report every failure to the UI
        traceback.print_exc()
        return {"ok": False, "error": {"type": "internal", "message": f"{type(e).__name__}: {e}"}}


class Handler(BaseHTTPRequestHandler):
    server_version = "motorlab-ui/1"

    def _send(self, code: int, payload: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, obj: dict, code: int = 200):
        self._send(code, json.dumps(obj, allow_nan=False).encode(), "application/json")

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path.startswith("/api/"):
            self._json(call_route(path[5:].strip("/"), {}))
            return
        rel = path.lstrip("/") or "index.html"
        target = (STATIC / rel).resolve()
        if STATIC.resolve() not in target.parents or not target.is_file():
            target = STATIC / "index.html"            # single-page app fallback
        if not target.is_file():
            self._send(503, b"UI bundle not built. Run: cd ui && npm install && npm run build",
                       "text/plain")
            return
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self._send(200, target.read_bytes(), ctype)

    def do_POST(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if not path.startswith("/api/"):
            self._json({"ok": False, "error": {"type": "not_found", "message": "not found"}}, 404)
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("request too large")
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError as e:
            self._json({"ok": False, "error": {"type": "bad_request", "message": str(e)}}, 400)
            return
        self._json(call_route(path[5:].strip("/"), body))

    def log_message(self, fmt, *args):
        if self.server.verbose:           # type: ignore[attr-defined]
            super().log_message(fmt, *args)


def main(argv=None):
    ap = argparse.ArgumentParser(description="motorlab UI server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="open the browser")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.verbose = a.verbose               # type: ignore[attr-defined]
    url = f"http://{a.host}:{a.port}"
    print(f"motorlab UI on {url}  (Ctrl+C to stop)")
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
