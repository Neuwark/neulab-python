"""A real HTTP server on 127.0.0.1 with per-test routes, so tests exercise the SDK over the wire."""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest


class FakeAPI:
    def __init__(self):
        self.routes = []  # (method, regex, handler)
        self.calls = []  # (method, path, query, body, headers)
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # keep test output quiet
                pass

            def _handle(self):
                u = urlparse(self.path)
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                body = json.loads(raw) if raw else None
                query = {k: v[0] for k, v in parse_qs(u.query).items()}
                server.calls.append((self.command, u.path, query, body, dict(self.headers)))
                for method, rx, fn in server.routes:
                    m = rx.fullmatch(u.path)
                    if method == self.command and m:
                        out = fn(query=query, body=body, headers=dict(self.headers), **m.groupdict())
                        status, payload, extra = (out + (None,))[:3] if isinstance(out, tuple) else (200, out, None)
                        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                        self.send_response(status)
                        self.send_header("Content-Type", "application/json")
                        for k, v in (extra or {}).items():
                            self.send_header(k, v)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                data = json.dumps({"detail": f"no route {self.command} {u.path}"}).encode()
                self.send_response(404)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PUT = do_DELETE = _handle

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def on(self, method: str, pattern: str, handler):
        """``pattern`` is a regex over the path; named groups are passed to the handler.
        A handler returns a payload, or ``(status, payload[, headers])``."""
        if not callable(handler):
            value = handler
            handler = lambda **_: value  # noqa: E731
        self.routes.insert(0, (method, re.compile(pattern), handler))

    def calls_to(self, method: str, path_rx: str):
        rx = re.compile(path_rx)
        return [c for c in self.calls if c[0] == method and rx.fullmatch(c[1])]

    def close(self):
        self.httpd.shutdown()


AGENT = {
    "project_uid": "11111111-2222-3333-4444-555555555555",
    "hash_id": "abc123",
    "name": "Claims Analyst",
    "agent_id": 1,
    "model": "dep:old",
    "custom_model": True,
}


@pytest.fixture
def api():
    a = FakeAPI()
    a.on("GET", r"/api/v1/platform/projects", lambda query, **_: [AGENT])
    yield a
    a.close()


@pytest.fixture
def client(api, monkeypatch, tmp_path):
    from neulab import Neulab

    monkeypatch.setenv("NEULAB_CONFIG_DIR", str(tmp_path / "cfg"))  # never read the developer's real profile
    for k in ("NEULAB_API_KEY", "NEULAB_API_URL", "NEULAB_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    return Neulab(api_key="nk_0123456789ab_secret", base_url=api.url, _sleep=lambda s: None)
