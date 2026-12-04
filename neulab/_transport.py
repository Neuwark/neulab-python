"""HTTP transport: stdlib only, typed errors, safe retries, streaming downloads."""

from __future__ import annotations

import json
import platform
import random
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any, Callable, Optional

from ._version import __version__
from .errors import APIConnectionError, APIError, APITimeoutError, error_for

RETRY_STATUSES = {429, 502, 503, 504}
IDEMPOTENT = {"GET", "HEAD", "PUT", "DELETE", "OPTIONS"}


def _clean(params: Optional[Mapping[str, Any]]) -> dict:
    out = {}
    for k, v in (params or {}).items():
        if v is None:
            continue
        out[k] = ("true" if v else "false") if isinstance(v, bool) else v
    return out


class Transport:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = 60.0,
        max_retries: int = 3,
        user_agent_suffix: str = "",
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self._sleep = sleep
        self.user_agent = (
            f"neulab-python/{__version__} python/{platform.python_version()} "
            f"{platform.system().lower()}" + (f" {user_agent_suffix}" if user_agent_suffix else "")
        )

    # ── core ────────────────────────────────────────────────────────────────
    def _open(
        self,
        method: str,
        path: str,
        *,
        params=None,
        json_body: Any = None,
        accept: str = "application/json",
        timeout: Optional[float] = None,
    ):
        """Send with retries; returns an open HTTP response (caller closes it)."""
        url = self.base_url + path
        q = _clean(params)
        if q:
            url += "?" + urllib.parse.urlencode(q, doseq=True)
        data = None if json_body is None else json.dumps(json_body).encode("utf-8")
        headers = {"Authorization": f"Bearer {self.api_key}", "User-Agent": self.user_agent, "Accept": accept}
        if data is not None:
            headers["Content-Type"] = "application/json"

        attempt = 0
        while True:
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                return urllib.request.urlopen(req, timeout=timeout or self.timeout)  # noqa: S310 (https enforced in config)
            except urllib.error.HTTPError as exc:
                raw = exc.read()
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                # Retry reads and anything rejected before processing (429); never replay a POST the
                # server may have executed (5xx on POST is surfaced to the caller instead).
                if (
                    exc.code in RETRY_STATUSES
                    and attempt < self.max_retries
                    and (method in IDEMPOTENT or exc.code == 429)
                ):
                    attempt += 1
                    self._sleep(self._backoff(attempt, retry_after))
                    continue
                raise self._api_error(exc.code, raw, method, path, exc.headers) from None
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
                reason = getattr(exc, "reason", exc)
                timed_out = isinstance(reason, (socket.timeout, TimeoutError)) or isinstance(
                    exc, (socket.timeout, TimeoutError)
                )
                if method in IDEMPOTENT and attempt < self.max_retries:
                    attempt += 1
                    self._sleep(self._backoff(attempt, None))
                    continue
                cls = APITimeoutError if timed_out else APIConnectionError
                raise cls(f"{method} {path}: cannot reach {self.base_url}: {reason}") from None

    @staticmethod
    def _backoff(attempt: int, retry_after: Optional[str]) -> float:
        if retry_after:
            try:
                return min(60.0, max(0.0, float(retry_after)))
            except ValueError:
                pass
        return min(30.0, 0.5 * 2 ** (attempt - 1)) + random.uniform(0, 0.25)

    @staticmethod
    def _api_error(status: int, raw: bytes, method: str, path: str, headers) -> APIError:
        text = raw.decode("utf-8", errors="replace")
        body: Any = None
        code, detail = None, ""
        try:
            body = json.loads(text) if text else None
        except ValueError:
            body = None
        if isinstance(body, dict):
            code = body.get("error_code") if isinstance(body.get("error_code"), str) else None
            d = body.get("detail")
            detail = d if isinstance(d, str) else (json.dumps(d) if d is not None else "")
            if not detail and body.get("message"):
                detail = str(body["message"])
        if not detail:
            detail = text[:500]
        rid = headers.get("X-Request-ID") if headers else None
        return error_for(status)(status, detail, error_code=code, method=method, path=path, body=body, request_id=rid)

    # ── helpers ─────────────────────────────────────────────────────────────
    def request(
        self, method: str, path: str, *, params=None, json_body: Any = None, timeout: Optional[float] = None
    ) -> Any:
        with self._open(method, path, params=params, json_body=json_body, timeout=timeout) as resp:
            raw = resp.read()
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise APIError(200, f"response is not JSON: {raw[:200]!r}", method=method, path=path) from exc

    def get(self, path: str, **params) -> Any:
        return self.request("GET", path, params=params)

    def raw(self, method: str, path: str, *, params=None, timeout: Optional[float] = None) -> bytes:
        with self._open(method, path, params=params, accept="*/*", timeout=timeout) as resp:
            return resp.read()

    def download(
        self, path: str, dest, *, params=None, chunk_size: int = 1 << 20, timeout: Optional[float] = None
    ) -> int:
        """Stream a response body to a binary file object; returns bytes written."""
        n = 0
        with self._open("GET", path, params=params, accept="*/*", timeout=timeout) as resp:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    return n
                dest.write(chunk)
                n += len(chunk)
