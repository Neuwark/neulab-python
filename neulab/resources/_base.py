from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, Callable, Optional

from ..errors import WaitTimeoutError

if TYPE_CHECKING:
    from .._client import Neulab

JSON = Any


def new_key() -> str:
    return uuid.uuid4().hex


def items(page: Any) -> list:
    """List payloads come either as a bare list or as ``{"items": [...]}``."""
    if isinstance(page, list):
        return page
    if isinstance(page, dict) and isinstance(page.get("items"), list):
        return page["items"]
    return []


def norm_time(value: Any) -> Optional[str]:
    """Accept datetime, date or str ('2026-12-01' becomes midnight UTC, as the CLI does)."""
    if value is None:
        return None
    if isinstance(value, datetime):  # naive datetimes are taken as UTC
        return value.isoformat() if value.tzinfo else value.isoformat() + "Z"
    if isinstance(value, date):
        return value.isoformat() + "T00:00:00Z"
    s = str(value)
    return s + "T00:00:00Z" if len(s) == 10 else s


def poll(
    fetch: Callable[[], Any],
    done: Callable[[Any], bool],
    *,
    interval: float,
    timeout: Optional[float],
    what: str,
    on_update: Optional[Callable[[Any], None]] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        cur = fetch()
        if on_update:
            on_update(cur)
        if done(cur):
            return cur
        if deadline is not None and time.monotonic() >= deadline:
            raise WaitTimeoutError(f"{what} did not finish within {timeout:.0f}s", last=cur)
        sleep(interval)


class Resource:
    def __init__(self, client: Neulab):
        self._client = client
        self._t = client._transport

    def _uid(self, agent: str) -> str:
        return self._client.agents.resolve(agent)["project_uid"]

    @staticmethod
    def _obs(uid: str, sub: str) -> str:
        return f"/api/v1/platform/observe/{uid}{sub}"

    def _cursor_pages(self, path: str, params: dict, limit: Optional[int] = None) -> Iterator[dict]:
        """Follow Observe's ``next_cursor`` pagination."""
        q = {"limit": 100, **params}
        seen = 0
        while True:
            page = self._t.get(path, **q)
            for it in items(page):
                if limit is not None and seen >= limit:
                    return
                yield it
                seen += 1
            cur = page.get("next_cursor") if isinstance(page, dict) else None
            if not cur:
                return
            q["cursor"] = cur
