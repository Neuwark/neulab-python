from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import IO, Any, Optional, Union

from ..errors import NotFoundError, OperationFailedError
from ._base import JSON, Resource, items, new_key, norm_time, poll

PathLike = Union[str, "os.PathLike[str]"]

# Trace states Observe accepts a review for.
FINISHED_TRACE = frozenset({"completed", "succeeded", "failed", "incomplete", "cancelled", "canceled"})


class Traces(Resource):
    """Agent traces (runs and their spans) from Observe, through the platform's scope-checked proxy."""

    def iter(
        self,
        agent: str,
        *,
        since=None,
        until=None,
        days: int = 30,
        status: Optional[str] = None,
        model: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> Iterator[JSON]:
        """Yield runs newest first, following Observe's keyset pagination."""
        uid = self._uid(agent)
        q = {
            "since": norm_time(since),
            "until": norm_time(until),
            "days": days,
            "status": status,
            "model": model,
            "limit": 100,
        }
        seen = 0
        while True:
            page = self._t.get(self._obs(uid, "/runs"), **q)
            for run in items(page):
                if limit is not None and seen >= limit:
                    return
                yield run
                seen += 1
            nb = page.get("next_before") if isinstance(page, dict) else None
            if not nb:
                return
            q["before"], q["before_id"] = nb, page.get("next_before_id")

    def list(self, agent: str, **filters) -> list:
        """Like :meth:`iter` but returns a list (default ``limit=50``)."""
        filters.setdefault("limit", 50)
        return list(self.iter(agent, **filters))

    def get(self, agent: str, run_id: str) -> JSON:
        return self._t.get(self._obs(self._uid(agent), f"/runs/{run_id}"))

    def spans(self, agent: str, run_id: str) -> list:
        """Every LLM and tool call of a trace (all pages)."""
        return list(self._cursor_pages(self._obs(self._uid(agent), f"/runs/{run_id}/spans"), {}))

    def events(self, agent: str, run_id: str) -> list:
        return items(self._t.get(self._obs(self._uid(agent), f"/runs/{run_id}/events")))

    # ── human review: the verified signal curation requires ────────────────
    def quality(self, agent: str, run_id: str) -> JSON:
        """Feedback and outcome review recorded for a trace."""
        return self._t.get(f"/api/v1/neu-deep-agent/{self._uid(agent)}/runs/{run_id}/quality")

    def record_outcome(
        self,
        agent: str,
        run_id: str,
        *,
        outcome: str,
        objective: str,
        evidence: str = "",
        checked: bool = False,
        wait_timeout: float = 120.0,
        poll_interval: float = 2.0,
    ) -> JSON:
        """Record an owner outcome review (``success|partial|failure|unknown``; scope ``traces:feedback``).

        Only traces with a checked outcome pass the curation gate (``verified_by=owner_outcome``)
        and can enter training. Any outcome other than ``unknown`` needs ``checked=True`` and evidence.

        Observe ingests traces asynchronously, so a run that just finished may not be reviewable yet.
        This waits up to ``wait_timeout`` seconds for the trace to reach a finished state (0 to skip).
        """
        if outcome != "unknown" and (not checked or not evidence.strip()):
            raise ValueError("an outcome other than 'unknown' needs checked=True and evidence of how you verified it")
        uid = self._uid(agent)
        if wait_timeout:
            self.wait_finished(uid, run_id, timeout=wait_timeout, poll_interval=poll_interval)
        base = f"/api/v1/neu-deep-agent/{uid}/runs/{run_id}"
        cur = self._t.get(f"{base}/quality")
        rev = (cur.get("outcome") or {}).get("revision", 0) if isinstance(cur, dict) else 0
        return self._t.request(
            "PUT",
            f"{base}/quality/outcome",
            json_body={
                "revision": int(rev or 0),
                "outcome": outcome,
                "objective": objective,
                "evidence": evidence,
                "checked": checked,
            },
        )

    def wait_finished(self, agent: str, run_id: str, *, timeout: float = 120.0, poll_interval: float = 2.0) -> JSON:
        """Wait until Observe has ingested the trace and it is finished; returns the trace."""
        uid = self._uid(agent)

        def fetch():
            try:
                return self.get(uid, run_id)
            except NotFoundError:  # not ingested yet
                return {}

        return poll(fetch, lambda t: t.get("status") in FINISHED_TRACE, interval=poll_interval, timeout=timeout,
                    what=f"trace {run_id}", sleep=self._client._sleep)

    # ── governed exports (dataset versions, with per-row lineage) ──────────
    def export(
        self,
        agent: str,
        dataset_id: str,
        version_id: str,
        *,
        format: str = "chat",
        split: str = "all",
        call_target: Optional[str] = "each_call",
        wait: bool = True,
        timeout: float = 600.0,
        poll_interval: float = 2.0,
    ) -> JSON:
        """Create an export of an immutable dataset version; returns the export job (``state=completed``)."""
        uid = self._uid(agent)
        body: dict = {"format": format, "split": split, "idempotency_key": new_key()}
        if call_target:
            body["call_target"] = call_target
        exp = self._t.request(
            "POST", self._obs(uid, f"/datasets/{dataset_id}/versions/{version_id}/exports"), json_body=body
        )
        if not wait:
            return exp

        def fetch():
            for it in items(self._t.get(self._obs(uid, f"/datasets/{dataset_id}/exports"), limit=100)):
                if it.get("id") == exp["id"]:
                    return it
            return {"id": exp["id"], "state": "pending"}

        job = poll(
            fetch,
            lambda j: j.get("state") in ("completed", "failed"),
            interval=poll_interval,
            timeout=timeout,
            what=f"export {exp['id']}",
            sleep=self._client._sleep,
        )
        if job.get("state") == "failed":
            raise OperationFailedError(f"export {exp['id']} failed: {job.get('error')}", job)
        return job

    def download(
        self, agent: str, export_id: str, path: Optional[PathLike] = None, *, provenance: bool = False
    ) -> Union[bytes, int]:
        """NDJSON content of an export. With ``path`` streams to the file and returns the row count.

        ``provenance=True`` returns the lineage rows (dataset, version, run, span, hashes) instead.
        """
        api = self._obs(self._uid(agent), f"/exports/{export_id}/content")
        params = {"provenance": True} if provenance else None
        if path is None:
            return self._t.raw("GET", api, params=params, timeout=600)
        with open(path, "wb") as fh:
            self._t.download(api, fh, params=params, timeout=600)
        with open(path, "rb") as fh:
            return sum(1 for line in fh if line.strip())

    def iter_rows(self, agent: str, export_id: str, *, provenance: bool = False) -> Iterator[JSON]:
        for line in self.download(agent, export_id, provenance=provenance).splitlines():
            if line.strip():
                yield json.loads(line)

    def dump(self, agent: str, fh: IO[str], *, include_events: bool = False, **filters) -> int:
        """Raw dump of a time window: one JSON line per trace with its spans (and events). Returns the count."""
        n = 0
        for run in self.iter(agent, **filters):
            row: dict[str, Any] = {"run": run, "spans": self.spans(agent, run["id"])}
            if include_events:
                row["events"] = self.events(agent, run["id"])
            fh.write(json.dumps(row) + "\n")
            n += 1
        return n
