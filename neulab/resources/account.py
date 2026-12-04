from __future__ import annotations

import time
from typing import Optional

from ..errors import NotFoundError
from ._base import JSON, Resource, items, new_key, poll


class Account(Resource):
    def info(self) -> JSON:
        """User, authentication method, the key's scopes, project restriction and expiry."""
        return self._t.get("/api/v1/platform/account")


class Keys(Resource):
    """API keys. Creating and rotating keys needs a signed-in dashboard session, not a key."""

    def list(self) -> list:
        return items(self._t.get("/api/v1/platform/api-keys"))

    def get(self, key_id: str) -> JSON:
        return self._t.get(f"/api/v1/platform/api-keys/{key_id}")

    def usage(self, key_id: str, limit: int = 100) -> JSON:
        """Audit trail: every request (admitted or denied) and lifecycle event."""
        return self._t.get(f"/api/v1/platform/api-keys/{key_id}/usage", limit=limit)

    def revoke(self, key_id: str, reason: str = "revoked from SDK") -> JSON:
        return self._t.request("POST", f"/api/v1/platform/api-keys/{key_id}/revoke", json_body={"reason": reason})

    def delete(self, key_id: str) -> JSON:
        """Delete a key; its audit trail is kept."""
        return self._t.request("DELETE", f"/api/v1/platform/api-keys/{key_id}")


class Projects(Resource):
    def list(self, *, agents_only: bool = False) -> list:
        return items(self._t.get("/api/v1/platform/projects", agents_only=agents_only or None))


TERMINAL_RUN = {"succeeded", "failed", "cancelled", "timed_out", "waiting_approval", "rejected"}


class AgentModel(Resource):
    """Which model an agent uses: attach a deployment, detach, roll back, history."""

    def show(self, agent: str) -> JSON:
        return self._client.agents.resolve(agent, refresh=True)

    def history(self, agent: str) -> list:
        return items(self._t.get(f"/api/v1/models/agents/{self._uid(agent)}/bindings"))

    def attach(self, agent: str, deployment_id: str, notes: str = "attached with neulab SDK") -> JSON:
        """Make the agent use a deployed model (replaces the current one; the previous one is kept for rollback)."""
        out = self._t.request(
            "PUT",
            f"/api/v1/models/agents/{self._uid(agent)}/binding",
            json_body={"deployment_id": deployment_id, "notes": notes},
        )
        self._client.agents._forget()
        return out

    def detach(self, agent: str, restore_llm: Optional[str] = None) -> JSON:
        out = self._t.request(
            "DELETE", f"/api/v1/models/agents/{self._uid(agent)}/binding", params={"restore_llm": restore_llm}
        )
        self._client.agents._forget()
        return out

    def rollback(self, agent: str) -> JSON:
        out = self._t.request("POST", f"/api/v1/models/agents/{self._uid(agent)}/binding/rollback")
        self._client.agents._forget()
        return out


class Agents(Resource):
    _CACHE_SECONDS = 30.0

    def __init__(self, client):
        super().__init__(client)
        self.model = AgentModel(client)
        self._cache: Optional[tuple] = None

    def _forget(self) -> None:
        self._cache = None

    def list(self) -> list:
        """Agents this key can reach, with their current model and binding."""
        rows = items(self._t.get("/api/v1/platform/projects", agents_only=True))
        self._cache = (time.monotonic(), rows)
        return rows

    def resolve(self, ref: str, *, refresh: bool = False) -> JSON:
        """Find an agent by project uid, hash id or (unique, case-insensitive) name."""
        if isinstance(ref, dict):
            ref = ref.get("project_uid") or ""
        if refresh or not self._cache or time.monotonic() - self._cache[0] > self._CACHE_SECONDS:
            rows = self.list()
        else:
            rows = self._cache[1]
        by_name = []
        for a in rows:
            if ref in (a.get("project_uid"), a.get("hash_id")):
                return a
            if str(a.get("name", "")).lower() == str(ref).lower():
                by_name.append(a)
        if len(by_name) == 1:
            return by_name[0]
        if by_name:
            raise ValueError(f"agent name {ref!r} is ambiguous; use its project uid")
        raise NotFoundError(404, f"no agent {ref!r} among the agents this key can reach", error_code="AGENT_NOT_FOUND")

    def get(self, agent: str) -> JSON:
        return self.resolve(agent, refresh=True)

    def describe(self, agent: str) -> JSON:
        """Agent record plus its configuration (tools, instructions)."""
        a = dict(self.resolve(agent))
        a["configuration"] = self._t.get(f"/api/v1/neu-deep-agent/{a['project_uid']}/configuration")
        return a

    def create_session(self, agent: str) -> JSON:
        return self._t.request(
            "POST", f"/api/v1/neu-deep-agent/{self._uid(agent)}/sessions", json_body={"idempotency_key": new_key()}
        )

    def get_run(self, agent: str, run_id: str) -> JSON:
        return self._t.get(f"/api/v1/neu-deep-agent/{self._uid(agent)}/runs/{run_id}")

    def chat(
        self,
        agent: str,
        message: str,
        *,
        session_id: Optional[str] = None,
        wait: bool = True,
        timeout: float = 900.0,
        poll_interval: float = 3.0,
    ) -> JSON:
        """Send one message and (by default) wait for the run.

        Returns ``run_id``, ``session_id``, ``status``, ``model`` (the model that answered),
        ``usage``, ``answer`` and the full ``run`` record. The run is also a trace in Observe.
        """
        uid = self._uid(agent)
        base = f"/api/v1/neu-deep-agent/{uid}"
        if not session_id:
            session_id = self._t.request("POST", f"{base}/sessions", json_body={"idempotency_key": new_key()})["id"]
        run = self._t.request(
            "POST",
            f"{base}/sessions/{session_id}/messages",
            json_body={"content": message, "idempotency_key": new_key()},
        )
        run_id = run["id"]
        if wait and run.get("status") not in TERMINAL_RUN:
            run = poll(
                lambda: self._t.get(f"{base}/runs/{run_id}"),
                lambda r: r.get("status") in TERMINAL_RUN,
                interval=poll_interval,
                timeout=timeout,
                what=f"run {run_id}",
                sleep=self._client._sleep,
            )
        output = run.get("output") if isinstance(run.get("output"), dict) else {}
        return {
            "run_id": run_id,
            "session_id": session_id,
            "status": run.get("status"),
            "model": run.get("model") or run.get("llm"),
            "usage": run.get("usage"),
            "answer": output.get("text"),
            "run": run,
        }


__all__ = ["Account", "Keys", "Projects", "Agents", "AgentModel"]
