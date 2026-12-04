from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Optional

from ..errors import OperationFailedError
from ._base import JSON, Resource, items, poll

FAILED_DEPLOYMENT = {"failed", "error", "deleted"}


class Models(Resource):
    """Model library: register checkpoints, deploy, test (including tool calling), undeploy."""

    def list(self) -> list:
        return items(self._t.get("/api/v1/models"))

    def get(self, model_id: str) -> JSON:
        """Versions, lineage (job, checkpoint, dataset), cost and deployments."""
        return self._t.get(f"/api/v1/models/{model_id}/details")

    def register(
        self, checkpoint_id: str, *, name: Optional[str] = None, parent_model_id: Optional[str] = None
    ) -> JSON:
        """Register a trained checkpoint (use the ``hf_export`` one). The result's ``version_id`` is the
        new version to deploy."""
        body: dict = {"checkpoint_id": checkpoint_id}
        if name:
            body["name"] = name
        if parent_model_id:
            body["parent_model_id"] = parent_model_id
        out = self._t.request("POST", "/api/v1/models/register-from-checkpoint", json_body=body)
        versions = (out.get("versions") or []) if isinstance(out, dict) else []
        if versions:
            out["version_id"] = versions[-1].get("id")
        return out

    def connections(self) -> list:
        """Provider connections a model can be deployed to (no secrets)."""
        return items(self._t.get("/api/v1/models/connections"))

    def deploy(
        self,
        model_id: str,
        version_id: str,
        *,
        connection_id: Optional[str] = None,
        region: Optional[str] = None,
        imported_model_name: Optional[str] = None,
        wait: bool = False,
        timeout: float = 7200.0,
        poll_interval: float = 30.0,
        on_update: Optional[Callable[[JSON], None]] = None,
    ) -> JSON:
        """Deploy a version. ``connection_id`` is required when more than one provider is active, so a
        model never lands on an unintended (and possibly billed) provider."""
        if not connection_id:
            active = [c for c in self.connections() if (c.get("status") or "active") == "active"]
            if not active:
                raise ValueError("no active provider connection; add one in the dashboard")
            if len(active) > 1:
                choices = ", ".join(f"{c.get('id')} ({c.get('provider')})" for c in active)
                raise ValueError(f"{len(active)} active provider connections; pass connection_id= one of: {choices}")
            connection_id = active[0]["id"]
            region = region or active[0].get("region")
        body: dict = {"connection_id": connection_id, "async_staging": True}
        if region:
            body["region"] = region
        if imported_model_name:
            body["imported_model_name"] = imported_model_name
        dep = self._t.request("POST", f"/api/v1/models/{model_id}/versions/{version_id}/deploy", json_body=body)
        if wait:
            dep = self.wait(dep["id"], timeout=timeout, poll_interval=poll_interval, on_update=on_update)
        return dep

    def deployments(self) -> list:
        return items(self._t.get("/api/v1/models/deployments/list"))

    def status(self, deployment_id: str) -> JSON:
        """Refresh the deployment from the provider and return it (status, provider model id, errors)."""
        return self._t.request("POST", f"/api/v1/models/deployments/{deployment_id}/poll")

    def wait(
        self,
        deployment_id: str,
        *,
        timeout: float = 7200.0,
        poll_interval: float = 30.0,
        on_update: Optional[Callable[[JSON], None]] = None,
    ) -> JSON:
        dep = poll(
            lambda: self.status(deployment_id),
            lambda d: d.get("status") == "active" or d.get("status") in FAILED_DEPLOYMENT,
            interval=poll_interval,
            timeout=timeout,
            what=f"deployment {deployment_id}",
            on_update=on_update,
            sleep=self._client._sleep,
        )
        if dep.get("status") != "active":
            raise OperationFailedError(
                f"deployment {deployment_id} ended {dep.get('status')}: {dep.get('error_detail')}", dep
            )
        return dep

    def test(
        self,
        deployment_id: str,
        prompt: str = "Hello! Briefly introduce yourself in one sentence.",
        *,
        system: Optional[str] = None,
        tools: Optional[Sequence[Mapping[str, Any]]] = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        timeout: float = 600.0,
    ) -> JSON:
        """Test inference. With ``tools`` (OpenAI-style schemas) the call goes through the agent's model
        adapter and reports ``tool_calling``, ``tool_calls`` and ``unknown_tools``."""
        body: dict = {"prompt": prompt, "max_tokens": max_tokens, "temperature": temperature}
        if system:
            body["system"] = system
        if tools is not None:
            body["tools"] = [dict(t) for t in tools]
        return self._t.request(
            "POST", f"/api/v1/models/deployments/{deployment_id}/test-invoke", json_body=body, timeout=timeout
        )

    def undeploy(self, deployment_id: str) -> JSON:
        """Delete a deployment. Refused with ConflictError (DEPLOYMENT_IN_USE) while an agent uses it."""
        return self._t.request("DELETE", f"/api/v1/models/deployments/{deployment_id}")


class Docs(Resource):
    def markdown(self) -> str:
        """The API & CLI reference generated from the live API (every operation and its scope)."""
        return self._t.raw("GET", "/api/v1/platform/docs.md").decode("utf-8")

    def download(self, path: str = "neulab-api-cli-reference.md") -> str:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.markdown())
        return path


class Workflows(Resource):
    def export(self, agent: str) -> JSON:
        """Everything needed to reproduce an agent's training lineage: agent, model bindings, continuous
        policy, datasets with versions, full job records and the account's own deployments."""
        a = self._client.agents.resolve(agent, refresh=True)
        uid = a["project_uid"]
        doc: dict[str, Any] = {
            "schema": "neulab.workflow/v1",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "api_url": self._t.base_url,
            "agent": a,
        }

        def soft(key: str, fn):
            try:
                doc[key] = fn()
            except Exception as exc:  # partial exports are still useful; record why a part is missing
                doc[key] = {"unavailable": str(exc)}

        soft("model_bindings", lambda: self._client.agents.model.history(uid))
        soft("continuous_training", lambda: self._client.continuous.get(uid))

        def datasets():
            out = []
            for ds in self._client.datasets.list(uid):
                row = dict(ds)
                try:
                    row["versions"] = self._client.datasets.versions(uid, ds["id"])
                except Exception:
                    pass
                out.append(row)
            return out

        soft("datasets", datasets)
        soft("training_jobs", self._client.training.list)
        soft(
            "deployments",
            lambda: [
                d
                for d in self._client.models.deployments()
                if d.get("resource_kind") not in ("foundation", "inference_profile")
            ],
        )
        return doc
