"""Session-based client (dashboard login), kept for existing scripts. New code should use
:class:`neulab.Neulab`, which authenticates with an account API key and covers the whole platform.

Original description: zero-dependency client for NeuLab Account-Level LLM Training & Deployment.

Parity with every UI action:
  - create_spec() / list_specs()
  - upload_dataset() / upload_eval_benchmark()
  - train() / wait() / get_step_traces() / get_behavioral_summary()
  - quick_deploy_checkpoint() / compare_versions() / evaluate_frontier()
  - assign_to_agent() / unbind_agent()
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from .errors import NeuLabError


class NeuLabClient:
    """Typed client for NeuLab Training Lab (`/api/v1/lab/*`) and Account Model Library (`/api/v1/models/*`)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8007",
        token: Optional[str] = None,
        timeout: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _req(self, method: str, path: str, body: Any = None, params: Optional[dict[str, Any]] = None) -> Any:
        url = f"{self.base_url}{path}"
        if params:
            qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
            if qs:
                url = f"{url}?{qs}"
        headers = {"Accept": "application/json", "local-timezone": "UTC"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raise NeuLabError(exc.code, exc.read().decode("utf-8", errors="replace")[:500]) from exc

    def login(self, email: str, password: str) -> str:
        res = self._req("POST", "/api/v1/auth/login", {"email": email, "password": password})
        self.token = res["access_token"]
        return str(self.token)

    # ── Account Workspaces, Datasets & Unified Specs ─────────────────────────

    def ensure_workspace(self, name: str = "Default Training Lab") -> dict[str, Any]:
        rows = self._req("GET", "/api/v1/lab/projects")
        for r in rows:
            if r["name"] == name:
                return r
        return self._req("POST", "/api/v1/lab/projects", {"name": name})

    def upload_dataset(
        self, workspace_id: str, *, name: str, kind: str, content: str, format: str = "jsonl"
    ) -> dict[str, Any]:
        return self._req(
            "POST",
            f"/api/v1/lab/projects/{workspace_id}/datasets/upload",
            {"name": name, "kind": kind, "format": format, "content": content},
        )

    def create_spec(
        self,
        *,
        name: str,
        description: Optional[str] = None,
        env_class: str = "neulab_text",
        train_dataset_version_id: Optional[str] = None,
        eval_dataset_version_id: Optional[str] = None,
        custom_reward_id: Optional[str] = None,
        default_max_tokens: int = 4096,
        default_max_turns: int = 10,
    ) -> dict[str, Any]:
        return self._req(
            "POST",
            "/api/v1/lab/specs",
            {
                "name": name,
                "description": description,
                "env_class": env_class,
                "train_dataset_version_id": train_dataset_version_id,
                "eval_dataset_version_id": eval_dataset_version_id,
                "custom_reward_id": custom_reward_id,
                "default_max_tokens": default_max_tokens,
                "default_max_turns": default_max_turns,
            },
        )

    def list_specs(self) -> list[dict[str, Any]]:
        return self._req("GET", "/api/v1/lab/specs")

    # ── Training, Rollout Traces & Behavioral Diagnostics ────────────────────

    def train(
        self,
        workspace_id: str,
        *,
        name: str,
        dataset_version_id: str,
        base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        method: str = "rl_dppo",
        compute_profile: str = "starter-1x-a100",
        max_steps: int = 14,
        max_cost_usd: float = 5.0,
        source_model_version_id: Optional[str] = None,
        eval_dataset_version_id: Optional[str] = None,
        **extra_spec: Any,
    ) -> dict[str, Any]:
        spec = {
            "spec_version": 2,
            "engine": "fast_peft",
            "method": method,
            "fine_tune_mode": "lora",
            "base_model": base_model,
            "source_model_version_id": source_model_version_id,
            "dataset_version_id": dataset_version_id,
            "eval_dataset_version_id": eval_dataset_version_id,
            "compute_profile": compute_profile,
            "orchestrator": "lambda_direct",
            "max_steps": max_steps,
            "max_cost_usd": max_cost_usd,
            **extra_spec,
        }
        return self._req("POST", f"/api/v1/lab/projects/{workspace_id}/jobs", {"name": name, "spec": spec})

    def wait(self, job_id: str, *, poll_seconds: float = 10.0, timeout_seconds: float = 900.0) -> dict[str, Any]:
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            cur = self._req("GET", f"/api/v1/lab/jobs/{job_id}")
            if cur["status"] in ("SUCCEEDED", "FAILED", "CANCELLED") and cur.get("infra_status") == "terminated":
                return cur
            time.sleep(poll_seconds)
        raise TimeoutError(f"Training job {job_id} did not finish within {timeout_seconds}s")

    def get_step_traces(self, job_id: str, step: int, phase: str = "train") -> dict[str, Any]:
        return self._req("GET", f"/api/v1/lab/jobs/{job_id}/steps/{step}/traces", params={"phase": phase})

    def get_behavioral_summary(self, job_id: str) -> dict[str, Any]:
        return self._req("GET", f"/api/v1/lab/jobs/{job_id}/behavioral-summary")

    # ── 1-Click Deploy, Frontier Evals & Multi-Agent Assignment ──────────────

    def quick_deploy_checkpoint(
        self, job_id: str, checkpoint_id: str, *, model_name: Optional[str] = None, async_staging: bool = True
    ) -> dict[str, Any]:
        return self._req(
            "POST",
            f"/api/v1/lab/jobs/{job_id}/checkpoints/{checkpoint_id}/quick-deploy",
            {"model_name": model_name, "async_staging": async_staging},
        )

    def evaluate_frontier(
        self, deployment_id: str, *, eval_dataset_version_id: Optional[str] = None, max_items: int = 8
    ) -> dict[str, Any]:
        return self._req(
            "POST",
            "/api/v1/lab/frontier-evals",
            {
                "deployment_id": deployment_id,
                "eval_dataset_version_id": eval_dataset_version_id,
                "max_items": max_items,
            },
        )

    def compare_versions(
        self, model_id: str, *, version_a: Optional[str] = None, version_b: Optional[str] = None
    ) -> dict[str, Any]:
        return self._req(
            "GET",
            f"/api/v1/models/{model_id}/compare",
            params={"version_a": version_a, "version_b": version_b},
        )

    def assign_to_agent(self, project_uid: str, deployment_id: str, notes: str = "") -> dict[str, Any]:
        return self._req(
            "PUT",
            f"/api/v1/models/agents/{project_uid}/binding",
            {"deployment_id": deployment_id, "notes": notes},
        )

    def unbind_agent(self, project_uid: str, restore_llm: Optional[str] = None) -> dict[str, Any]:
        return self._req(
            "DELETE",
            f"/api/v1/models/agents/{project_uid}/binding",
            params={"restore_llm": restore_llm},
        )
