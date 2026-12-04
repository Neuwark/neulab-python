from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Callable, Optional

from ..errors import OperationFailedError
from ._base import JSON, Resource, items, new_key, poll

TERMINAL_JOB = {"SUCCEEDED", "FAILED", "CANCELLED"}


class LabProjects(Resource):
    def list(self) -> list:
        return items(self._t.get("/api/v1/lab/projects"))

    def create(self, name: str) -> JSON:
        return self._t.request("POST", "/api/v1/lab/projects", json_body={"name": name})


class Training(Resource):
    """Training Lab jobs: estimate, submit, monitor (status, logs, metrics, events, checkpoints), cancel."""

    def __init__(self, client):
        super().__init__(client)
        self.projects = LabProjects(client)

    def estimate(self, lab_project_id: str, spec: Mapping[str, Any]) -> JSON:
        return self._t.request(
            "POST",
            f"/api/v1/lab/projects/{lab_project_id}/jobs/estimate",
            json_body={"name": "estimate", "spec": dict(spec)},
        )

    def create(
        self, lab_project_id: str, *, name: str, spec: Mapping[str, Any], idempotency_key: Optional[str] = None
    ) -> JSON:
        """Submit a job. ``spec`` is a JobSpec (method, base_model, dataset_version_id, max_steps,
        max_cost_usd, eval_dataset_version_id, eval_base_before_train, …). Pass an ``idempotency_key``
        to make retries safe: the same key returns the same job instead of starting a second one."""
        return self._t.request(
            "POST",
            f"/api/v1/lab/projects/{lab_project_id}/jobs",
            json_body={"name": name, "spec": dict(spec), "idempotency_key": idempotency_key or new_key()},
        )

    def list(self) -> list:
        return items(self._t.get("/api/v1/lab/jobs"))

    def get(self, job_id: str) -> JSON:
        return self._t.get(f"/api/v1/lab/jobs/{job_id}")

    def wait(
        self,
        job_id: str,
        *,
        poll_interval: float = 20.0,
        timeout: Optional[float] = None,
        on_update: Optional[Callable[[JSON], None]] = None,
        raise_on_failure: bool = True,
    ) -> JSON:
        """Block until the job is SUCCEEDED, FAILED or CANCELLED. ``on_update`` receives every poll."""
        job = poll(
            lambda: self.get(job_id),
            lambda j: j.get("status") in TERMINAL_JOB,
            interval=poll_interval,
            timeout=timeout,
            what=f"training job {job_id}",
            on_update=on_update,
            sleep=self._client._sleep,
        )
        if raise_on_failure and job.get("status") == "FAILED":
            raise OperationFailedError(
                f"training job {job_id} failed: {job.get('error_code')} {job.get('error_detail')}", job
            )
        return job

    def logs(self, job_id: str, *, after_id: int = 0) -> JSON:
        """One page of log chunks after ``after_id`` (``{"chunks": [...]}``)."""
        return self._t.get(f"/api/v1/lab/jobs/{job_id}/logs", after_id=after_id)

    def iter_logs(self, job_id: str, *, follow: bool = False, poll_interval: float = 5.0) -> Iterator[str]:
        """Yield log lines; with ``follow=True`` keep tailing until the job finishes."""
        after = 0
        while True:
            chunks = (self.logs(job_id, after_id=after) or {}).get("chunks") or []
            before = after
            for ch in chunks:
                after = max(after, int(ch.get("id") or after))
                yield from str(ch.get("content") or ch.get("text") or "").splitlines()
            if chunks and after > before:
                continue  # more pages may follow; a page that does not advance the cursor ends the drain
            if not follow or self.get(job_id).get("status") in TERMINAL_JOB:
                return
            self._client._sleep(poll_interval)

    def metrics(self, job_id: str) -> JSON:
        """``{"series": {"train/loss": [{"step", "value"}, ...], "eval/loss": [...], ...}}``"""
        return self._t.get(f"/api/v1/lab/jobs/{job_id}/metrics")

    def events(self, job_id: str) -> list:
        return items(self._t.get(f"/api/v1/lab/jobs/{job_id}/events"))

    def checkpoints(self, job_id: str) -> list:
        """Checkpoints (``lora_adapter``, ``hf_export``) with size, sha256 and step. Register the hf_export."""
        return items(self._t.get(f"/api/v1/lab/jobs/{job_id}/checkpoints"))

    def cancel(self, job_id: str, mode: str = "drain") -> JSON:
        """``drain`` finishes the step and keeps a checkpoint; ``now`` stops immediately."""
        if mode not in ("drain", "now"):
            raise ValueError("mode must be 'drain' or 'now'")
        return self._t.request("POST", f"/api/v1/lab/jobs/{job_id}/cancel", json_body={"mode": mode})

    def evaluate(self, job_id: str) -> list:
        """Base vs trained on the held-out eval set. The base value is the pre-training evaluation the
        runner logs at step 0 of each ``eval/*`` series (``eval_base_before_train=True``)."""
        series = (self.metrics(job_id) or {}).get("series") or {}
        rows = []
        for key, pts in sorted(series.items()):
            if not key.startswith("eval/") or not pts:
                continue
            name = key[len("eval/") :]
            trained = pts[-1].get("value")
            base = None
            if len(pts) > 1 and pts[0].get("step") == 0:
                base = pts[0].get("value")
            elif series.get(f"base/{name}"):
                base = series[f"base/{name}"][-1].get("value")
            delta = trained - base if isinstance(trained, (int, float)) and isinstance(base, (int, float)) else None
            rows.append({"metric": name, "base": base, "trained": trained, "delta": delta})
        return rows


class Continuous(Resource):
    """Recurring trace → dataset → training cycle per agent. Cycles train; they never deploy."""

    def list(self) -> list:
        return items(self._t.get("/api/v1/platform/continuous-training"))

    def get(self, agent: str) -> JSON:
        return self._t.get(f"/api/v1/platform/continuous-training/{self._uid(agent)}")

    def enable(
        self,
        agent: str,
        *,
        lab_project_id: str,
        job_spec: Mapping[str, Any],
        interval_days: int = 7,
        min_new_rows: int = 50,
        holdout_percent: int = 15,
        call_target: str = "each_call",
        require: Sequence[str] = ("outcome_success",),
        step: Optional[str] = None,
    ) -> JSON:
        body = {
            "lab_project_id": lab_project_id,
            "interval_days": interval_days,
            "min_new_rows": min_new_rows,
            "call_target": call_target,
            "holdout_percent": holdout_percent,
            "require": list(require),
            "job_spec": dict(job_spec),
            "enabled": True,
        }
        if step:
            body["step"] = step
        return self._t.request("PUT", f"/api/v1/platform/continuous-training/{self._uid(agent)}", json_body=body)

    def run(self, agent: str, *, dry_run: bool = False, timeout: float = 900.0) -> JSON:
        """Run one cycle now. ``dry_run`` reports what would be selected without creating anything."""
        return self._t.request(
            "POST",
            f"/api/v1/platform/continuous-training/{self._uid(agent)}/run",
            params={"dry_run": True} if dry_run else None,
            timeout=timeout,
        )

    def disable(self, agent: str) -> JSON:
        return self._t.request("DELETE", f"/api/v1/platform/continuous-training/{self._uid(agent)}")
