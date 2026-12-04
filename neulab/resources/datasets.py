from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Optional

from ..errors import NotFoundError
from ._base import JSON, Resource, items, norm_time


class Datasets(Resource):
    """Curated trace datasets in Observe (selection, curation, immutable versions) and Lab imports."""

    def list(self, agent: str) -> list:
        return items(self._t.get(self._obs(self._uid(agent), "/datasets"), limit=100))

    def create(self, agent: str, name: str) -> JSON:
        return self._t.request("POST", self._obs(self._uid(agent), "/datasets"), json_body={"name": name})

    def get(self, agent: str, dataset_id: str) -> JSON:
        for ds in self._cursor_pages(self._obs(self._uid(agent), "/datasets"), {}):
            if ds.get("id") == dataset_id:
                return ds
        raise NotFoundError(404, f"dataset {dataset_id} not found", error_code="DATASET_NOT_FOUND")

    def _revision(self, agent: str, dataset_id: str) -> int:
        return int(self.get(agent, dataset_id)["revision"])

    def add_traces(self, agent: str, dataset_id: str, run_ids: Sequence[str]) -> JSON:
        return self._t.request(
            "POST",
            self._obs(self._uid(agent), f"/datasets/{dataset_id}/traces"),
            json_body={"revision": self._revision(agent, dataset_id), "run_ids": list(run_ids)},
        )

    def from_spans(
        self,
        agent: str,
        dataset_id: str,
        *,
        since=None,
        until=None,
        days: int = 30,
        holdout_percent: int = 15,
        target: str = "each_call",
        step: Optional[str] = None,
        max_runs: int = 100,
        run_status: str = "succeeded",
    ) -> JSON:
        """Add the traces behind a span query. The split (train/holdout) is assigned per conversation,
        so turns of one conversation never land on both sides."""
        body = {
            "revision": self._revision(agent, dataset_id),
            "target": target,
            "holdout_percent": holdout_percent,
            "max_runs": max_runs,
            "days": days,
        }
        for k, v in {
            "step": step,
            "since": norm_time(since),
            "until": norm_time(until),
            "run_status": run_status,
        }.items():
            if v:
                body[k] = v
        return self._t.request(
            "POST", self._obs(self._uid(agent), f"/datasets/{dataset_id}/traces/from-spans"), json_body=body
        )

    def iter_entries(self, agent: str, dataset_id: str, *, state: Optional[str] = None) -> Iterable[JSON]:
        return self._cursor_pages(
            self._obs(self._uid(agent), f"/datasets/{dataset_id}/traces"), {"state": state} if state else {}
        )

    def entries(self, agent: str, dataset_id: str, *, state: Optional[str] = None) -> list:
        """Entries with state, split, verdict, training gates and PII status."""
        return list(self.iter_entries(agent, dataset_id, state=state))

    def curate(
        self,
        agent: str,
        dataset_id: str,
        entry_id: str,
        *,
        state: str = "included",
        verdict: str = "unreviewed",
        notes: str = "",
        split: Optional[str] = None,
        labels: Optional[Sequence[str]] = None,
    ) -> JSON:
        """Include or exclude one entry. ``verdict="verified"`` needs ``notes``. A conversation's split is
        fixed once assigned; ``split`` only applies to entries that have none yet."""
        cur = next((e for e in self.iter_entries(agent, dataset_id) if e.get("id") == entry_id), None)
        if cur is None:
            raise NotFoundError(
                404, f"entry {entry_id} not found in dataset {dataset_id}", error_code="ENTRY_NOT_FOUND"
            )
        body = {
            "revision": cur["revision"],
            "state": state,
            "verdict": verdict,
            "notes": notes,
            "split": split or cur.get("split") or "train",
            "labels": list(labels) if labels is not None else (cur.get("labels") or []),
        }
        return self._t.request(
            "PUT", self._obs(self._uid(agent), f"/datasets/{dataset_id}/traces/{entry_id}"), json_body=body
        )

    def auto_curate(
        self,
        agent: str,
        dataset_id: str,
        *,
        require: Sequence[str] = ("outcome_success",),
        exclude_negative_feedback: bool = True,
    ) -> JSON:
        """Include gate-passing, PII-clean, signal-verified entries; exclude the rest, duplicates and
        anything Observe flags as leaking across splits. Human verdicts are never overridden."""
        return self._t.request(
            "POST",
            f"/api/v1/platform/datasets/{self._uid(agent)}/{dataset_id}/auto-curate",
            json_body={"require": list(require), "exclude_negative_feedback": exclude_negative_feedback},
        )

    def pii_scan(self, agent: str, dataset_id: str) -> JSON:
        return self._t.request(
            "POST",
            self._obs(self._uid(agent), f"/datasets/{dataset_id}/pii-scan"),
            json_body={"revision": self._revision(agent, dataset_id)},
        )

    def quality(self, agent: str, dataset_id: str) -> JSON:
        """Quality report: duplicates, leakage between splits (including earlier datasets), balance."""
        return self._t.request("POST", self._obs(self._uid(agent), f"/datasets/{dataset_id}/quality"), json_body={})

    def publish(self, agent: str, dataset_id: str, description: str = "") -> JSON:
        """Freeze the included entries as an immutable version (refused with 422 if quality checks fail)."""
        return self._t.request(
            "POST",
            self._obs(self._uid(agent), f"/datasets/{dataset_id}/versions"),
            json_body={"revision": self._revision(agent, dataset_id), "description": description},
        )

    def versions(self, agent: str, dataset_id: str) -> list:
        return items(self._t.get(self._obs(self._uid(agent), f"/datasets/{dataset_id}/versions")))

    def import_to_lab(
        self,
        agent: str,
        *,
        lab_project_id: str,
        export_id: str,
        version_id: str,
        dataset_id: Optional[str] = None,
        kind: str = "sft",
        name: Optional[str] = None,
    ) -> JSON:
        """Import a governed export into the Training Lab (row lineage kept). The result's
        ``latest.id`` is the Lab dataset version to train on (also returned as ``version_id``)."""
        a = self._client.agents.resolve(agent)
        body = {
            "name": name or f"observe-{export_id[:8]}-{kind}",
            "kind": kind,
            "observe_project_uid": a["project_uid"],
            "observe_agent_id": a.get("agent_id"),
            "observe_export_id": export_id,
            "observe_dataset_version_id": version_id,
            "consent_proof": {
                "training_use": "tenant",
                "reviewed": True,
                "pii_scanned": True,
                "source_dataset": dataset_id,
            },
        }
        out = self._t.request("POST", f"/api/v1/lab/projects/{lab_project_id}/datasets/import-observe", json_body=body)
        if isinstance(out, dict):
            out["version_id"] = (out.get("latest") or {}).get("id")
        return out

    def lab_list(self, lab_project_id: str) -> list:
        return items(self._t.get(f"/api/v1/lab/projects/{lab_project_id}/datasets"))
