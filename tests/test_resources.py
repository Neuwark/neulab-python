import json

import pytest
from conftest import AGENT

import neulab

UID = AGENT["project_uid"]
OBS = f"/api/v1/platform/observe/{UID}"


def test_agent_resolution_by_uid_hash_and_name(api, client):
    assert client.agents.resolve(UID)["name"] == "Claims Analyst"
    assert client.agents.resolve("abc123")["project_uid"] == UID
    assert client.agents.resolve("claims analyst")["project_uid"] == UID
    with pytest.raises(neulab.NotFoundError):
        client.agents.resolve("nobody")
    api.on("GET", r"/api/v1/platform/projects", [AGENT, {**AGENT, "project_uid": "x", "hash_id": "y"}])
    with pytest.raises(ValueError, match="ambiguous"):
        client.agents.resolve("Claims Analyst", refresh=True)


def test_traces_iter_follows_keyset_pages_and_limit(api, client):
    def runs(query, **_):
        if "before" not in query:
            return {"items": [{"id": "r1"}, {"id": "r2"}], "next_before": "t2", "next_before_id": "r2"}
        assert (query["before"], query["before_id"]) == ("t2", "r2")
        return {"items": [{"id": "r3"}], "next_before": None}

    api.on("GET", OBS + "/runs", runs)
    assert [r["id"] for r in client.traces.iter("Claims Analyst", since="2026-12-01")] == ["r1", "r2", "r3"]
    first = api.calls_to("GET", OBS + "/runs")[0][2]
    assert first["since"] == "2026-12-01T00:00:00Z" and first["limit"] == "100"
    assert [r["id"] for r in client.traces.list(UID, limit=2)] == ["r1", "r2"]


def test_spans_follow_cursor(api, client):
    def spans(query, **_):
        return {"items": [{"id": "s1"}], "next_cursor": "c2"} if "cursor" not in query else {"items": [{"id": "s2"}]}

    api.on("GET", OBS + "/runs/r1/spans", spans)
    assert [s["id"] for s in client.traces.spans(UID, "r1")] == ["s1", "s2"]


def test_record_outcome_uses_current_revision_and_validates(api, client):
    base = f"/api/v1/neu-deep-agent/{UID}/runs/r1"
    # Observe ingests the trace after the run ends: not found, then running, then finished.
    states = iter([(404, {"detail": "not found"}), {"id": "r1", "status": "running"}])
    api.on("GET", OBS + "/runs/r1", lambda **_: next(states, {"id": "r1", "status": "succeeded"}))
    api.on("GET", base + "/quality", {"outcome": {"revision": 2}})
    api.on("PUT", base + "/quality/outcome", lambda body, **_: {**body, "revision": body["revision"] + 1})
    out = client.traces.record_outcome(
        UID, "r1", outcome="success", objective="net payable", evidence="checked", checked=True
    )
    assert out["revision"] == 3 and out["checked"] is True
    assert len(api.calls_to("GET", OBS + "/runs/r1")) == 3
    api.on("GET", OBS + "/runs/r2", {"id": "r2", "status": "running"})
    with pytest.raises(neulab.WaitTimeoutError):
        client.traces.record_outcome(UID, "r2", outcome="failure", objective="x", evidence="e", checked=True,
                                     wait_timeout=0.05, poll_interval=0.01)
    with pytest.raises(ValueError):
        client.traces.record_outcome(UID, "r1", outcome="success", objective="x")


def test_export_waits_and_downloads_with_provenance(api, client, tmp_path):
    api.on(
        "POST",
        OBS + "/datasets/d1/versions/v1/exports",
        lambda body, **_: {"id": "e1", "state": "pending", "echo": body},
    )
    states = iter(["running", "completed"])
    api.on("GET", OBS + "/datasets/d1/exports", lambda **_: {"items": [{"id": "e1", "state": next(states)}]})
    job = client.traces.export(UID, "d1", "v1", format="steps", split="train")
    assert job["state"] == "completed"
    sent = api.calls_to("POST", OBS + "/datasets/d1/versions/v1/exports")[0][3]
    assert sent["format"] == "steps" and sent["split"] == "train" and sent["idempotency_key"]

    api.on(
        "GET",
        OBS + "/exports/e1/content",
        lambda query, **_: (200, b'{"p":1}\n' if query.get("provenance") == "true" else b'{"a":1}\n{"a":2}\n'),
    )
    assert client.traces.download(UID, "e1", tmp_path / "rows.jsonl") == 2
    assert [r["p"] for r in client.traces.iter_rows(UID, "e1", provenance=True)] == [1]


def test_failed_export_raises(api, client):
    api.on("POST", OBS + "/datasets/d1/versions/v1/exports", {"id": "e2"})
    api.on("GET", OBS + "/datasets/d1/exports", {"items": [{"id": "e2", "state": "failed", "error": "disk"}]})
    with pytest.raises(neulab.OperationFailedError, match="disk"):
        client.traces.export(UID, "d1", "v1")


def test_dataset_writes_send_the_current_revision(api, client):
    api.on("GET", OBS + "/datasets", {"items": [{"id": "d1", "revision": 7}]})
    api.on("POST", OBS + "/datasets/d1/traces/from-spans", lambda body, **_: body)
    api.on("POST", OBS + "/datasets/d1/versions", lambda body, **_: {"id": "v9", **body})
    sel = client.datasets.from_spans(UID, "d1", since="2026-12-01", holdout_percent=0)
    assert sel["revision"] == 7 and sel["holdout_percent"] == 0 and sel["since"] == "2026-12-01T00:00:00Z"
    assert client.datasets.publish(UID, "d1", "cycle 2")["revision"] == 7


def test_curate_keeps_split_and_labels(api, client):
    api.on(
        "GET",
        OBS + "/datasets/d1/traces",
        {"items": [{"id": "e1", "revision": 3, "split": "holdout", "labels": ["keep"]}]},
    )
    api.on("PUT", OBS + "/datasets/d1/traces/e1", lambda body, **_: body)
    out = client.datasets.curate(UID, "d1", "e1", state="excluded", verdict="rejected", notes="leak")
    assert out == {
        "revision": 3,
        "state": "excluded",
        "verdict": "rejected",
        "notes": "leak",
        "split": "holdout",
        "labels": ["keep"],
    }


def test_import_to_lab_returns_version_id(api, client):
    api.on(
        "POST",
        r"/api/v1/lab/projects/L1/datasets/import-observe",
        lambda body, **_: {"id": "lab-ds", "latest": {"id": "lab-v1"}, "echo": body},
    )
    out = client.datasets.import_to_lab(
        UID, lab_project_id="L1", export_id="e1234567890", version_id="v1", dataset_id="d1"
    )
    assert out["version_id"] == "lab-v1"
    assert out["echo"]["observe_project_uid"] == UID and out["echo"]["observe_agent_id"] == 1


def test_chat_waits_for_the_run(api, client):
    base = f"/api/v1/neu-deep-agent/{UID}"
    api.on("POST", base + "/sessions", {"id": "s1"})
    api.on("POST", base + "/sessions/s1/messages", {"id": "run1", "status": "queued"})
    states = iter(
        [
            {"id": "run1", "status": "running"},
            {"id": "run1", "status": "succeeded", "model": "dep:new", "output": {"text": "#### 24500"}},
        ]
    )
    api.on("GET", base + "/runs/run1", lambda **_: next(states))
    out = client.agents.chat("Claims Analyst", "What is the net payable?")
    assert (out["run_id"], out["session_id"], out["status"], out["model"], out["answer"]) == (
        "run1",
        "s1",
        "succeeded",
        "dep:new",
        "#### 24500",
    )


def test_agent_model_attach_and_rollback(api, client):
    base = f"/api/v1/models/agents/{UID}"
    api.on("PUT", base + "/binding", lambda body, **_: {"revision": 15, **body})
    api.on("POST", base + "/binding/rollback", {"ok": True, "active_llm": "dep:old"})
    assert client.agents.model.attach(UID, "dep-1", notes="n")["deployment_id"] == "dep-1"
    assert client.agents.model.rollback(UID)["active_llm"] == "dep:old"


def test_training_wait_reports_progress_and_raises_on_failure(api, client):
    seq = iter([{"status": "RUNNING", "progress_step": 5}, {"status": "SUCCEEDED", "progress_step": 360}])
    api.on("GET", r"/api/v1/lab/jobs/j1", lambda **_: next(seq))
    seen = []
    assert client.training.wait("j1", on_update=seen.append)["status"] == "SUCCEEDED"
    assert [s["progress_step"] for s in seen] == [5, 360]
    api.on("GET", r"/api/v1/lab/jobs/j2", {"status": "FAILED", "error_code": "OOM"})
    with pytest.raises(neulab.OperationFailedError, match="OOM"):
        client.training.wait("j2")


def test_wait_timeout(api, client):
    api.on("GET", r"/api/v1/lab/jobs/j3", {"status": "RUNNING"})
    with pytest.raises(neulab.WaitTimeoutError) as e:
        client.training.wait("j3", timeout=0)
    assert e.value.last == {"status": "RUNNING"} and isinstance(e.value, TimeoutError)


def test_evaluate_uses_step_zero_as_base(api, client):
    api.on(
        "GET",
        r"/api/v1/lab/jobs/j1/metrics",
        {
            "series": {
                "eval/loss": [{"step": 0, "value": 1.5}, {"step": 360, "value": 0.5}],
                "eval/overall_score": [{"step": 360, "value": 0.6}],
                "train/loss": [{"step": 1, "value": 2.0}],
            }
        },
    )
    rows = {r["metric"]: r for r in client.training.evaluate("j1")}
    assert rows["loss"] == {"metric": "loss", "base": 1.5, "trained": 0.5, "delta": -1.0}
    assert rows["overall_score"]["base"] is None and "train/loss" not in rows


def test_iter_logs_drains_pages(api, client):
    pages = {
        "0": {"chunks": [{"id": 1, "content": "a\nb"}]},
        "1": {"chunks": [{"id": 2, "content": "c"}]},
        "2": {"chunks": []},
    }
    api.on("GET", r"/api/v1/lab/jobs/j1/logs", lambda query, **_: pages[query["after_id"]])
    assert list(client.training.iter_logs("j1")) == ["a", "b", "c"]


def test_cancel_validates_mode(client):
    with pytest.raises(ValueError):
        client.training.cancel("j1", mode="immediate")


def test_deploy_requires_explicit_connection_when_several_are_active(api, client):
    api.on(
        "GET",
        r"/api/v1/models/connections",
        [
            {"id": "c1", "provider": "fireworks", "status": "active"},
            {"id": "c2", "provider": "aws_bedrock", "status": "active"},
        ],
    )
    with pytest.raises(ValueError, match="2 active provider connections"):
        client.models.deploy("m1", "v1")
    assert not api.calls_to("POST", r"/api/v1/models/m1/versions/v1/deploy")
    api.on("POST", r"/api/v1/models/m1/versions/v1/deploy", lambda body, **_: {"id": "dep1", **body})
    assert client.models.deploy("m1", "v1", connection_id="c2", region="us-west-2")["connection_id"] == "c2"


def test_deploy_single_connection_and_wait_failure(api, client):
    api.on("GET", r"/api/v1/models/connections", [{"id": "c1", "provider": "aws_bedrock", "region": "us-west-2"}])
    api.on("POST", r"/api/v1/models/m1/versions/v1/deploy", lambda body, **_: {"id": "dep1", **body})
    api.on("POST", r"/api/v1/models/deployments/dep1/poll", {"id": "dep1", "status": "failed", "error_detail": "quota"})
    with pytest.raises(neulab.OperationFailedError, match="quota"):
        client.models.deploy("m1", "v1", wait=True)
    sent = api.calls_to("POST", r"/api/v1/models/m1/versions/v1/deploy")[0][3]
    assert sent == {"connection_id": "c1", "async_staging": True, "region": "us-west-2"}


def test_register_exposes_version_id_and_test_sends_tools(api, client):
    api.on("POST", r"/api/v1/models/register-from-checkpoint", {"id": "m1", "versions": [{"id": "a"}, {"id": "b"}]})
    assert client.models.register("ck1")["version_id"] == "b"
    api.on("POST", r"/api/v1/models/deployments/d1/test-invoke", lambda body, **_: {"ok": True, "echo": body})
    tools = [{"type": "function", "function": {"name": "search_knowledge", "parameters": {}}}]
    out = client.models.test("d1", "hi", tools=tools, system="sys")
    assert out["echo"]["tools"] == tools and out["echo"]["system"] == "sys"


def test_continuous_dry_run_and_workflow_export(api, client):
    api.on(
        "POST",
        rf"/api/v1/platform/continuous-training/{UID}/run",
        lambda query, **_: {"status": "dry_run" if query.get("dry_run") == "true" else "launched"},
    )
    assert client.continuous.run(UID, dry_run=True)["status"] == "dry_run"
    api.on("GET", rf"/api/v1/models/agents/{UID}/bindings", [{"revision": 1}])
    api.on("GET", rf"/api/v1/platform/continuous-training/{UID}", (404, {"detail": "not configured"}))
    api.on("GET", OBS + "/datasets", {"items": [{"id": "d1"}]})
    api.on("GET", OBS + "/datasets/d1/versions", [{"id": "v1"}])
    api.on("GET", r"/api/v1/lab/jobs", [{"id": "j1"}])
    api.on(
        "GET",
        r"/api/v1/models/deployments/list",
        [{"id": "x", "resource_kind": "foundation"}, {"id": "mine", "resource_kind": "bedrock_imported"}],
    )
    doc = client.workflows.export("Claims Analyst")
    assert doc["schema"] == "neulab.workflow/v1" and doc["datasets"][0]["versions"] == [{"id": "v1"}]
    assert "unavailable" in doc["continuous_training"] and [d["id"] for d in doc["deployments"]] == ["mine"]
    json.dumps(doc)  # serialisable as a file


def test_keys_and_docs(api, client, tmp_path):
    api.on("POST", r"/api/v1/platform/api-keys/k1/revoke", lambda body, **_: {"state": "revoked", **body})
    assert client.keys.revoke("k1")["state"] == "revoked"
    api.on("GET", r"/api/v1/platform/docs.md", (200, b"# NeuLab API & CLI reference\n"))
    path = client.docs.download(str(tmp_path / "ref.md"))
    assert open(path).read().startswith("# NeuLab API")
