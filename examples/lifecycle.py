"""End-to-end NeuLab lifecycle with the Python SDK.

    traces → verified outcomes → curated dataset → immutable version → export → Lab
    → training (+ base vs trained) → register → deploy → tool-calling test → attach
    → verify the agent answers with the new model → rollback → (optional) undeploy

Usage (needs a key with the lifecycle scopes on the agent's project):

    export NEULAB_API_KEY=nk_... NEULAB_API_URL=https://api.example.com
    python lifecycle.py --agent "Policy & Claim Analyst" --lab-project LAB_ID \
        --prompts prompts.jsonl --connection CONN_ID [--tools tools.json] [--eval-version V] \
        [--max-steps 60] [--max-cost-usd 3] [--undeploy] [--summary summary.json]

prompts.jsonl holds one {"prompt": "...", "expect": "24500"} per line. Each prompt becomes a real
agent run (a trace); runs whose answer contains `expect` get a verified "success" outcome, which
is what lets them into the training set.

Training and deployment cost money: the job is capped by --max-cost-usd.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone

import neulab
from neulab import Neulab


def step(title: str) -> None:
    print(f"\n== {title}", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agent", required=True, help="project uid, hash id or name")
    p.add_argument("--lab-project", required=True)
    p.add_argument("--prompts", required=True, help="JSONL of {prompt, expect}")
    p.add_argument("--connection", required=True, help="provider connection id (see client.models.connections())")
    p.add_argument("--region")
    p.add_argument("--tools", help="JSON array of the agent's tool schemas for the tool-calling test")
    p.add_argument("--system", help="system prompt for the tool-calling test")
    p.add_argument("--eval-version", help="Lab dataset version for base-vs-trained evaluation")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--max-steps", type=int, default=60)
    p.add_argument("--max-cost-usd", type=float, default=3.0)
    p.add_argument("--undeploy", action="store_true", help="delete the new deployment after rolling back")
    p.add_argument("--summary", help="write a JSON summary here")
    a = p.parse_args(argv)

    client = Neulab()
    out: dict = {"started_at": datetime.now(timezone.utc).isoformat(), "sdk": neulab.__version__}
    started = datetime.now(timezone.utc).replace(microsecond=0)

    step("1. Account and agent")
    acct = client.account.info()
    agent = client.agents.get(a.agent)
    uid = agent["project_uid"]
    previous_model = agent.get("model")
    key = acct.get("api_key") or {}
    print("key", key.get("key_id"), "scopes", len(key.get("scopes") or []))
    print("agent", agent["name"], "model", previous_model)
    out["agent"] = {"uid": uid, "model_before": previous_model}

    step("2. New traces from real agent runs, with verified outcomes")
    prompts = [json.loads(line) for line in open(a.prompts) if line.strip()]
    runs = []
    for item in prompts:
        r = client.agents.chat(uid, item["prompt"], timeout=900)
        answer = (r["answer"] or "").replace(",", "")
        ok = r["status"] == "succeeded" and item.get("expect") and item["expect"] in answer
        client.traces.record_outcome(
            uid, r["run_id"], outcome="success" if ok else "failure", objective="Answer the claim correctly",
            evidence=f"expected {item.get('expect')!r}; answer {'contains' if ok else 'lacks'} it", checked=True)
        runs.append({"run_id": r["run_id"], "model": r["model"], "ok": bool(ok)})
        print(r["run_id"], r["status"], r["model"], "correct" if ok else "WRONG")
    out["seed_runs"] = runs

    step("3. Dataset: select, auto-curate, quality, publish, export with lineage, import to Lab")
    ds = client.datasets.create(uid, f"sdk e2e {started:%Y-%m-%d %H:%M}")["id"]
    sel = client.datasets.from_spans(uid, ds, since=started, holdout_percent=0)
    cur = client.datasets.auto_curate(uid, ds)
    print("selected", sel.get("runs"), "curation", {k: cur.get(k) for k in ("included", "excluded", "reasons")})
    if not cur.get("included"):
        print("nothing passed curation; stopping", file=sys.stderr)
        return 2
    quality = client.datasets.quality(uid, ds)
    version = client.datasets.publish(uid, ds, "SDK end-to-end")
    export = client.traces.export(uid, ds, version["id"], format="chat")
    rows = list(client.traces.iter_rows(uid, export["id"]))
    lineage = list(client.traces.iter_rows(uid, export["id"], provenance=True))
    lab_ds = client.datasets.import_to_lab(uid, lab_project_id=a.lab_project, export_id=export["id"],
                                           version_id=version["id"], dataset_id=ds)
    print(f"version {version['id']} export {export['id']} rows {len(rows)} lineage {len(lineage)} "
          f"lab version {lab_ds['version_id']} conflicts {len(quality.get('conflicts') or [])}")
    out["dataset"] = {"id": ds, "version": version["id"], "export": export["id"], "rows": len(rows),
                      "lineage_runs": sorted({x.get("run_id") for x in lineage}), "lab_version": lab_ds["version_id"],
                      "curation": cur}

    step("4. Train, monitor, evaluate")
    spec = {"method": "sft", "base_model": a.base_model, "dataset_version_id": lab_ds["version_id"],
            "max_steps": a.max_steps, "max_cost_usd": a.max_cost_usd}
    if a.eval_version:
        spec.update(eval_dataset_version_id=a.eval_version, eval_base_before_train=True)
    est = client.training.estimate(a.lab_project, spec)
    print("estimate", {k: est.get(k) for k in ("compute_profile", "estimated_cost_usd", "estimated_minutes")})
    job = client.training.create(a.lab_project, name=f"sdk-e2e-{started:%H%M}", spec=spec,
                                 idempotency_key=f"sdk-e2e-{ds}")
    last = {"s": None}

    def progress(j):
        line = f"{j.get('status')} {j.get('infra_status')} {j.get('progress_step')}/{j.get('total_steps')}"
        if line != last["s"]:
            print(time.strftime("%H:%M:%S"), line, flush=True)
            last["s"] = line

    job = client.training.wait(job["id"], poll_interval=20, timeout=3600, on_update=progress)
    if job["status"] != "SUCCEEDED":  # FAILED raises; CANCELLED (e.g. from the dashboard) returns
        print(f"training job {job['id']} ended {job['status']}; stopping", file=sys.stderr)
        return 3
    tail = list(client.training.iter_logs(job["id"]))[-3:]
    ckpts = client.training.checkpoints(job["id"])
    evaluation = client.training.evaluate(job["id"])
    print("logs tail:", *tail, sep="\n  ")
    print("checkpoints", [(c["kind"], c["step"], c["size_bytes"]) for c in ckpts])
    print("evaluate", evaluation)
    out["job"] = {"id": job["id"], "status": job["status"], "cost_cents": job.get("accrued_cost_cents"),
                  "evaluate": evaluation, "events": [e["event_type"] for e in client.training.events(job["id"])]}

    step("5. Register, deploy, test inference and tool calling")
    hf = next(c for c in ckpts if c["kind"] == "hf_export")
    model = client.models.register(hf["id"], name=f"sdk-e2e-{started:%m%d-%H%M}")
    dep = client.models.deploy(model["id"], model["version_id"], connection_id=a.connection, region=a.region,
                               wait=True, poll_interval=30,
                               on_update=lambda d: print(time.strftime("%H:%M:%S"), "deployment", d.get("status"),
                                                         flush=True))
    plain = client.models.test(dep["id"], "Reply with one short sentence: what does a claims analyst check first?")
    print("plain", plain.get("ok"), (plain.get("output") or "")[:80], plain.get("latency_ms"), "ms")
    tool_test = None
    if a.tools:
        system = open(a.system).read() if a.system else None
        tool_test = client.models.test(dep["id"], prompts[0]["prompt"], system=system, tools=json.load(open(a.tools)))
        print("tools", tool_test.get("tool_calling"), tool_test.get("tool_calls"),
              "unknown", tool_test.get("unknown_tools"))
    out["deployment"] = {"model": model["id"], "version": model["version_id"], "id": dep["id"],
                         "provider_model_id": dep.get("provider_model_id"), "plain_ok": plain.get("ok"),
                         "tool_test": tool_test}

    step("6. Attach to the agent and verify it answers with the new model")
    binding = client.agents.model.attach(uid, dep["id"], notes=f"SDK e2e job {job['id']}")
    try:
        client.models.undeploy(dep["id"])
        guard = "NOT ENFORCED"
    except neulab.ConflictError as e:
        guard = e.error_code
    print("binding revision", binding.get("revision"), "undeploy while attached ->", guard)
    check = client.agents.chat(uid, prompts[-1]["prompt"], timeout=900)
    print("agent answered with", check["model"], "->", (check["answer"] or "").splitlines()[-1:] )
    out["attach"] = {"revision": binding.get("revision"), "undeploy_guard": guard, "verify_run": check["run_id"],
                     "verify_model": check["model"], "uses_new_model": check["model"] == f"dep:{dep['id']}"}

    step("7. Roll back" + (" and undeploy" if a.undeploy else ""))
    rb = client.agents.model.rollback(uid)
    after = client.agents.model.show(uid)
    print("rolled back to", after.get("model"), "(was", previous_model + ")")
    out["rollback"] = {"result": rb, "model_after": after.get("model"),
                       "restored": after.get("model") == previous_model}
    if a.undeploy:
        client.models.undeploy(dep["id"])
        out["rollback"]["undeployed"] = dep["id"]
        print("undeployed", dep["id"])

    step("8. Reproducibility and the next cycle")
    wf = client.workflows.export(uid)
    dry = client.continuous.run(uid, dry_run=True)
    print("workflow sections", sorted(k for k in wf if k not in ("agent",)), "| dry run", dry.get("status"),
          dry.get("candidate_runs_sampled"))
    out["finished_at"] = datetime.now(timezone.utc).isoformat()
    if a.summary:
        json.dump(out, open(a.summary, "w"), indent=2, default=str)
        print("summary", a.summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
