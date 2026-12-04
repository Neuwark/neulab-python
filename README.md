# NeuLab Python SDK

Python client for the NeuLab developer platform. It takes an agent's traces through curated
datasets, training, deployment and back onto the agent, using an account API key.

- **No dependencies:** standard library only, Python 3.9+.
- **Same authorization as the dashboard and CLI:** the client has exactly the permissions of its
  key (scopes, project allow-list, expiry). It never talks to a database.
- **Built for scripts and pipelines:** typed exceptions, safe retries, automatic pagination, and
  waiters for jobs, deployments, exports and agent runs.

```bash
pip install neulab-sdk
```

## Authenticate

Create a key in the dashboard under **Account & billing → Developer API**. The secret is shown once.

```python
from neulab import Neulab

client = Neulab(api_key="nk_...", base_url="https://api.example.com")
client = Neulab()                   # NEULAB_API_KEY and NEULAB_API_URL
client = Neulab(profile="work")     # a profile saved by `neulab configure` (keychain or credentials file)
```

Credentials resolve in this order: arguments, then environment variables, then a CLI profile. The
client refuses to send a key over plain `http://` except to `localhost`.

## End to end: traces → dataset → training → deployment → agent

```python
from neulab import Neulab

client = Neulab()
agent = "Policy & Claim Analyst"          # project uid, hash id or name

# 1. Traces, and the owner-verified outcomes that make them trainable
for run in client.traces.iter(agent, since="2026-12-01", status="succeeded", limit=20):
    print(run["id"], run["model"], run["task_title"])
client.traces.record_outcome(agent, run_id, outcome="success", objective="Correct net payable",
                             evidence="Checked against the policy calculation", checked=True)

# 2. Dataset: select, curate, freeze an immutable version, export with lineage
ds = client.datasets.create(agent, "claims v1")["id"]
client.datasets.from_spans(agent, ds, since="2026-12-01", holdout_percent=15)
print(client.datasets.auto_curate(agent, ds))       # PII-clean, verified, de-duplicated, no split leakage
version = client.datasets.publish(agent, ds, "first cut")["id"]
export = client.traces.export(agent, ds, version)    # waits for completion
lab = client.training.projects.list()[0]["id"]
lab_version = client.datasets.import_to_lab(agent, lab_project_id=lab, export_id=export["id"],
                                            version_id=version, dataset_id=ds)["version_id"]

# 3. Train and compare against the base model
spec = {"method": "sft", "base_model": "Qwen/Qwen2.5-0.5B-Instruct", "dataset_version_id": lab_version,
        "max_steps": 200, "max_cost_usd": 5, "eval_dataset_version_id": EVAL_VERSION,
        "eval_base_before_train": True}
print(client.training.estimate(lab, spec))
job = client.training.create(lab, name="claims-sft", spec=spec, idempotency_key="claims-sft-1")
job = client.training.wait(job["id"], on_update=lambda j: print(j["status"], j["progress_step"]))
print(client.training.evaluate(job["id"]))           # [{"metric": "loss", "base": 1.47, "trained": 0.01, ...}]

# 4. Register, deploy, test tool calling
ckpt = next(c for c in client.training.checkpoints(job["id"]) if c["kind"] == "hf_export")
model = client.models.register(ckpt["id"], name="claims-sft")
conn = next(c for c in client.models.connections() if c["provider"] == "aws_bedrock")
dep = client.models.deploy(model["id"], model["version_id"], connection_id=conn["id"], wait=True)
print(client.models.test(dep["id"], "Claim CLM-1 ...", tools=agent_tools))  # tool_calling, tool_calls

# 5. Put it on the agent, verify, roll back if needed
client.agents.model.attach(agent, dep["id"], notes="claims-sft job " + job["id"])
reply = client.agents.chat(agent, "Claim CLM-2 ... What is the net payable?")
print(reply["model"], reply["answer"])               # model is dep:<deployment id>
client.agents.model.rollback(agent)
```

`examples/lifecycle.py` is a runnable version of this flow.

## Reference

| Resource | Methods |
|---|---|
| `client.account` | `info()` |
| `client.keys` | `list()`, `get()`, `usage()`, `revoke()`, `delete()`. Creating and rotating keys needs the dashboard. |
| `client.projects` | `list(agents_only=False)` |
| `client.agents` | `list()`, `get()`, `resolve()`, `describe()`, `chat()`, `create_session()`, `get_run()` |
| `client.agents.model` | `show()`, `history()`, `attach()`, `detach()`, `rollback()` |
| `client.traces` | `iter()`, `list()`, `get()`, `spans()`, `events()`, `wait_finished()`, `quality()`, `record_outcome()`, `export()`, `download()`, `iter_rows()`, `dump()` |
| `client.datasets` | `list()`, `create()`, `get()`, `add_traces()`, `from_spans()`, `entries()`, `iter_entries()`, `curate()`, `auto_curate()`, `pii_scan()`, `quality()`, `publish()`, `versions()`, `import_to_lab()`, `lab_list()` |
| `client.training` | `estimate()`, `create()`, `list()`, `get()`, `wait()`, `logs()`, `iter_logs()`, `metrics()`, `events()`, `checkpoints()`, `cancel()`, `evaluate()` |
| `client.training.projects` | `list()`, `create()` |
| `client.continuous` | `list()`, `get()`, `enable()`, `run(dry_run=)`, `disable()` |
| `client.models` | `list()`, `get()`, `register()`, `connections()`, `deploy()`, `deployments()`, `status()`, `wait()`, `test()`, `undeploy()` |
| `client.docs` | `markdown()`, `download()`: the reference generated from the live API |
| `client.workflows` | `export(agent)`: a reproducible lineage document |
| `client.request()` | Any platform API path. The key's scopes still apply. |

Methods return the API's JSON (dicts and lists), so new fields appear without an SDK upgrade.

## Errors

```python
import neulab

try:
    client.models.undeploy(dep_id)
except neulab.ConflictError as e:          # 409 DEPLOYMENT_IN_USE: an agent still uses it
    print(e.error_code, e.detail)
except neulab.PermissionDeniedError as e:  # 403: missing scope, project outside the allow-list
    print(e.error_code, e.hint)
```

| Exception | When |
|---|---|
| `AuthenticationError` | 401: invalid, revoked or expired key |
| `PermissionDeniedError` | 403: `API_KEY_SCOPE_MISSING`, `API_KEY_PROJECT_FORBIDDEN`, `API_KEY_ROUTE_FORBIDDEN` |
| `NotFoundError`, `ConflictError`, `UnprocessableEntityError`, `BadRequestError`, `RateLimitError` | 404, 409, 422, 400, 429 |
| `InternalServerError` | 5xx |
| `APIConnectionError`, `APITimeoutError` | No response |
| `WaitTimeoutError` | A waiter ran out of time. `.last` holds the last state seen. |
| `OperationFailedError` | A job, deployment or export ended in failure. `.result` holds it. |
| `ConfigurationError` | No key or URL, or plain HTTP to a remote host |

All of them subclass `neulab.NeuLabError`.

## Retries and timeouts

- **What's retried:** idempotent requests (GET, PUT, DELETE) are retried on 502/503/504 and on
  connection errors, with exponential backoff (`max_retries=3`). A 429 is retried for any method,
  honouring `Retry-After`.
- **What isn't:** a POST that reached the server is never replayed. Pass `idempotency_key=` to
  `training.create` to make your own retries safe.
- **Timeouts:** the per-request default is 60 s (`Neulab(timeout=...)`). Waiters take their own
  `timeout=` and `poll_interval=`.

## Session-based client (legacy)

`neulab.NeuLabClient` (dashboard login with email and password) is still available for existing
scripts. New code should use `Neulab` with an API key.

## Development

```bash
pip install -e ".[test]" && pytest                      # unit tests against a local HTTP server
NEULAB_API_KEY=... NEULAB_API_URL=... pytest -m live    # end-to-end against a running platform
```

## License

MIT. See [LICENSE](LICENSE).
