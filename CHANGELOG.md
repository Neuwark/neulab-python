# Changelog

## 0.3.0

First public release, published as `neulab-sdk` (import name `neulab`).

### Added
- **`Neulab` client** authenticated with an account API key. Credentials come from arguments, then
  `NEULAB_API_KEY`/`NEULAB_API_URL`, then a `neulab configure` CLI profile (keychain or credentials
  file). Plain-HTTP keys are refused except to localhost.
- **Resources:**
  - `account`, `keys`, `projects`
  - `agents`, including `agents.model` (attach, detach, rollback, history) and `chat`
  - `traces`: paging, spans, outcome reviews, governed exports with lineage, raw dumps. `record_outcome` waits for Observe to finish ingesting a
    trace that just ended (`traces.wait_finished`).
  - `datasets`: selection, curation, auto-curation, PII scan, quality, immutable versions, Lab import
  - `training`: estimate, create, wait, logs, metrics, events, checkpoints, cancel, base-vs-trained evaluation
  - `continuous`, `models` (register, deploy, wait, test with tools, undeploy), `docs`, `workflows`
- **Typed exceptions** carrying the server's `error_code`, plus `WaitTimeoutError` and
  `OperationFailedError` for waiters.
- **Safe retries:** idempotent requests on 502/503/504 and connection errors, and 429 with `Retry-After`.
- `py.typed` marker.

### Compatibility
- `NeuLabClient` (session login) is unchanged. Its `NeuLabError` is now the base class of every SDK error.
