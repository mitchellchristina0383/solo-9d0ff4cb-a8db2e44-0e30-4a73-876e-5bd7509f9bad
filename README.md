# Probe Calibration Async SGD API

A FastAPI + NumPy service for asynchronous, bounded-staleness gradient descent
over two local simulated training workstations. It ingests measured/reference
sample pairs keyed by lot id, trains a linear regression online, and exposes
model weights, version, per-batch progress and recompute counters.

## Run

```bash
docker compose up --build
```

Then open <http://localhost:8000/docs> and try the endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/model` | Current weights `{intercept, slope}`, version, update/recompute totals |
| GET | `/stations` | Both stations: LR, simulated latency, allowed lag, busy, queue depth, counters |
| PATCH | `/stations/{id}` | Set `learning_rate`, `latency_ms`, `max_staleness`, `max_recomputes` |
| POST | `/batches` | Submit `{batch_id, samples:[{x,y}], station_id?}`; idempotent on `batch_id` |
| POST | `/batches/revoke` | Atomically revoke a group `{batch_ids:[...]}` before they enter the model |
| GET | `/batches/{id}` | Status, attempts, recomputes, committed version, staleness, loss |
| GET | `/batches?limit=` | Recent batches |
| GET | `/healthz` | Liveness (used by the Compose healthcheck) |

Example from `/docs` or curl:

```bash
curl -X POST localhost:8000/batches -H 'content-type: application/json' -d '{
  "batch_id": "LOT-1",
  "samples": [{"x": 0.1, "y": 1.2}, {"x": 0.2, "y": 1.4}],
  "station_id": 1
}'
```

Revoke a whole group of bad-reference lots before they enter the model:

```bash
curl -X POST localhost:8000/batches/revoke -H 'content-type: application/json' \
  -d '{"batch_ids": ["LOT-1", "LOT-2"]}'
```

## Semantics

* **Model**: `y_hat = intercept + slope * x`; MSE loss; gradient computed with
  NumPy as `2/n * Xᵀ(Xw - y)` on the batch's actual samples.
* **Stations**: two independent async workers, each with its own queue, learning
  rate, simulated compute delay (`asyncio.sleep`, not blocking) and
  `max_staleness`. They update independently — no lockstep round barrier; only a
  short commit critical section serialises version bumps.
* **Staleness rule**: a station snapshots version + weights when it starts an
  attempt. After the simulated delay it commits only if
  `current_version - snapshot_version <= max_staleness`; the stale gradient is
  applied to the *current* weights. Otherwise the gradient is discarded and the
  batch is recomputed from a fresh snapshot.
* **Bounded recompute / eventual completion**: after `max_recomputes` discarded
  attempts the station takes an exclusive fence (freezing the version across
  snapshot + delay + commit), computes once more and commits it
  unconditionally (`forced_commit: true`, `staleness_at_commit: 0`). An old slow
  batch therefore always finishes under a continuous fast-batch backlog.
* **Idempotency**: `POST /batches` with an existing `batch_id` returns the
  original record and `duplicate: true`; it is never enqueued twice and the
  model is updated at most once per lot. A re-post of a revoked id likewise
  returns the original, already-revoked record.
* **Group revocation**: `POST /batches/revoke` takes a list of lot ids and is
  atomic. If any id is unknown, already committed (in the model), already
  failed or already revoked, the whole request is rejected with `409` and a
  machine-readable `detail.reason` (`not_found`, `already_committed`,
  `already_failed`, `already_revoked`); every lot in the group keeps its prior
  state. On success all listed lots become terminal `revoked`:
  * a revoked lot can never update weights or bump the version (commit paths
    re-check status under the commit gate), and re-posting the same `batch_id`
    still returns the original revoked record;
  * queued lots stop counting toward a station's pending work, so the reported
    `queue_depth` and the auto-balance pick for new submissions consider only
    the remaining lots;
  * a running lot is cancelled so its station frees up immediately. If it is
    inside the exclusive fenced commit, the commit gate is released at once —
    other batches do not wait for its compute delay to finish.
* **Tuning**: `PATCH /stations/{id}` applies to the next attempt; in-flight
  attempts finish with the parameters they snapshotted.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Covers gradient correctness (analytic + finite differences), independent
two-station updates, stale-discard/recompute, bounded completion under backlog,
duplicate-id idempotency, learning-rate effect, convergence, API validation,
and group revocation: atomic group rejection with reasons, queue/auto-balance
recounting, running-batch preemption, exclusive-fence gate release, revoked-id
re-post behaviour and queue accounting under interleaved/concurrent revokes.

## Notes / limits

* State is in-process in one asyncio loop: run a **single** uvicorn worker
  (the Dockerfile does). Multiple replicas would each hold separate models.
* Batch registry is unbounded in memory (no eviction); fine for demo-scale use.
