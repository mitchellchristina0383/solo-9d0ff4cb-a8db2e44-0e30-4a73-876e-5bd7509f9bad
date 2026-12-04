"""Async bounded-staleness SGD engine with two simulated training workstations.

The engine keeps one global linear-regression model.  Each batch of
(measured value x, reference value y) pairs is assigned to a station.  A
station snapshots the model when it *starts* working on an attempt, sleeps for
its configured simulated latency, computes the real MSE gradient from that
snapshot, and then tries to commit the gradient:

* if ``current_version - snapshot_version <= max_staleness`` the gradient is
  applied to the *current* weights (stale-gradient update, no barrier);
* otherwise the gradient is discarded, the recompute counter is bumped, and
  the batch is recomputed against a fresh snapshot.

Recomputation is bounded by ``max_recomputes``.  Once the budget is exhausted
the station takes the commit gate, freezes the version, performs one final
fresh computation and commits it unconditionally (staleness 0).  This fencing
step guarantees that an old slow batch eventually finishes instead of
recomputing forever while a fast station keeps advancing the version.

All state is in-process and single-event-loop: the API must run with one
uvicorn worker (see docker-compose.yml / Dockerfile).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)

BatchStatus = Literal["queued", "running", "committed", "failed"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class StationConfig:
    """Tunable parameters for one training station."""

    learning_rate: float = 0.01
    latency_ms: float = 200.0
    max_staleness: int = 2
    max_recomputes: int = 3

    def clone(self) -> "StationConfig":
        return StationConfig(
            learning_rate=self.learning_rate,
            latency_ms=self.latency_ms,
            max_staleness=self.max_staleness,
            max_recomputes=self.max_recomputes,
        )


@dataclass
class BatchRecord:
    """Everything the API exposes about one submitted batch."""

    batch_id: str
    samples: np.ndarray  # shape (n, 2): [x (measured), y (reference)]
    station_id: int
    status: BatchStatus = "queued"
    attempts: int = 0  # gradients actually computed (including discarded ones)
    recomputes: int = 0  # stale gradients discarded / recomputations performed
    committed_version: int | None = None
    staleness_at_commit: int | None = None
    forced_commit: bool = False  # True iff the fencing path committed it
    loss: float | None = None
    gradient_norm: float | None = None
    error: str | None = None
    submitted_at: datetime = field(default_factory=utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def sample_count(self) -> int:
        return int(self.samples.shape[0])


@dataclass
class _Station:
    station_id: int
    config: StationConfig
    queue: asyncio.Queue[str] = field(default_factory=asyncio.Queue)
    task: asyncio.Task[None] | None = None
    busy: bool = False
    current_batch_id: str | None = None
    processed: int = 0
    committed: int = 0
    recomputes: int = 0


def compute_mse_gradient(
    weights: np.ndarray, samples: np.ndarray
) -> tuple[np.ndarray, float]:
    """Real linear-regression MSE gradient.

    Model: ``y_hat = intercept + slope * x`` with ``weights = [intercept, slope]``.
    Loss: ``MSE = mean((y_hat - y)^2)``.
    Gradient: ``2/n * X^T (X w - y)`` with ``X = [1, x]``.
    """

    x = samples[:, 0]
    y = samples[:, 1]
    design = np.empty((x.size, 2), dtype=np.float64)
    design[:, 0] = 1.0
    design[:, 1] = x
    residual = design @ weights - y
    loss = float(np.mean(residual * residual))
    gradient = (2.0 / x.size) * (design.T @ residual)
    return gradient.astype(np.float64, copy=False), loss


class TrainingEngine:
    """Owns the model versions, batches and the two station worker tasks."""

    def __init__(
        self,
        station_configs: dict[int, StationConfig] | None = None,
        *,
        initial_intercept: float = 0.0,
        initial_slope: float = 0.0,
    ) -> None:
        if station_configs is None:
            station_configs = {
                1: StationConfig(latency_ms=100.0, max_staleness=2),
                2: StationConfig(latency_ms=400.0, max_staleness=2),
            }
        self._weights = np.array(
            [initial_intercept, initial_slope], dtype=np.float64
        )
        self._version = 0
        self._updates = 0
        self._total_recomputes = 0
        self._last_update_at: datetime | None = None
        self._last_batch_id: str | None = None

        self._batches: dict[str, BatchRecord] = {}
        self._stations: dict[int, _Station] = {
            station_id: _Station(station_id=station_id, config=cfg.clone())
            for station_id, cfg in station_configs.items()
        }
        self._registry_lock = asyncio.Lock()
        self._commit_lock = asyncio.Lock()
        self._started = False

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        for station in self._stations.values():
            station.task = asyncio.create_task(
                self._station_loop(station), name=f"station-{station.station_id}"
            )

    async def stop(self) -> None:
        tasks = [
            st.task for st in self._stations.values() if st.task is not None
        ]
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._started = False

    # ------------------------------------------------------------------- reads

    @property
    def stations(self) -> dict[int, _Station]:
        return self._stations

    def model_view(self) -> dict[str, Any]:
        return {
            "weights": {
                "intercept": float(self._weights[0]),
                "slope": float(self._weights[1]),
            },
            "version": self._version,
            "updates": self._updates,
            "total_recomputes": self._total_recomputes,
            "last_update_at": self._last_update_at,
            "last_batch_id": self._last_batch_id,
        }

    def batch_view(self, record: BatchRecord) -> dict[str, Any]:
        return {
            "batch_id": record.batch_id,
            "station_id": record.station_id,
            "status": record.status,
            "sample_count": record.sample_count,
            "attempts": record.attempts,
            "recomputes": record.recomputes,
            "committed_version": record.committed_version,
            "staleness_at_commit": record.staleness_at_commit,
            "forced_commit": record.forced_commit,
            "loss": record.loss,
            "gradient_norm": record.gradient_norm,
            "error": record.error,
            "submitted_at": record.submitted_at,
            "started_at": record.started_at,
            "finished_at": record.finished_at,
        }

    def station_view(self, station_id: int) -> dict[str, Any]:
        station = self._stations[station_id]
        cfg = station.config
        return {
            "station_id": station.station_id,
            "learning_rate": cfg.learning_rate,
            "latency_ms": cfg.latency_ms,
            "max_staleness": cfg.max_staleness,
            "max_recomputes": cfg.max_recomputes,
            "busy": station.busy,
            "current_batch_id": station.current_batch_id,
            "queue_depth": station.queue.qsize(),
            "batches_processed": station.processed,
            "batches_committed": station.committed,
            "recomputes": station.recomputes,
        }

    def get_batch(self, batch_id: str) -> BatchRecord | None:
        return self._batches.get(batch_id)

    def recent_batches(self, limit: int) -> list[BatchRecord]:
        records = sorted(
            self._batches.values(), key=lambda r: r.submitted_at, reverse=True
        )
        return records[:limit]

    # ----------------------------------------------------------------- writes

    async def submit_batch(
        self,
        batch_id: str,
        samples: np.ndarray,
        station_id: int | None = None,
    ) -> tuple[BatchRecord, bool]:
        """Register and enqueue a batch.  Returns ``(record, duplicate)``.

        Duplicate IDs never create a second job and never update twice; the
        caller gets the original record's current progress instead.
        """

        async with self._registry_lock:
            existing = self._batches.get(batch_id)
            if existing is not None:
                return existing, True

            chosen = (
                station_id
                if station_id is not None
                else self._least_loaded_station()
            )
            record = BatchRecord(
                batch_id=batch_id, samples=samples, station_id=chosen
            )
            self._batches[batch_id] = record
            # Unbounded queue: put_nowait cannot block while holding the lock.
            self._stations[chosen].queue.put_nowait(batch_id)
            return record, False

    def update_station(self, station_id: int, changes: dict[str, Any]) -> None:
        cfg = self._stations[station_id].config
        for name, value in changes.items():
            if value is not None:
                setattr(cfg, name, value)

    # ------------------------------------------------------------- worker logic

    def _least_loaded_station(self) -> int:
        def load(station: _Station) -> tuple[int, int]:
            return (station.queue.qsize() + int(station.busy), station.station_id)

        return min(self._stations.values(), key=load).station_id

    def _snapshot(self) -> tuple[int, np.ndarray]:
        """Version and weight copy captured when a station starts an attempt."""

        return self._version, self._weights.copy()

    def _commit(
        self,
        record: BatchRecord,
        cfg: StationConfig,
        gradient: np.ndarray,
        loss: float,
        lag: int,
        *,
        forced: bool,
    ) -> None:
        # Must be called while holding ``_commit_lock``.  Note that the stale
        # gradient is applied to the *current* weights, as required.
        self._weights = self._weights - cfg.learning_rate * gradient
        self._version += 1
        self._updates += 1
        now = utcnow()
        self._last_update_at = now
        self._last_batch_id = record.batch_id

        record.status = "committed"
        record.committed_version = self._version
        record.staleness_at_commit = int(lag)
        record.forced_commit = forced
        record.loss = float(loss)
        record.gradient_norm = float(np.linalg.norm(gradient))
        record.finished_at = now

    async def _fenced_commit(
        self, station: _Station, record: BatchRecord, cfg: StationConfig
    ) -> None:
        """Last-resort commit that is guaranteed to succeed and terminate.

        Holding the commit gate across snapshot + simulated latency + commit
        freezes the version, so no other station can advance it and make this
        batch stale again.  This is exceptional (retry budget exhausted), not
        a per-round barrier: normal commits only hold the gate briefly.
        """

        async with self._commit_lock:
            snap_version, snap_weights = self._snapshot()
            record.attempts += 1
            record.status = "running"
            await asyncio.sleep(max(cfg.latency_ms, 0.0) / 1000.0)
            gradient, loss = compute_mse_gradient(snap_weights, record.samples)
            lag = self._version - snap_version  # always 0 while fenced
            self._commit(record, cfg, gradient, loss, lag, forced=True)
            station.committed += 1
            logger.info(
                "batch %s committed via fencing after %d recomputes",
                record.batch_id,
                record.recomputes,
            )

    async def _process_batch(self, station: _Station, batch_id: str) -> None:
        record = self._batches.get(batch_id)
        if record is None:  # defensive: queue only contains registered IDs
            return

        station.busy = True
        station.current_batch_id = batch_id
        if record.started_at is None:
            record.started_at = utcnow()
        try:
            while True:
                cfg = station.config.clone()

                # ``attempts > 0`` guarantees every batch gets at least one
                # normal attempt: with max_recomputes=0 we still try once, and
                # only fence if that attempt turns out stale.
                if record.recomputes >= cfg.max_recomputes and record.attempts > 0:
                    await self._fenced_commit(station, record, cfg)
                    return

                snap_version, snap_weights = self._snapshot()
                record.attempts += 1
                record.status = "running"
                if record.started_at is None:  # pragma: no cover - set above
                    record.started_at = utcnow()

                await asyncio.sleep(max(cfg.latency_ms, 0.0) / 1000.0)
                gradient, loss = compute_mse_gradient(
                    snap_weights, record.samples
                )

                async with self._commit_lock:
                    lag = self._version - snap_version
                    if lag <= cfg.max_staleness:
                        self._commit(
                            record, cfg, gradient, loss, lag, forced=False
                        )
                        station.committed += 1
                        return

                    # Too stale: discard this gradient and recompute the batch
                    # with a fresh snapshot on the next loop iteration.
                    record.recomputes += 1
                    self._total_recomputes += 1
                    station.recomputes += 1
                    logger.debug(
                        "batch %s discarded stale gradient (lag=%d > %d)",
                        batch_id,
                        lag,
                        cfg.max_staleness,
                    )
        finally:
            station.busy = False
            station.current_batch_id = None
            station.processed += 1

    async def _station_loop(self, station: _Station) -> None:
        while True:
            batch_id = await station.queue.get()
            try:
                await self._process_batch(station, batch_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # keep the worker alive; surface via API
                logger.exception("batch %s failed on station %d", batch_id, station.station_id)
                record = self._batches.get(batch_id)
                if record is not None and record.status != "committed":
                    record.status = "failed"
                    record.error = f"{type(exc).__name__}: {exc}"
                    record.finished_at = utcnow()
            finally:
                station.queue.task_done()
