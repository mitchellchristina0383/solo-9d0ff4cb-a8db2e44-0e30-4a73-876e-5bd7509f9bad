"""FastAPI surface for the asynchronous bounded-staleness SGD trainer."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from .engine import TrainingEngine


# --------------------------------------------------------------------- schemas


class Sample(BaseModel):
    x: float = Field(description="Measured value (probe reading)")
    y: float = Field(description="Reference value (ground truth)")


class BatchSubmit(BaseModel):
    batch_id: str = Field(
        min_length=1,
        max_length=128,
        description="Client-supplied lot/batch identifier; re-posting it is an idempotent retry",
    )
    samples: list[Sample] = Field(min_length=1)
    station_id: int | None = Field(
        default=None, description="Pin the batch to a station; omit to auto-balance"
    )

    @field_validator("batch_id")
    @classmethod
    def _strip_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("batch_id must not be blank")
        return value

    @field_validator("samples")
    @classmethod
    def _finite_samples(cls, values: list[Sample]) -> list[Sample]:
        for sample in values:
            if not (np.isfinite(sample.x) and np.isfinite(sample.y)):
                raise ValueError("sample values must be finite")
        return values


class StationPatch(BaseModel):
    learning_rate: float | None = Field(default=None, gt=0.0, le=10.0)
    latency_ms: float | None = Field(default=None, ge=0.0, le=3600_000.0)
    max_staleness: int | None = Field(default=None, ge=0, le=1_000_000)
    max_recomputes: int | None = Field(default=None, ge=0, le=1_000_000)


class ModelOut(BaseModel):
    weights: dict[str, float]
    version: int
    updates: int
    total_recomputes: int
    last_update_at: Any = None
    last_batch_id: str | None = None


class BatchOut(BaseModel):
    batch_id: str
    station_id: int
    status: str
    sample_count: int
    attempts: int
    recomputes: int
    committed_version: int | None
    staleness_at_commit: int | None
    forced_commit: bool
    loss: float | None
    gradient_norm: float | None
    error: str | None
    submitted_at: Any = None
    started_at: Any = None
    finished_at: Any = None
    revoked_at: Any = None


class StationOut(BaseModel):
    station_id: int
    learning_rate: float
    latency_ms: float
    max_staleness: int
    max_recomputes: int
    busy: bool
    current_batch_id: str | None
    queue_depth: int
    batches_processed: int
    batches_committed: int
    recomputes: int


class SubmitResult(BaseModel):
    duplicate: bool = Field(
        description="True when batch_id already existed; no second enqueue/update happened"
    )
    batch: BatchOut


class RevokeRequest(BaseModel):
    batch_ids: list[str] = Field(
        min_length=1,
        max_length=500,
        description=(
            "Whole group of lot ids to revoke together. The request is atomic: "
            "if any id is unknown, already committed, already failed or already "
            "revoked, the entire group is rejected and nothing changes state."
        ),
    )

    @field_validator("batch_ids")
    @classmethod
    def _non_blank_unique(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for value in values:
            batch_id = value.strip()
            if not batch_id:
                raise ValueError("batch_id must not be blank")
            if len(batch_id) > 128:
                raise ValueError("batch_id must be at most 128 characters")
            if batch_id in seen:
                raise ValueError(f"batch_id '{batch_id}' appears more than once")
            seen.add(batch_id)
            cleaned.append(batch_id)
        return cleaned


class RevokeResult(BaseModel):
    revoked: list[BatchOut] = Field(
        description="Records now in terminal 'revoked' state, in request order"
    )
    count: int = Field(description="Number of batches revoked")


# --------------------------------------------------------------------- app


def create_app(engine: TrainingEngine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or TrainingEngine()
        await app.state.engine.start()
        try:
            yield
        finally:
            await app.state.engine.stop()

    app = FastAPI(
        title="Probe Calibration Async SGD API",
        version="1.1.0",
        description=(
            "Asynchronous bounded-staleness SGD over two local training stations "
            "with simulated per-station compute latency. Batches carry a lot id, "
            "are idempotent on retry, expose weights, version, progress and "
            "recompute counts, and can be revoked as an atomic group before they "
            "enter the model."
        ),
        lifespan=lifespan,
    )

    def eng() -> TrainingEngine:
        return app.state.engine

    def station_or_404(station_id: int) -> None:
        if station_id not in eng().stations:
            raise HTTPException(
                status_code=404, detail=f"unknown station {station_id}"
            )

    @app.post("/batches", response_model=SubmitResult, status_code=202)
    async def submit_batch(payload: BatchSubmit) -> SubmitResult:
        """Accept a lot of samples; idempotent on ``batch_id``."""

        if payload.station_id is not None:
            station_or_404(payload.station_id)
        samples = np.array(
            [[s.x, s.y] for s in payload.samples], dtype=np.float64
        )
        record, duplicate = await eng().submit_batch(
            payload.batch_id, samples, payload.station_id
        )
        return SubmitResult(
            duplicate=duplicate, batch=BatchOut(**eng().batch_view(record))
        )

    @app.post("/batches/revoke", response_model=RevokeResult)
    async def revoke_batches(payload: RevokeRequest) -> RevokeResult:
        """Revoke a whole group of lots before they enter the model.

        Atomic group semantics: any unknown, already committed, already failed
        or already revoked id rejects the whole request with a reason and the
        other lots keep their state unchanged. On success every listed lot is
        terminal ``revoked``: it can never update weights/version, a re-post of
        the same id returns the original revoked record, queued lots leave the
        station queue immediately, and a running lot frees its station — if it
        held the exclusive commit fence the gate is released without waiting
        out its compute delay.
        """

        report = await eng().revoke_batches(payload.batch_ids)
        if not report.accepted:
            raise HTTPException(
                status_code=409,
                detail={
                    "reason": report.reason,
                    "batch_id": report.rejected_id,
                    "message": report.detail,
                },
            )
        views = [BatchOut(**eng().batch_view(r)) for r in report.revoked]
        return RevokeResult(revoked=views, count=len(views))

    @app.get("/batches/{batch_id}", response_model=BatchOut)
    async def get_batch(batch_id: str) -> BatchOut:
        record = eng().get_batch(batch_id)
        if record is None:
            raise HTTPException(status_code=404, detail="unknown batch")
        return BatchOut(**eng().batch_view(record))

    @app.get("/batches", response_model=list[BatchOut])
    async def list_batches(limit: int = Query(default=50, ge=1, le=500)) -> list[BatchOut]:
        return [BatchOut(**eng().batch_view(r)) for r in eng().recent_batches(limit)]

    @app.get("/model", response_model=ModelOut)
    async def get_model() -> ModelOut:
        return ModelOut(**eng().model_view())

    @app.get("/stations", response_model=list[StationOut])
    async def list_stations() -> list[StationOut]:
        return [
            StationOut(**eng().station_view(sid))
            for sid in sorted(eng().stations)
        ]

    @app.get("/stations/{station_id}", response_model=StationOut)
    async def get_station(station_id: int) -> StationOut:
        station_or_404(station_id)
        return StationOut(**eng().station_view(station_id))

    @app.patch("/stations/{station_id}", response_model=StationOut)
    async def patch_station(station_id: int, patch: StationPatch) -> StationOut:
        """Tune learning rate, simulated latency and staleness/recompute limits.

        Changes apply to the next attempt a station starts; an in-flight
        computation finishes with the parameters it snapshotted.
        """

        station_or_404(station_id)
        eng().update_station(station_id, patch.model_dump(exclude_unset=True))
        return StationOut(**eng().station_view(station_id))

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
