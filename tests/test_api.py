import asyncio
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.engine import StationConfig, TrainingEngine, compute_mse_gradient
from app.main import create_app


# ------------------------------------------------------------------ utilities


def make_samples(n: int = 20, slope: float = 2.0, intercept: float = 1.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=n)
    y = intercept + slope * x
    return np.stack([x, y], axis=1)


async def wait_for_batch(engine: TrainingEngine, batch_id: str, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = engine.get_batch(batch_id)
        if record is not None and record.status in ("committed", "failed"):
            return record
        await asyncio.sleep(0.005)
    raise AssertionError(f"batch {batch_id} did not finish in {timeout}s")


# --------------------------------------------------------------------- engine


def test_mse_gradient_matches_analytic_formula():
    samples = np.array([[1.0, 3.0], [2.0, 5.0], [3.0, 7.0]])
    weights = np.array([0.0, 0.0])
    gradient, loss = compute_mse_gradient(weights, samples)
    # residual = -(x, y); dL/db = 2/n * sum(-y), dL/dw = 2/n * sum(-x*y)
    assert loss == pytest.approx((9 + 25 + 49) / 3)
    assert gradient[0] == pytest.approx(-2 * 15 / 3)
    assert gradient[1] == pytest.approx(-2 * (3 + 10 + 21) / 3)

    # finite-difference spot check at a non-zero point
    w = np.array([0.5, 1.5])
    g, _ = compute_mse_gradient(w, samples)
    eps = 1e-6
    for i in range(2):
        wp = w.copy()
        wp[i] += eps
        wm = w.copy()
        wm[i] -= eps
        _, lp = compute_mse_gradient(wp, samples)
        _, lm = compute_mse_gradient(wm, samples)
        assert g[i] == pytest.approx((lp - lm) / (2 * eps), rel=1e-4)


@pytest.mark.anyio
async def test_two_stations_update_without_waiting_for_each_other():
    engine = TrainingEngine(
        {
            1: StationConfig(latency_ms=20, max_staleness=10, max_recomputes=3),
            2: StationConfig(latency_ms=20, max_staleness=10, max_recomputes=3),
        }
    )
    await engine.start()
    try:
        await engine.submit_batch("a", make_samples(seed=1), station_id=1)
        await engine.submit_batch("b", make_samples(seed=2), station_id=2)
        rec_a = await wait_for_batch(engine, "a")
        rec_b = await wait_for_batch(engine, "b")
        assert rec_a.status == rec_b.status == "committed"
        # Both committed independently; versions advanced twice.
        assert engine.model_view()["version"] == 2
        assert {rec_a.committed_version, rec_b.committed_version} == {1, 2}
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_stale_gradient_is_discarded_and_batch_recomputed():
    # Station 1 is fast and keeps moving the version while station 2 sleeps.
    engine = TrainingEngine(
        {
            1: StationConfig(latency_ms=5, max_staleness=10, max_recomputes=5, learning_rate=0.01),
            2: StationConfig(latency_ms=200, max_staleness=1, max_recomputes=2, learning_rate=0.01),
        }
    )
    await engine.start()
    try:
        await engine.submit_batch("slow", make_samples(seed=3), station_id=2)
        for i in range(6):
            await engine.submit_batch(f"fast-{i}", make_samples(seed=10 + i), station_id=1)

        slow = await wait_for_batch(engine, "slow", timeout=15)
        assert slow.status == "committed"
        # Its first snapshot went stale while six fast batches committed.
        assert slow.recomputes >= 1
        assert slow.attempts >= 2
        assert slow.committed_version is not None
        assert slow.staleness_at_commit <= 1 or slow.forced_commit
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_slow_batch_terminates_under_continuous_backlog():
    """A slow old batch must finish and must not recompute forever."""
    engine = TrainingEngine(
        {
            1: StationConfig(latency_ms=5, max_staleness=0, max_recomputes=1),
            2: StationConfig(latency_ms=250, max_staleness=0, max_recomputes=1),
        }
    )
    await engine.start()
    try:
        await engine.submit_batch("old-slow", make_samples(seed=4), station_id=2)
        # Keep feeding the fast station the whole time the slow one works.
        for i in range(40):
            await engine.submit_batch(f"flood-{i}", make_samples(seed=100 + i), station_id=1)
            await asyncio.sleep(0.01)

        slow = await wait_for_batch(engine, "old-slow", timeout=15)
        assert slow.status == "committed"
        assert slow.attempts <= 2  # one discarded attempt + one fenced commit
        assert slow.forced_commit is True
        assert slow.staleness_at_commit == 0
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_duplicate_batch_id_never_applies_a_second_update():
    engine = TrainingEngine(
        {1: StationConfig(latency_ms=20, max_staleness=5, max_recomputes=2)}
    )
    await engine.start()
    try:
        samples = make_samples(seed=5)
        rec1, dup1 = await engine.submit_batch("lot-7", samples, station_id=1)
        assert dup1 is False
        first = await wait_for_batch(engine, "lot-7")
        version_after_first = engine.model_view()["version"]
        attempts_after_first = first.attempts

        rec2, dup2 = await engine.submit_batch("lot-7", samples * 2, station_id=1)
        assert dup2 is True
        assert rec2 is first
        await asyncio.sleep(0.1)
        assert engine.model_view()["version"] == version_after_first
        assert first.attempts == attempts_after_first
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_learning_rate_config_drives_update_step():
    samples = make_samples(n=10, slope=2.0, intercept=1.0, seed=6)
    engine = TrainingEngine(
        {1: StationConfig(latency_ms=5, max_staleness=10, max_recomputes=3, learning_rate=0.01)}
    )
    await engine.start()
    try:
        await engine.submit_batch("one", samples, station_id=1)
        await wait_for_batch(engine, "one")
        gradient, _ = compute_mse_gradient(np.array([0.0, 0.0]), samples)
        weights = engine.model_view()["weights"]
        assert weights["intercept"] == pytest.approx(-0.01 * gradient[0])
        assert weights["slope"] == pytest.approx(-0.01 * gradient[1])

        engine.update_station(1, {"learning_rate": 0.1})
        await engine.submit_batch("two", samples, station_id=1)
        await wait_for_batch(engine, "two")
        w_before = np.array([weights["intercept"], weights["slope"]])
        gradient2, _ = compute_mse_gradient(w_before, samples)
        weights2 = engine.model_view()["weights"]
        assert weights2["intercept"] == pytest.approx(w_before[0] - 0.1 * gradient2[0])
        assert weights2["slope"] == pytest.approx(w_before[1] - 0.1 * gradient2[1])
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_repeated_lots_converge_on_true_regression():
    """The post-commit loss should fall toward the true line's residual."""

    samples = make_samples(n=50, slope=2.0, intercept=1.0, seed=7)
    engine = TrainingEngine(
        {1: StationConfig(latency_ms=5, max_staleness=10, max_recomputes=3, learning_rate=0.4)}
    )
    await engine.start()
    try:
        losses = []
        for i in range(30):
            await engine.submit_batch(f"epoch-{i}", samples, station_id=1)
            record = await wait_for_batch(engine, f"epoch-{i}")
            losses.append(record.loss)

        assert losses[0] > losses[-1]
        assert losses[-1] < 1e-4  # data lie exactly on y = 1 + 2x
        weights = engine.model_view()["weights"]
        assert weights["intercept"] == pytest.approx(1.0, abs=0.05)
        assert weights["slope"] == pytest.approx(2.0, abs=0.05)
        assert engine.model_view()["version"] == 30
    finally:
        await engine.stop()


# ------------------------------------------------------------------------ api


@pytest.fixture()
def client():
    engine = TrainingEngine(
        {
            1: StationConfig(latency_ms=20, max_staleness=5, max_recomputes=2),
            2: StationConfig(latency_ms=200, max_staleness=2, max_recomputes=2),
        }
    )
    app = create_app(engine)
    with TestClient(app) as test_client:
        yield test_client


def wait_api(client: TestClient, batch_id: str, timeout: float = 8.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = client.get(f"/batches/{batch_id}").json()
        if payload["status"] in ("committed", "failed"):
            return payload
        time.sleep(0.02)
    raise AssertionError(f"batch {batch_id} not finished: {payload}")


def test_api_end_to_end_and_idempotent_retry(client: TestClient):
    body = {
        "batch_id": "LOT-2026-001",
        "samples": [{"x": 0.1, "y": 1.2}, {"x": 0.2, "y": 1.4}, {"x": 0.3, "y": 1.6}],
        "station_id": 1,
    }
    resp = client.post("/batches", json=body)
    assert resp.status_code == 202
    assert resp.json()["duplicate"] is False

    finished = wait_api(client, "LOT-2026-001")
    assert finished["status"] == "committed"
    assert finished["committed_version"] is not None

    model_before = client.get("/model").json()
    retry = client.post("/batches", json=body)
    assert retry.status_code == 202
    payload = retry.json()
    assert payload["duplicate"] is True
    assert payload["batch"]["status"] == "committed"
    assert payload["batch"]["attempts"] == finished["attempts"]
    assert client.get("/model").json()["version"] == model_before["version"]


def test_api_station_patch_and_recompute_visibility(client: TestClient):
    patch = client.patch(
        "/stations/2",
        json={"learning_rate": 0.02, "latency_ms": 50, "max_staleness": 0, "max_recomputes": 1},
    )
    assert patch.status_code == 200
    station = patch.json()
    assert station["learning_rate"] == pytest.approx(0.02)
    assert station["latency_ms"] == pytest.approx(50)
    assert station["max_staleness"] == 0

    # Pin many fast batches first so station 2's snapshot will go stale.
    for i in range(6):
        client.post(
            "/batches",
            json={
                "batch_id": f"FAST-{i}",
                "samples": [{"x": float(i), "y": 2.0 * i + 1.0}],
                "station_id": 1,
            },
        )
    resp = client.post(
        "/batches",
        json={
            "batch_id": "SLOW-1",
            "samples": [{"x": 0.5, "y": 2.0}, {"x": 1.5, "y": 4.0}],
            "station_id": 2,
        },
    )
    assert resp.status_code == 202
    slow = wait_api(client, "SLOW-1", timeout=10)
    assert slow["status"] == "committed"
    assert slow["recomputes"] >= 1
    assert slow["forced_commit"] is True

    model = client.get("/model").json()
    assert model["total_recomputes"] >= 1
    stations = client.get("/stations").json()
    assert {s["station_id"] for s in stations} == {1, 2}


def test_api_validation_and_404s(client: TestClient):
    assert client.post("/batches", json={"batch_id": "", "samples": [{"x": 1, "y": 1}]}).status_code == 422
    assert client.post(
        "/batches",
        json={"batch_id": "x", "samples": [], "station_id": 1},
    ).status_code == 422
    assert client.post(
        "/batches",
        json={"batch_id": "x", "samples": [{"x": 1, "y": 1}], "station_id": 99},
    ).status_code == 404
    assert client.get("/batches/nope").status_code == 404
    assert client.get("/stations/99").status_code == 404
    assert client.patch("/stations/99", json={"learning_rate": 1.0}).status_code == 404
    assert client.get("/healthz").json() == {"status": "ok"}
