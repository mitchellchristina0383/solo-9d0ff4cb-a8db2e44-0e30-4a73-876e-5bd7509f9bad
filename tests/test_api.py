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


async def wait_for_status(
    engine: TrainingEngine, batch_id: str, statuses: tuple[str, ...], timeout: float = 10.0
):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = engine.get_batch(batch_id)
        if record is not None and record.status in statuses:
            return record
        await asyncio.sleep(0.005)
    raise AssertionError(f"batch {batch_id} never reached {statuses} in {timeout}s")


class TrackingSleep:
    """Deterministic stand-in for the engine's simulated compute delay.

    Still really sleeps (so the worker/cancel machinery runs unchanged) but
    records every delay that ran to completion. A delay interrupted by task
    cancellation surfaces as ``CancelledError`` and is never recorded, letting
    tests assert a revoked attempt was preempted instead of waiting it out.
    """

    def __init__(self) -> None:
        self.completed_delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        await asyncio.sleep(delay)
        self.completed_delays.append(delay)


class GatedSleep:
    """Delay stand-in that parks a chosen attempt until the test releases it.

    Bound to an engine and a batch id. The attempt selected by
    ``attempt_min`` (e.g. the fenced second attempt) parks on an event instead
    of consuming wall-clock time, so the test can revoke while that delay —
    and any lock the attempt owns, such as the exclusive commit gate — are
    deterministically still in progress. All other delays use a tiny real
    sleep. A parked delay interrupted by cancellation never reaches
    ``release`` and re-raises ``CancelledError`` as usual.
    """

    def __init__(self, engine: "TrainingEngine", batch_id: str, attempt_min: int) -> None:  # noqa: F821
        self._engine = engine
        self._batch_id = batch_id
        self._attempt_min = attempt_min
        self.release = asyncio.Event()
        self.gated_entered = asyncio.Event()

    async def __call__(self, delay: float) -> None:
        record = self._engine.get_batch(self._batch_id)
        if (
            record is not None
            and record.attempts >= self._attempt_min
            and not self.gated_entered.is_set()
        ):
            self.gated_entered.set()
            await self.release.wait()
            return
        await asyncio.sleep(0.001)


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


# ----------------------------------------------------------------- revocation


@pytest.mark.anyio
async def test_revoke_queued_group_removes_lots_from_queue_and_counts():
    engine = TrainingEngine(
        {
            1: StationConfig(latency_ms=50, max_staleness=5, max_recomputes=2),
            2: StationConfig(latency_ms=50, max_staleness=5, max_recomputes=2),
        }
    )
    await engine.start()
    try:
        # Occupy both stations so the rest stay queued.
        await engine.submit_batch("busy-1", make_samples(seed=11), station_id=1)
        await engine.submit_batch("busy-2", make_samples(seed=12), station_id=2)
        await asyncio.sleep(0.02)

        # Pin three wrong-reference lots behind the running one on station 1.
        for i in range(3):
            await engine.submit_batch(f"bad-{i}", make_samples(seed=20 + i), station_id=1)
        await asyncio.sleep(0.02)
        assert engine.station_view(1)["queue_depth"] == 3

        report = await engine.revoke_batches(["bad-0", "bad-1", "bad-2"])
        assert report.accepted is True
        assert [r.batch_id for r in report.revoked] == ["bad-0", "bad-1", "bad-2"]

        station = engine.station_view(1)
        assert station["queue_depth"] == 0  # remaining work drives queue depth
        for bid in ("bad-0", "bad-1", "bad-2"):
            record = engine.get_batch(bid)
            assert record.status == "revoked"
            assert record.committed_version is None
            assert record.revoked_at is not None

        # The running, non-revoked batch still completes; the model is only
        # advanced by the lots that were not revoked.
        await wait_for_batch(engine, "busy-1")
        version_after = engine.model_view()["version"]
        await asyncio.sleep(0.15)
        assert engine.model_view()["version"] == version_after
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_revoke_rejects_group_atomically_and_keeps_every_state():
    engine = TrainingEngine(
        {1: StationConfig(latency_ms=10, max_staleness=5, max_recomputes=2)}
    )
    await engine.start()
    try:
        await engine.submit_batch("ok", make_samples(seed=30), station_id=1)
        await wait_for_batch(engine, "ok")
        failed_rec, _ = await engine.submit_batch(
            "broken", make_samples(seed=31), station_id=1
        )
        failed_rec.status = "failed"
        failed_rec.error = "forced failure for test"
        await engine.submit_batch("pending", make_samples(seed=32), station_id=1)

        cases = [
            (["ghost", "pending"], "not_found", "ghost"),
            (["ok", "pending"], "already_committed", "ok"),
            (["broken", "pending"], "already_failed", "broken"),
        ]
        pending_before = engine.get_batch("pending")
        for ids, reason, rejected_id in cases:
            report = await engine.revoke_batches(ids)
            assert report.accepted is False
            assert report.reason == reason
            assert report.rejected_id == rejected_id
            # Whole group bounced: the otherwise-eligible lot is untouched.
            pending = engine.get_batch("pending")
            assert pending is pending_before
            assert pending.status == "queued"

        # The eligible group still goes through once the blocker is removed.
        report = await engine.revoke_batches(["pending"])
        assert report.accepted is True
        # Revoking the same lot again is itself a rejection.
        again = await engine.revoke_batches(["pending"])
        assert again.accepted is False
        assert again.reason == "already_revoked"
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_revoke_running_batch_frees_station_without_model_update():
    sleep_spy = TrackingSleep()
    engine = TrainingEngine(
        {1: StationConfig(latency_ms=500, max_staleness=5, max_recomputes=2)},
        sleep_func=sleep_spy,
    )
    await engine.start()
    try:
        await engine.submit_batch("slow-bad", make_samples(seed=40), station_id=1)
        await wait_for_status(engine, "slow-bad", ("running",))
        assert engine.station_view(1)["busy"] is True

        version_before = engine.model_view()["version"]
        report = await engine.revoke_batches(["slow-bad"])
        assert report.accepted is True

        record = engine.get_batch("slow-bad")
        assert record.status == "revoked"
        assert record.committed_version is None
        # The 500 ms compute delay was preempted, never allowed to finish.
        assert 0.5 not in sleep_spy.completed_delays
        await asyncio.sleep(0.05)
        view = engine.station_view(1)
        assert view["busy"] is False
        assert view["current_batch_id"] is None
        assert view["batches_committed"] == 0
        assert engine.model_view()["version"] == version_before

        # The freed station immediately takes the next queued lot.
        await engine.submit_batch("after", make_samples(seed=41), station_id=1)
        after = await wait_for_batch(engine, "after", timeout=5)
        assert after.status == "committed"
        assert engine.model_view()["version"] == version_before + 1
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_revoke_fenced_batch_releases_exclusive_commit_gate_early():
    # Station 1 floods the version; station 2's lot exhausts its recompute
    # budget and enters the exclusive fenced commit (the gate is held across
    # its full compute delay). Revoking it must release the gate at once.
    engine = TrainingEngine(
        {
            1: StationConfig(latency_ms=5, max_staleness=10, max_recomputes=5),
            2: StationConfig(latency_ms=300, max_staleness=0, max_recomputes=0),
        }
    )
    # Gate the fenced (second) attempt's delay: it parks, holding the commit
    # gate, until the test has exercised the revocation path.
    gated_sleep = GatedSleep(engine, "fenced-bad", attempt_min=2)
    engine._sleep = gated_sleep
    await engine.start()
    try:
        await engine.submit_batch("fenced-bad", make_samples(seed=50), station_id=2)
        # Keep station 1 advancing versions so the slow lot goes stale at once.
        for i in range(10):
            await engine.submit_batch(f"flood-{i}", make_samples(seed=60 + i), station_id=1)
            await asyncio.sleep(0.02)

        await asyncio.wait_for(gated_sleep.gated_entered.wait(), timeout=5)
        fenced = engine.get_batch("fenced-bad")
        assert engine._commit_lock.locked() is True
        assert fenced.attempts >= 2
        assert not gated_sleep.release.is_set()

        report = await engine.revoke_batches(["fenced-bad"])
        assert report.accepted is True
        # The parked fenced delay was preempted: it was never released and
        # never resumed, so the gate could not have been held for its delay.
        assert not gated_sleep.release.is_set()

        await asyncio.sleep(0.05)
        assert engine._commit_lock.locked() is False
        assert fenced.status == "revoked"
        # The revoked lot never entered the model: no version, no forced commit.
        assert fenced.committed_version is None
        assert fenced.forced_commit is False

        # Other batches can commit straight away without waiting the fence out.
        await engine.submit_batch("after-fence", make_samples(seed=70), station_id=1)
        after = await wait_for_batch(engine, "after-fence", timeout=5)
        assert after.status == "committed"
        assert after.committed_version == engine.model_view()["version"]
    finally:
        gated_sleep.release.set()  # unblock anything still parked at shutdown
        await engine.stop()


@pytest.mark.anyio
async def test_revoked_lot_repost_returns_original_record_and_never_updates():
    engine = TrainingEngine(
        {1: StationConfig(latency_ms=20, max_staleness=5, max_recomputes=2)}
    )
    await engine.start()
    try:
        samples = make_samples(seed=80)
        first, duplicate = await engine.submit_batch("lot-x", samples, station_id=1)
        assert duplicate is False
        report = await engine.revoke_batches(["lot-x"])
        assert report.accepted is True
        version_before = engine.model_view()["version"]

        # Re-posting the same id is still an idempotent retry of the original.
        again, duplicate_again = await engine.submit_batch(
            "lot-x", samples * 3, station_id=1
        )
        assert duplicate_again is True
        assert again is first
        assert again.status == "revoked"
        assert again.revoked_at is not None
        await asyncio.sleep(0.15)
        assert engine.model_view()["version"] == version_before
        assert engine.station_view(1)["queue_depth"] == 0
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_auto_balance_counts_only_remaining_lots_after_revoke():
    engine = TrainingEngine(
        {
            1: StationConfig(latency_ms=300, max_staleness=5, max_recomputes=2),
            2: StationConfig(latency_ms=300, max_staleness=5, max_recomputes=2),
        }
    )
    await engine.start()
    try:
        # Park work on both stations so new lots queue instead of running.
        await engine.submit_batch("hold-1", make_samples(seed=90), station_id=1)
        await engine.submit_batch("hold-2", make_samples(seed=91), station_id=2)
        await asyncio.sleep(0.05)
        await engine.submit_batch("q1", make_samples(seed=92), station_id=1)
        await engine.submit_batch("q2", make_samples(seed=93), station_id=1)
        await asyncio.sleep(0.05)
        assert engine.station_view(1)["queue_depth"] == 2
        assert engine.station_view(2)["queue_depth"] == 0

        report = await engine.revoke_batches(["q1", "q2"])
        assert report.accepted is True
        assert engine.station_view(1)["queue_depth"] == 0

        # Auto-balance now sees equal loads and picks station 1 (lower id on
        # tie); the revoked lots no longer inflate its load.
        record, duplicate = await engine.submit_batch("balanced", make_samples(seed=94))
        assert duplicate is False
        assert record.station_id == 1
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_revoke_during_dispatch_window_keeps_queue_accounting_consistent():
    # Zero-delay station: lots move through dequeue/create/commit as fast as
    # the loop schedules them, exercising the narrow dispatch window and the
    # queue's task_done() bookkeeping (queue.join() must never hang).
    engine = TrainingEngine(
        {
            1: StationConfig(latency_ms=0, max_staleness=5, max_recomputes=2),
            2: StationConfig(latency_ms=0, max_staleness=5, max_recomputes=2),
        }
    )
    await engine.start()
    try:
        for i in range(20):
            await engine.submit_batch(f"q-{i}", make_samples(seed=200 + i), station_id=1)
            # Interleave revocations while lots are queued or just dequeued.
            if i % 5 == 4:
                report = await engine.revoke_batches([f"q-{i - 1}"])
                assert report.accepted is True

        done, pending = await asyncio.wait(
            [
                asyncio.create_task(s.queue.join())
                for s in engine.stations.values()
            ],
            timeout=5,
        )
        assert not pending, "queue.join() hung: task_done accounting is broken"

        revoked_ids = {
            bid for bid in (f"q-{i-1}" for i in (4, 9, 14, 19))
        }
        for bid in revoked_ids:
            assert engine.get_batch(bid).status == "revoked"
        # Every non-revoked lot eventually settles without a failed status.
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if all(
                engine.get_batch(f"q-{i}").status in ("committed", "revoked")
                for i in range(20)
            ):
                break
            await asyncio.sleep(0.01)
        statuses = [engine.get_batch(f"q-{i}").status for i in range(20)]
        assert "failed" not in statuses
        assert "queued" not in statuses
        assert "running" not in statuses
    finally:
        await engine.stop()


@pytest.mark.anyio
async def test_concurrent_revokes_never_corrupt_state_or_counters():
    engine = TrainingEngine(
        {
            1: StationConfig(latency_ms=500, max_staleness=5, max_recomputes=2),
            2: StationConfig(latency_ms=500, max_staleness=5, max_recomputes=2),
        }
    )
    await engine.start()
    try:
        # Occupy both stations so every test lot stays queued while the
        # concurrent revocations race.
        await engine.submit_batch("hold-1", make_samples(seed=298), station_id=1)
        await engine.submit_batch("hold-2", make_samples(seed=299), station_id=2)
        await asyncio.sleep(0.05)

        total = 40
        for i in range(total):
            await engine.submit_batch(
                f"lot-{i}", make_samples(seed=300 + i), station_id=(i % 2) + 1
            )
        assert all(
            engine.get_batch(f"lot-{i}").status == "queued" for i in range(total)
        )

        # Revoke in overlapping groups, including groups that must bounce.
        group_a = [f"lot-{i}" for i in range(0, total, 4)]
        group_b = [f"lot-{i}" for i in range(1, total, 4)]
        results = await asyncio.gather(
            engine.revoke_batches(group_a),
            engine.revoke_batches(group_b),
            engine.revoke_batches(["missing-id", *group_a]),
        )
        assert results[0].accepted is True
        assert results[1].accepted is True
        assert results[2].accepted is False
        assert results[2].reason == "not_found"

        # Queue accounting stays balanced: every dequeued revoked id is
        # discarded and removed from the pending set as the station reaches
        # it. (Full join accounting is covered deterministically by the
        # dispatch-window test with zero-latency stations.)
        for station in engine.stations.values():
            assert len(station.revoked_queue_ids) <= station.queue.qsize()

        # Remaining queued lots are exactly the non-revoked ones and still
        # report zero pending depth surprises: qsize counts revoked ids until
        # dequeued, but the effective depth excludes them.
        revoked_ids = set(group_a) | set(group_b)
        for i in range(total):
            rec = engine.get_batch(f"lot-{i}")
            if f"lot-{i}" in revoked_ids:
                assert rec.status == "revoked"
                assert rec.committed_version is None
                assert rec.revoked_at is not None
            else:
                assert rec.status == "queued"

        # Effective queue depth now reflects only the remaining lots.
        remaining_per_station = {1: 0, 2: 0}
        for i in range(total):
            if f"lot-{i}" not in revoked_ids:
                remaining_per_station[(i % 2) + 1] += 1
        for sid, count in remaining_per_station.items():
            assert engine.station_view(sid)["queue_depth"] == count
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


def test_api_revoke_group_success_and_full_rejection(client: TestClient):
    # Pin station 1 busy with a long compute so the revoke targets stay queued.
    client.patch("/stations/1", json={"latency_ms": 400})
    for bid in ("REV-0", "REV-1", "REV-2", "KEEP"):
        resp = client.post(
            "/batches",
            json={
                "batch_id": bid,
                "samples": [{"x": 0.4, "y": 1.8}, {"x": 0.8, "y": 2.6}],
                "station_id": 1,
            },
        )
        assert resp.status_code == 202
    time.sleep(0.1)
    assert client.get("/stations/1").json()["queue_depth"] == 3

    # One unknown id bounces the whole group; states stay as they were.
    rejected = client.post(
        "/batches/revoke", json={"batch_ids": ["REV-1", "GHOST"]}
    )
    assert rejected.status_code == 409
    detail = rejected.json()["detail"]
    assert detail["reason"] == "not_found"
    assert detail["batch_id"] == "GHOST"
    assert client.get("/batches/REV-1").json()["status"] == "queued"
    assert client.get("/stations/1").json()["queue_depth"] == 3

    # The valid group then revokes atomically.
    ok = client.post(
        "/batches/revoke", json={"batch_ids": ["REV-0", "REV-1", "REV-2"]}
    )
    assert ok.status_code == 200
    payload = ok.json()
    assert payload["count"] == 3
    assert [b["batch_id"] for b in payload["revoked"]] == ["REV-0", "REV-1", "REV-2"]
    assert all(b["status"] == "revoked" for b in payload["revoked"])
    assert all(b["revoked_at"] is not None for b in payload["revoked"])
    assert client.get("/stations/1").json()["queue_depth"] == 0

    # Re-posting a revoked id returns the original revoked record.
    repost = client.post(
        "/batches",
        json={
            "batch_id": "REV-0",
            "samples": [{"x": 9.0, "y": 9.0}],
            "station_id": 1,
        },
    )
    assert repost.status_code == 202
    repost_body = repost.json()
    assert repost_body["duplicate"] is True
    assert repost_body["batch"]["status"] == "revoked"
    assert repost_body["batch"]["sample_count"] == 2

    # Revoking again, and revoking a committed lot, are both 409 rejections.
    again = client.post("/batches/revoke", json={"batch_ids": ["REV-0"]})
    assert again.status_code == 409
    assert again.json()["detail"]["reason"] == "already_revoked"

    keep = wait_api(client, "KEEP", timeout=10)
    assert keep["status"] == "committed"
    committed = client.post(
        "/batches/revoke", json={"batch_ids": ["KEEP", "REV-0"]}
    )
    assert committed.status_code == 409
    assert committed.json()["detail"]["reason"] == "already_committed"
    # The revoked member of that bounced group is unchanged.
    assert client.get("/batches/REV-0").json()["status"] == "revoked"


def test_api_revoke_running_lot_frees_station_and_skips_fence_delay(client: TestClient):
    client.patch(
        "/stations/2",
        json={"latency_ms": 1000, "max_staleness": 0, "max_recomputes": 0},
    )
    client.patch("/stations/1", json={"latency_ms": 5})

    resp = client.post(
        "/batches",
        json={
            "batch_id": "RUN-BAD",
            "samples": [{"x": 0.2, "y": 1.4}, {"x": 0.6, "y": 2.2}],
            "station_id": 2,
        },
    )
    assert resp.status_code == 202

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if client.get("/batches/RUN-BAD").json()["status"] == "running":
            break
        time.sleep(0.01)
    assert client.get("/stations/2").json()["busy"] is True
    model_before = client.get("/model").json()["version"]

    revoked = client.post("/batches/revoke", json={"batch_ids": ["RUN-BAD"]})
    assert revoked.status_code == 200
    body = revoked.json()["revoked"][0]
    assert body["status"] == "revoked"
    assert body["committed_version"] is None

    # The call returns only after the running attempt has been torn down: the
    # station is free well inside the configured 1s compute delay.
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        station = client.get("/stations/2").json()
        if not station["busy"] and station["current_batch_id"] is None:
            break
        time.sleep(0.01)
    station = client.get("/stations/2").json()
    assert station["busy"] is False
    assert station["current_batch_id"] is None
    assert station["batches_committed"] == 0
    assert client.get("/model").json()["version"] == model_before

    # The freed station picks up the next lot and completes it.
    client.post(
        "/batches",
        json={
            "batch_id": "RUN-NEXT",
            "samples": [{"x": 0.1, "y": 1.2}],
            "station_id": 2,
        },
    )
    nxt = wait_api(client, "RUN-NEXT", timeout=10)
    assert nxt["status"] == "committed"
    assert client.get("/model").json()["version"] == model_before + 1


def test_api_revoke_request_validation(client: TestClient):
    assert client.post("/batches/revoke", json={"batch_ids": []}).status_code == 422
    assert client.post(
        "/batches/revoke", json={"batch_ids": ["   "]}
    ).status_code == 422
    # Duplicate ids in the same group are rejected up front.
    dup = client.post(
        "/batches/revoke", json={"batch_ids": ["A", "A"]}
    )
    assert dup.status_code == 422
    assert "appears more than once" in dup.text
