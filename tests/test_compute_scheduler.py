from __future__ import annotations

import multiprocessing
import sqlite3
import threading
import time

import pytest

from kriya.core.compute_scheduler import (
    ComputeAdmissionCancelled,
    ComputeAdmissionTimeout,
    ComputeLease,
    ComputeLeaseLost,
    ComputeQueueFull,
    ComputeScheduler,
    MemoryReservation,
    ReservationExceedsCapacity,
    UnknownDeviceCapacity,
    discover_device_capacities,
)


def _reservation(total: int, *, model: int | None = None) -> MemoryReservation:
    model_bytes = total if model is None else model
    return MemoryReservation(
        model_bytes=model_bytes,
        kv_cache_bytes=total - model_bytes,
        batch_bytes=0,
        workspace_bytes=0,
    )


def _wait_for_queue(scheduler: ComputeScheduler, device: str, expected: int) -> None:
    deadline = time.monotonic() + 1
    while scheduler.snapshot(device).waiting_count != expected and time.monotonic() < deadline:
        time.sleep(0.002)
    assert scheduler.snapshot(device).waiting_count == expected


def _hold_durable_lease(db_path: str, acquired, release) -> None:
    scheduler = ComputeScheduler(
        {"cuda:0": 100}, lease_store_path=db_path, lease_ttl_seconds=10
    )
    lease = scheduler.acquire("cuda:0", _reservation(80), timeout_seconds=2)
    acquired.set()
    release.wait(5)
    scheduler.release(lease)


def _exit_with_durable_lease(db_path: str, acquired) -> None:
    scheduler = ComputeScheduler({"cuda:0": 100}, lease_store_path=db_path, lease_ttl_seconds=10)
    scheduler.acquire("cuda:0", _reservation(80), timeout_seconds=2)
    acquired.set()


def test_reservation_sums_all_components_and_snapshot_is_safe() -> None:
    scheduler = ComputeScheduler({"CUDA:0": 100, "mps": 40})
    lease = scheduler.acquire(
        "cuda:0",
        MemoryReservation(model_bytes=40, kv_cache_bytes=30, batch_bytes=20, workspace_bytes=10),
        timeout_seconds=1,
    )

    assert lease.reservation.total_bytes == 100
    snapshot = scheduler.snapshot("CUDA:0")
    assert snapshot.active_count == 1
    assert snapshot.reserved_bytes == 100
    assert [row.device_id for row in scheduler.snapshots()] == ["cuda:0", "mps"]

    scheduler.release(lease)
    assert scheduler.snapshot("cuda:0").reserved_bytes == 0


def test_device_queues_are_independent() -> None:
    scheduler = ComputeScheduler({"cuda:0": 100, "mps": 100})
    cuda_lease = scheduler.acquire("cuda:0", _reservation(90), timeout_seconds=1)
    result: dict[str, ComputeLease] = {}
    finished = threading.Event()

    def acquire_mps() -> None:
        result["lease"] = scheduler.acquire("mps", _reservation(90), timeout_seconds=1)
        finished.set()

    worker = threading.Thread(target=acquire_mps)
    worker.start()
    assert finished.wait(1)
    scheduler.release(result["lease"])
    scheduler.release(cuda_lease)
    worker.join(1)
    assert not worker.is_alive()
    assert scheduler.snapshot("cuda:0").active_count == 0
    assert scheduler.snapshot("mps").active_count == 0


def test_memory_budget_prevents_overcommit_and_release_wakes_waiter() -> None:
    scheduler = ComputeScheduler({"mps": 100}, max_active_per_device=2, max_queue_per_device=2)
    first = scheduler.acquire("mps", _reservation(70), timeout_seconds=1)
    acquired: dict[str, ComputeLease] = {}
    completed = threading.Event()

    def wait_for_capacity() -> None:
        acquired["lease"] = scheduler.acquire("mps", _reservation(40), timeout_seconds=1)
        completed.set()

    worker = threading.Thread(target=wait_for_capacity)
    worker.start()
    _wait_for_queue(scheduler, "mps", 1)
    assert scheduler.snapshot("mps").reserved_bytes == 70
    assert not completed.is_set()

    scheduler.release(first)
    assert completed.wait(1)
    assert scheduler.snapshot("mps").reserved_bytes == 40
    scheduler.release(acquired["lease"])
    worker.join(1)
    assert not worker.is_alive()


def test_fifo_head_is_not_bypassed_by_a_smaller_later_request() -> None:
    scheduler = ComputeScheduler({"cuda:0": 100}, max_active_per_device=1, max_queue_per_device=2)
    active = scheduler.acquire("cuda:0", _reservation(70), timeout_seconds=1)
    order: list[str] = []
    acquired = {"large": threading.Event(), "small": threading.Event()}
    release_large = threading.Event()

    def request(label: str, size: int) -> None:
        lease = scheduler.acquire("cuda:0", _reservation(size), timeout_seconds=2)
        order.append(label)
        acquired[label].set()
        if label == "large":
            release_large.wait(1)
        scheduler.release(lease)

    large = threading.Thread(target=request, args=("large", 60))
    small = threading.Thread(target=request, args=("small", 20))
    large.start()
    _wait_for_queue(scheduler, "cuda:0", 1)
    small.start()
    _wait_for_queue(scheduler, "cuda:0", 2)

    scheduler.release(active)
    assert acquired["large"].wait(1)
    assert order == ["large"]
    assert not acquired["small"].is_set()
    release_large.set()
    assert acquired["small"].wait(1)
    large.join(1)
    small.join(1)
    assert not large.is_alive() and not small.is_alive()
    assert order == ["large", "small"]
    assert scheduler.snapshot("cuda:0").active_count == 0


def test_queue_is_bounded_and_oversized_or_unknown_requests_fail_closed() -> None:
    scheduler = ComputeScheduler({"cpu": 100}, max_active_per_device=1, max_queue_per_device=1)
    active = scheduler.acquire("cpu", _reservation(60), timeout_seconds=1)
    queued: dict[str, ComputeLease] = {}
    acquired = threading.Event()

    def wait() -> None:
        queued["lease"] = scheduler.acquire("cpu", _reservation(20), timeout_seconds=1)
        acquired.set()

    worker = threading.Thread(target=wait)
    worker.start()
    _wait_for_queue(scheduler, "cpu", 1)
    with pytest.raises(ComputeQueueFull):
        scheduler.acquire("cpu", _reservation(10), timeout_seconds=1)
    with pytest.raises(ReservationExceedsCapacity):
        scheduler.acquire("cpu", _reservation(101), timeout_seconds=1)
    with pytest.raises(UnknownDeviceCapacity):
        scheduler.acquire("cuda:0", _reservation(10), timeout_seconds=1)

    scheduler.release(active)
    assert acquired.wait(1)
    scheduler.release(queued["lease"])
    worker.join(1)
    assert not worker.is_alive()


def test_cancelled_and_expired_waiters_are_removed() -> None:
    scheduler = ComputeScheduler({"mps": 100}, max_active_per_device=1, max_queue_per_device=2)
    active = scheduler.acquire("mps", _reservation(90), timeout_seconds=1)
    cancellation = threading.Event()
    cancelled: dict[str, bool] = {}

    def wait_for_cancel() -> None:
        try:
            scheduler.acquire("mps", _reservation(20), timeout_seconds=1, cancel_event=cancellation)
        except ComputeAdmissionCancelled:
            cancelled["yes"] = True

    worker = threading.Thread(target=wait_for_cancel)
    worker.start()
    _wait_for_queue(scheduler, "mps", 1)
    cancellation.set()
    worker.join(1)
    assert not worker.is_alive()
    assert cancelled == {"yes": True}
    assert scheduler.snapshot("mps").waiting_count == 0

    with pytest.raises(ComputeAdmissionTimeout):
        scheduler.acquire("mps", _reservation(20), timeout_seconds=0.02)
    assert scheduler.snapshot("mps").waiting_count == 0
    scheduler.release(active)


def test_context_manager_releases_after_exception_and_double_release_is_rejected() -> None:
    scheduler = ComputeScheduler({"cpu": 10})
    with pytest.raises(RuntimeError, match="work failed"):
        with scheduler.hold("cpu", _reservation(10), timeout_seconds=1):
            assert scheduler.snapshot("cpu").reserved_bytes == 10
            raise RuntimeError("work failed")
    assert scheduler.snapshot("cpu").reserved_bytes == 0

    lease = scheduler.acquire("cpu", _reservation(10), timeout_seconds=1)
    scheduler.release(lease)
    with pytest.raises(RuntimeError, match="already released"):
        scheduler.release(lease)


@pytest.mark.parametrize(
    "capacity",
    [None, True, 0, -1, 1.5, 10**400],
)
def test_scheduler_rejects_unknown_or_invalid_device_capacity(capacity: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ComputeScheduler({"cuda:0": capacity})  # type: ignore[dict-item]


@pytest.mark.parametrize(
    "components",
    [
        (True, 0, 0, 0),
        (-1, 2, 0, 0),
        (0, 0, 0, 0),
        (1.5, 0, 0, 0),
        (10**400, 0, 0, 0),
        ((2**63) - 1, 1, 0, 0),
    ],
)
def test_memory_reservation_rejects_invalid_components(components: tuple[object, ...]) -> None:
    with pytest.raises(ValueError):
        MemoryReservation(*components)  # type: ignore[arg-type]


@pytest.mark.parametrize("timeout", [True, 0, -1, float("inf"), 901, 10**400])
def test_scheduler_rejects_invalid_deadlines(timeout: object) -> None:
    scheduler = ComputeScheduler({"cpu": 100})
    with pytest.raises(ValueError, match="Admission timeout"):
        scheduler.acquire("cpu", _reservation(10), timeout_seconds=timeout)  # type: ignore[arg-type]


def test_durable_leases_coordinate_independent_processes(tmp_path) -> None:
    context = multiprocessing.get_context("spawn")
    db_path = str(tmp_path / "compute-leases.sqlite3")
    scheduler = ComputeScheduler({"cuda:0": 100}, lease_store_path=db_path, lease_ttl_seconds=10)
    acquired = context.Event()
    release = context.Event()
    child = context.Process(target=_hold_durable_lease, args=(db_path, acquired, release))
    child.start()
    assert acquired.wait(5)
    assert scheduler.snapshot("cuda:0").active_count == 1
    assert scheduler.snapshot("cuda:0").reserved_bytes == 80
    with pytest.raises(ComputeAdmissionTimeout):
        scheduler.acquire("cuda:0", _reservation(30), timeout_seconds=0.05)

    release.set()
    child.join(5)
    assert child.exitcode == 0
    lease = scheduler.acquire("cuda:0", _reservation(100), timeout_seconds=1)
    scheduler.release(lease)
    assert scheduler.snapshot("cuda:0").active_count == 0


def test_durable_scheduler_rejects_conflicting_device_capacity(tmp_path) -> None:
    db_path = tmp_path / "compute-leases.sqlite3"
    ComputeScheduler({"cuda:0": 100}, lease_store_path=db_path)
    with pytest.raises(ValueError, match="identical device capacities"):
        ComputeScheduler({"cuda:0": 200}, lease_store_path=db_path)


def test_durable_lease_from_exited_worker_is_reconciled(tmp_path) -> None:
    context = multiprocessing.get_context("spawn")
    db_path = str(tmp_path / "compute-leases.sqlite3")
    scheduler = ComputeScheduler({"cuda:0": 100}, lease_store_path=db_path, lease_ttl_seconds=10)
    acquired = context.Event()
    child = context.Process(target=_exit_with_durable_lease, args=(db_path, acquired))
    child.start()
    assert acquired.wait(5)
    child.join(5)
    assert child.exitcode == 0
    assert scheduler.snapshot("cuda:0").active_count == 0
    assert scheduler.reconcile_stale_leases() == 0


def test_durable_lease_expiry_is_reconciled_and_cannot_be_renewed(tmp_path) -> None:
    db_path = tmp_path / "compute-leases.sqlite3"
    scheduler = ComputeScheduler({"cpu": 100}, lease_store_path=db_path, lease_ttl_seconds=10)
    lease = scheduler.acquire("cpu", _reservation(80), timeout_seconds=1)
    with sqlite3.connect(db_path) as connection:
        connection.execute("UPDATE kriya_compute_leases SET expires_at = 0 WHERE token = ?", (lease._token,))

    # An expired lease held by a live process remains exclusive: the process
    # may still be inside the reserved work body after losing its heartbeat.
    assert scheduler.reconcile_stale_leases() == 0
    snapshot = scheduler.snapshot("cpu")
    assert snapshot.active_count == 1
    assert snapshot.reserved_bytes == 80
    with pytest.raises(ComputeAdmissionTimeout):
        scheduler.acquire("cpu", _reservation(30), timeout_seconds=0.05)
    with pytest.raises(ComputeLeaseLost, match="expired"):
        scheduler.heartbeat(lease)
    scheduler.release(lease)
    assert scheduler.snapshot("cpu").active_count == 0


def test_durable_hold_signals_expired_live_lease_loss(tmp_path) -> None:
    db_path = tmp_path / "compute-leases.sqlite3"
    scheduler = ComputeScheduler({"cpu": 100}, lease_store_path=db_path, lease_ttl_seconds=10)
    with pytest.raises(ComputeLeaseLost, match="heartbeat failed"):
        with scheduler.hold("cpu", _reservation(80), timeout_seconds=1) as lease:
            with sqlite3.connect(db_path) as connection:
                connection.execute(
                    "UPDATE kriya_compute_leases SET expires_at = 0 WHERE token = ?", (lease._token,)
                )
            assert lease.lost_event.wait(5)
            assert lease.lost_event.is_set()


def test_durable_lease_heartbeat_extends_expiry(tmp_path) -> None:
    db_path = tmp_path / "compute-leases.sqlite3"
    scheduler = ComputeScheduler({"cpu": 100}, lease_store_path=db_path, lease_ttl_seconds=10)
    lease = scheduler.acquire("cpu", _reservation(80), timeout_seconds=1)
    with sqlite3.connect(db_path) as connection:
        before = connection.execute(
            "SELECT expires_at FROM kriya_compute_leases WHERE token = ?", (lease._token,)
        ).fetchone()[0]
    scheduler.heartbeat(lease)
    with sqlite3.connect(db_path) as connection:
        after = connection.execute(
            "SELECT expires_at FROM kriya_compute_leases WHERE token = ?", (lease._token,)
        ).fetchone()[0]
    assert after >= before
    scheduler.release(lease)


def test_durable_hold_releases_after_work_finishes(tmp_path) -> None:
    scheduler = ComputeScheduler(
        {"cpu": 100}, lease_store_path=tmp_path / "compute-leases.sqlite3", lease_ttl_seconds=10
    )
    with scheduler.hold("cpu", _reservation(80), timeout_seconds=1):
        assert scheduler.snapshot("cpu").reserved_bytes == 80
    assert scheduler.snapshot("cpu").active_count == 0


def test_durable_waiters_honor_cancellation_and_deadline(tmp_path) -> None:
    scheduler = ComputeScheduler(
        {"mps": 100}, lease_store_path=tmp_path / "compute-leases.sqlite3", lease_ttl_seconds=10
    )
    active = scheduler.acquire("mps", _reservation(90), timeout_seconds=1)
    cancellation = threading.Event()
    cancelled: dict[str, bool] = {}

    def wait_for_cancel() -> None:
        try:
            scheduler.acquire("mps", _reservation(20), timeout_seconds=1, cancel_event=cancellation)
        except ComputeAdmissionCancelled:
            cancelled["yes"] = True

    worker = threading.Thread(target=wait_for_cancel)
    worker.start()
    _wait_for_queue(scheduler, "mps", 1)
    cancellation.set()
    worker.join(2)
    assert not worker.is_alive()
    assert cancelled == {"yes": True}
    assert scheduler.snapshot("mps").waiting_count == 0

    with pytest.raises(ComputeAdmissionTimeout):
        scheduler.acquire("mps", _reservation(20), timeout_seconds=0.02)
    assert scheduler.snapshot("mps").waiting_count == 0
    scheduler.release(active)


def test_capacity_discovery_keeps_mps_device_capacity_unknown() -> None:
    class Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 1

        @staticmethod
        def get_device_properties(_index):
            return type("Properties", (), {"total_memory": 1000})()

        @staticmethod
        def mem_get_info(_index):
            return 600, 1000

    class Mps:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_allocated_memory():
            return 200

    fake_torch = type(
        "Torch",
        (),
        {
            "cuda": Cuda,
            "mps": Mps,
            "backends": type("Backends", (), {"mps": Mps})(),
        },
    )()
    observations = {item.device_id: item for item in discover_device_capacities(fake_torch)}
    assert observations["cuda:0"].capacity_bytes == 1000
    assert observations["cuda:0"].free_bytes == 600
    assert observations["cuda:0"].used_bytes == 400
    assert observations["cuda:0"].device_wide_usage_known is True
    assert observations["mps"].capacity_bytes is None
    assert observations["mps"].used_bytes == 200
    assert observations["mps"].device_wide_usage_known is False
    assert observations["mps"].measurement_scope == "process-only"
