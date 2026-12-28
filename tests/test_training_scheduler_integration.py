from __future__ import annotations

import pytest

import kriya.core.fine_tuning as fine_tuning
from kriya.core.compute_scheduler import (
    ComputeAdmissionTimeout,
    ComputeScheduler,
    MemoryReservation,
    ReservationExceedsCapacity,
    UnknownDeviceCapacity,
)


def _reservation(total_bytes: int = 60) -> MemoryReservation:
    return MemoryReservation(
        model_bytes=total_bytes - 10,
        kv_cache_bytes=5,
        batch_bytes=3,
        workspace_bytes=2,
    )


def test_finetuning_run_holds_and_releases_explicit_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = ComputeScheduler({"mps": 100})
    expected = _reservation()
    progress = lambda _item: None
    observed: dict[str, object] = {}

    def run_inline(config, *, on_progress=None):
        observed["config"] = config
        observed["on_progress"] = on_progress
        snapshot = scheduler.snapshot("mps")
        observed["active"] = snapshot.active_count
        observed["reserved"] = snapshot.reserved_bytes
        return {"status": "completed"}

    monkeypatch.setattr(fine_tuning, "run_finetuning_inline", run_inline)

    result = fine_tuning.run_finetuning_with_compute_reservation(
        {"max_steps": 1},
        scheduler=scheduler,
        device_id="mps",
        reservation=expected,
        timeout_seconds=1,
        on_progress=progress,
    )

    assert result == {"status": "completed"}
    assert observed == {
        "config": {"max_steps": 1},
        "on_progress": progress,
        "active": 1,
        "reserved": expected.total_bytes,
    }
    assert scheduler.snapshot("mps").active_count == 0
    assert scheduler.snapshot("mps").reserved_bytes == 0


def test_finetuning_reservation_is_released_when_training_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = ComputeScheduler({"cuda:0": 100})

    def run_inline(_config, *, on_progress=None):
        assert scheduler.snapshot("cuda:0").reserved_bytes == _reservation().total_bytes
        raise RuntimeError("training failed")

    monkeypatch.setattr(fine_tuning, "run_finetuning_inline", run_inline)

    with pytest.raises(RuntimeError, match="training failed"):
        fine_tuning.run_finetuning_with_compute_reservation(
            {},
            scheduler=scheduler,
            device_id="cuda:0",
            reservation=_reservation(),
            timeout_seconds=1,
        )

    assert scheduler.snapshot("cuda:0").active_count == 0
    assert scheduler.snapshot("cuda:0").reserved_bytes == 0


@pytest.mark.parametrize(
    "device_id,reservation,expected_error",
    [
        ("unknown", _reservation(), UnknownDeviceCapacity),
        ("mps", _reservation(101), ReservationExceedsCapacity),
    ],
)
def test_unknown_or_over_capacity_reservation_never_starts_training(
    monkeypatch: pytest.MonkeyPatch,
    device_id: str,
    reservation: MemoryReservation,
    expected_error: type[Exception],
) -> None:
    scheduler = ComputeScheduler({"mps": 100})
    called = False

    def run_inline(_config, *, on_progress=None):
        nonlocal called
        called = True
        return {"status": "completed"}

    monkeypatch.setattr(fine_tuning, "run_finetuning_inline", run_inline)

    with pytest.raises(expected_error):
        fine_tuning.run_finetuning_with_compute_reservation(
            {},
            scheduler=scheduler,
            device_id=device_id,
            reservation=reservation,
            timeout_seconds=1,
        )

    assert called is False
    assert scheduler.snapshot("mps").active_count == 0


def test_finetuning_reservation_timeout_does_not_start_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = ComputeScheduler({"mps": 100})
    active = scheduler.acquire("mps", MemoryReservation(90, 0, 0, 0), timeout_seconds=1)
    called = False

    def run_inline(_config, *, on_progress=None):
        nonlocal called
        called = True
        return {"status": "completed"}

    monkeypatch.setattr(fine_tuning, "run_finetuning_inline", run_inline)

    with pytest.raises(ComputeAdmissionTimeout):
        fine_tuning.run_finetuning_with_compute_reservation(
            {},
            scheduler=scheduler,
            device_id="mps",
            reservation=_reservation(),
            timeout_seconds=0.02,
        )

    assert called is False
    scheduler.release(active)
    assert scheduler.snapshot("mps").active_count == 0
