"""Bounded, memory-aware admission for local compute work.

This module only coordinates reservations declared by callers. It does not
inspect hardware, estimate memory use, load models, or start work. Callers must
provide a verified per-device capacity and explicit reservation components.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Event
from typing import Iterator, Mapping

MAX_MEMORY_BYTES = 2**63 - 1


class ComputeSchedulerError(RuntimeError):
    """Base class for compute-admission failures."""


class UnknownDeviceCapacity(ComputeSchedulerError):
    """The requested device has no verified capacity in this scheduler."""


class ReservationExceedsCapacity(ComputeSchedulerError):
    """One request reserves more memory than the device can provide."""


class ComputeQueueFull(ComputeSchedulerError):
    """The device's bounded wait queue is full."""


class ComputeAdmissionTimeout(ComputeSchedulerError):
    """A request reached its deadline before it could be admitted."""


class ComputeAdmissionCancelled(ComputeSchedulerError):
    """A waiting request was cooperatively cancelled."""


@dataclass(frozen=True)
class MemoryReservation:
    """Explicit byte reservations for one planned local compute operation.

    Each component is supplied by the caller. The sum is a planning budget,
    not observed allocator use or proof that a backend will fit.
    """

    model_bytes: int
    kv_cache_bytes: int
    batch_bytes: int
    workspace_bytes: int

    def __post_init__(self) -> None:
        for name in (
            "model_bytes",
            "kv_cache_bytes",
            "batch_bytes",
            "workspace_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= MAX_MEMORY_BYTES:
                raise ValueError(
                    f"{name} must be an integer byte count from zero through {MAX_MEMORY_BYTES}."
                )
        if self.total_bytes <= 0:
            raise ValueError("A memory reservation must reserve at least one byte.")

    @property
    def total_bytes(self) -> int:
        return (
            self.model_bytes
            + self.kv_cache_bytes
            + self.batch_bytes
            + self.workspace_bytes
        )


@dataclass(frozen=True)
class ComputeLease:
    """An admitted reservation that must be released exactly once."""

    device_id: str
    reservation: MemoryReservation
    queue_position: int
    waited_ms: int
    _token: object = field(repr=False, compare=False)


@dataclass(frozen=True)
class DeviceSchedulerSnapshot:
    """Safe counters for one configured device; no model identifiers included."""

    device_id: str
    capacity_bytes: int
    active_count: int
    reserved_bytes: int
    waiting_count: int
    queue_limit: int
    max_active: int


@dataclass
class _Waiter:
    token: object
    reservation: MemoryReservation
    queue_position: int


@dataclass
class _DeviceState:
    capacity_bytes: int
    max_active: int
    queue_limit: int
    active: dict[object, MemoryReservation] = field(default_factory=dict)
    waiters: deque[_Waiter] = field(default_factory=deque)
    waiter_positions: dict[object, int] = field(default_factory=dict)

    @property
    def reserved_bytes(self) -> int:
        return sum(reservation.total_bytes for reservation in self.active.values())


def _device_key(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Device ID must be a string.")
    normalized = value.strip().lower()
    if (
        not normalized
        or len(normalized) > 64
        or any(ord(character) < 33 or ord(character) == 127 for character in normalized)
    ):
        raise ValueError("Device ID must contain 1–64 printable non-space characters.")
    return normalized


class ComputeScheduler:
    """FIFO memory-reservation scheduler with independent per-device queues.

    A request supplies all four reservation components and a timeout. Capacities
    are fixed, explicit byte budgets passed to the constructor. Requests for an
    unknown device or a single reservation larger than its device fail closed.
    A waiting head request is never bypassed by a smaller later request.
    """

    def __init__(
        self,
        capacities_bytes: Mapping[str, int],
        *,
        max_active_per_device: int = 1,
        max_queue_per_device: int = 32,
    ) -> None:
        if not isinstance(capacities_bytes, Mapping) or not capacities_bytes:
            raise ValueError("At least one explicit device capacity is required.")
        if type(max_active_per_device) is not int or not 1 <= max_active_per_device <= 8:
            raise ValueError("Maximum active requests must be an integer from 1 through 8.")
        if type(max_queue_per_device) is not int or not 0 <= max_queue_per_device <= 128:
            raise ValueError("Maximum queue depth must be an integer from 0 through 128.")

        self._states: dict[str, _DeviceState] = {}
        for raw_device, capacity in capacities_bytes.items():
            device = _device_key(raw_device)
            if device in self._states:
                raise ValueError("Device IDs must be unique after normalization.")
            if type(capacity) is not int or not 1 <= capacity <= MAX_MEMORY_BYTES:
                raise ValueError(
                    f"Every device capacity must be a positive integer byte count no larger than {MAX_MEMORY_BYTES}."
                )
            self._states[device] = _DeviceState(
                capacity_bytes=capacity,
                max_active=max_active_per_device,
                queue_limit=max_queue_per_device,
            )
        self._condition = threading.Condition(threading.Lock())

    def _state(self, device_id: str) -> tuple[str, _DeviceState]:
        device = _device_key(device_id)
        state = self._states.get(device)
        if state is None:
            raise UnknownDeviceCapacity(
                "No verified memory capacity is configured for the requested device."
            )
        return device, state

    @staticmethod
    def _validate_timeout(timeout_seconds: object) -> float:
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
            raise ValueError("Admission timeout must be finite, above zero, and at most 900 seconds.")
        try:
            timeout = float(timeout_seconds)
        except (OverflowError, TypeError, ValueError):
            raise ValueError("Admission timeout must be finite, above zero, and at most 900 seconds.") from None
        if not math.isfinite(timeout) or not 0 < timeout <= 900:
            raise ValueError("Admission timeout must be finite, above zero, and at most 900 seconds.")
        return timeout

    def acquire(
        self,
        device_id: str,
        reservation: MemoryReservation,
        *,
        timeout_seconds: float,
        cancel_event: Event | None = None,
    ) -> ComputeLease:
        """Wait for a FIFO reservation and return a lease to release later."""
        device, state = self._state(device_id)
        if not isinstance(reservation, MemoryReservation):
            raise ValueError("An explicit MemoryReservation is required.")
        timeout = self._validate_timeout(timeout_seconds)
        if cancel_event is not None and not callable(getattr(cancel_event, "is_set", None)):
            raise ValueError("Cancellation signal must provide is_set().")
        if reservation.total_bytes > state.capacity_bytes:
            raise ReservationExceedsCapacity(
                "Requested memory reservation exceeds the configured device capacity."
            )

        started = time.monotonic()
        deadline = started + timeout
        token = object()
        with self._condition:
            if cancel_event is not None and cancel_event.is_set():
                raise ComputeAdmissionCancelled("Compute request was cancelled before admission.")
            can_start = (
                len(state.active) < state.max_active
                and not state.waiters
                and state.reserved_bytes + reservation.total_bytes <= state.capacity_bytes
            )
            if can_start:
                state.active[token] = reservation
                return ComputeLease(device, reservation, 0, 0, token)
            if state.queue_limit == 0 or len(state.waiters) >= state.queue_limit:
                raise ComputeQueueFull("The device compute queue is full; retry after capacity becomes available.")

            waiter = _Waiter(token, reservation, len(state.waiters) + 1)
            state.waiters.append(waiter)
            state.waiter_positions[token] = waiter.queue_position
            try:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise ComputeAdmissionCancelled("Compute request was cancelled while waiting in the queue.")
                    if (
                        state.waiters
                        and state.waiters[0].token is token
                        and len(state.active) < state.max_active
                        and state.reserved_bytes + reservation.total_bytes <= state.capacity_bytes
                    ):
                        queue_position = state.waiter_positions.pop(token, waiter.queue_position)
                        state.waiters.popleft()
                        state.active[token] = reservation
                        self._renumber(state)
                        self._condition.notify_all()
                        return ComputeLease(
                            device,
                            reservation,
                            queue_position,
                            max(0, int((time.monotonic() - started) * 1000)),
                            token,
                        )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ComputeAdmissionTimeout(
                            "The compute queue wait exceeded the configured deadline."
                        )
                    self._condition.wait(min(0.05, remaining))
            finally:
                if any(item.token is token for item in state.waiters):
                    state.waiters = deque(item for item in state.waiters if item.token is not token)
                    state.waiter_positions.pop(token, None)
                    self._renumber(state)
                    self._condition.notify_all()

    @staticmethod
    def _renumber(state: _DeviceState) -> None:
        state.waiter_positions.clear()
        for position, waiter in enumerate(state.waiters, start=1):
            waiter.queue_position = position
            state.waiter_positions[waiter.token] = position

    def release(self, lease: ComputeLease) -> None:
        """Release an admitted lease and wake waiters on its device."""
        if not isinstance(lease, ComputeLease):
            raise ValueError("A ComputeLease from this scheduler is required.")
        device, state = self._state(lease.device_id)
        with self._condition:
            reservation = state.active.get(lease._token)
            if reservation is None or reservation != lease.reservation:
                raise RuntimeError("Compute lease was already released or belongs to another scheduler.")
            del state.active[lease._token]
            self._condition.notify_all()

    @contextmanager
    def hold(
        self,
        device_id: str,
        reservation: MemoryReservation,
        *,
        timeout_seconds: float,
        cancel_event: Event | None = None,
    ) -> Iterator[ComputeLease]:
        """Context-manager form that always returns its reservation on exit."""
        lease = self.acquire(
            device_id,
            reservation,
            timeout_seconds=timeout_seconds,
            cancel_event=cancel_event,
        )
        try:
            yield lease
        finally:
            self.release(lease)

    def snapshot(self, device_id: str) -> DeviceSchedulerSnapshot:
        """Return bounded counters for one device without exposing ticket IDs."""
        device, state = self._state(device_id)
        with self._condition:
            return DeviceSchedulerSnapshot(
                device_id=device,
                capacity_bytes=state.capacity_bytes,
                active_count=len(state.active),
                reserved_bytes=state.reserved_bytes,
                waiting_count=len(state.waiters),
                queue_limit=state.queue_limit,
                max_active=state.max_active,
            )

    def snapshots(self) -> tuple[DeviceSchedulerSnapshot, ...]:
        """Return device snapshots in canonical ID order."""
        with self._condition:
            return tuple(
                DeviceSchedulerSnapshot(
                    device_id=device,
                    capacity_bytes=self._states[device].capacity_bytes,
                    active_count=len(self._states[device].active),
                    reserved_bytes=self._states[device].reserved_bytes,
                    waiting_count=len(self._states[device].waiters),
                    queue_limit=self._states[device].queue_limit,
                    max_active=self._states[device].max_active,
                )
                for device in sorted(self._states)
            )
