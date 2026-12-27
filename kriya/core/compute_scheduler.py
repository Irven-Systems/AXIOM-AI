"""Bounded, memory-aware admission for local compute work.

This module discovers coarse device capacity where the OS exposes it and
coordinates reservations declared by callers. It does not estimate model
memory or start work; callers provide explicit reservation components.
"""

from __future__ import annotations

import math
import os
import platform
import ctypes
import socket
import sqlite3
import subprocess
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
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


class ComputeLeaseLost(ComputeSchedulerError):
    """A durable lease expired or no longer belongs to this process."""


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
        if self.total_bytes > MAX_MEMORY_BYTES:
            raise ValueError("A memory reservation cannot exceed the signed 64-bit byte limit.")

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
    lost_event: Event = field(default_factory=Event, repr=False, compare=False)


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


@dataclass(frozen=True)
class DeviceCapacityObservation:
    """Hardware capacity and usage with an explicit measurement scope."""

    device_id: str
    capacity_bytes: int | None
    free_bytes: int | None
    used_bytes: int | None
    source: str
    measurement_scope: str
    device_wide_usage_known: bool
    limitation: str | None = None


def _process_start_identity(pid: int) -> str | None:
    """Return a stable process-start marker where the host exposes one."""
    try:
        import psutil  # type: ignore[import-not-found]

        return f"psutil:{psutil.Process(pid).create_time():.6f}"
    except Exception:
        pass
    if platform.system() == "Linux":
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
            fields = stat_text[stat_text.rfind(")") + 2 :].split()
            return f"proc-start:{fields[19]}"
        except (IndexError, OSError, UnicodeError):
            return None
    if platform.system() == "Darwin":
        try:
            result = subprocess.run(
                ["ps", "-o", "lstart=", "-p", str(pid)],
                check=False,
                capture_output=True,
                text=True,
                timeout=1,
            )
            value = result.stdout.strip()
            return f"ps-start:{value}" if result.returncode == 0 and value else None
        except (OSError, subprocess.SubprocessError):
            return None
    return None


def _process_is_same_live_process(pid: int, start_identity: str | None) -> bool:
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    current = _process_start_identity(pid)
    # If the platform cannot verify identity, preserve the lease conservatively.
    return start_identity is None or current is None or current == start_identity


def _cpu_memory_observation() -> DeviceCapacityObservation:
    try:
        import psutil  # type: ignore[import-not-found]

        memory = psutil.virtual_memory()
        total = int(memory.total)
        available = int(memory.available)
        if total > 0 and 0 <= available <= total:
            return DeviceCapacityObservation(
                "cpu", total, available, total - available,
                "psutil.virtual_memory", "system-wide", True,
            )
    except (ImportError, AttributeError, OSError, TypeError, ValueError):
        pass
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        total_pages = int(os.sysconf("SC_PHYS_PAGES"))
        available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        total = page_size * total_pages
        available = page_size * available_pages
        if page_size > 0 and total > 0 and 0 <= available <= total:
            return DeviceCapacityObservation(
                "cpu", total, available, total - available,
                "os.sysconf", "system-wide", True,
            )
    except (AttributeError, OSError, TypeError, ValueError, OverflowError):
        pass
    if platform.system() == "Windows":
        try:
            windll = getattr(ctypes, "windll", None)
            kernel32 = getattr(windll, "kernel32", None)
            get_memory_status = getattr(kernel32, "GlobalMemoryStatusEx", None)
            if get_memory_status is not None:
                class _MemoryStatusEx(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                status = _MemoryStatusEx()
                status.dwLength = ctypes.sizeof(_MemoryStatusEx)
                if get_memory_status(ctypes.byref(status)) and status.ullTotalPhys > 0:
                    total = int(status.ullTotalPhys)
                    available = int(status.ullAvailPhys)
                    if 0 <= available <= total:
                        return DeviceCapacityObservation(
                            "cpu", total, available, total - available,
                            "GlobalMemoryStatusEx", "system-wide", True,
                        )
        except (AttributeError, OSError, TypeError, ValueError, OverflowError):
            pass
    return DeviceCapacityObservation(
        "cpu", None, None, None, "unavailable", "unknown", False,
        "The platform did not expose a safe system-memory capacity measurement.",
    )


def discover_device_capacities(torch_module: object | None = None) -> tuple[DeviceCapacityObservation, ...]:
    """Discover local device capacities without overstating process-only usage.

    CUDA total/free counters are device-wide. MPS exposes process allocation
    counters but no portable total/free capacity here, so its capacity remains
    unknown and cannot be used for reservation admission. CPU uses system-wide
    memory when psutil or OS page counters are available.
    """
    torch = torch_module
    if torch is None:
        try:
            import torch as imported_torch

            torch = imported_torch
        except (ImportError, OSError):
            torch = None

    observations: list[DeviceCapacityObservation] = []
    cuda = getattr(torch, "cuda", None) if torch is not None else None
    if callable(getattr(cuda, "is_available", None)):
        try:
            cuda_available = bool(cuda.is_available())
        except Exception:
            cuda_available = False
        if cuda_available:
            try:
                count = int(cuda.device_count())
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                count = 0
            for index in range(max(0, min(count, 64))):
                device_id = f"cuda:{index}"
                capacity: int | None = None
                free: int | None = None
                used: int | None = None
                try:
                    capacity = int(cuda.get_device_properties(index).total_memory)
                    if capacity <= 0:
                        capacity = None
                except (AttributeError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
                    capacity = None
                try:
                    free_value, total_value = cuda.mem_get_info(index)
                    free = int(free_value)
                    total = int(total_value)
                    if total > 0 and 0 <= free <= total:
                        capacity = total
                        used = total - free
                    else:
                        free = None
                except (AttributeError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
                    free = None
                observations.append(DeviceCapacityObservation(
                    device_id=device_id,
                    capacity_bytes=capacity,
                    free_bytes=free,
                    used_bytes=used,
                    source="torch.cuda.device_properties+mem_get_info",
                    measurement_scope="device-wide" if free is not None else "capacity-only",
                    device_wide_usage_known=free is not None,
                    limitation=None if free is not None else "CUDA device-wide free memory was unavailable.",
                ))

    mps = getattr(getattr(torch, "backends", None), "mps", None) if torch is not None else None
    if callable(getattr(mps, "is_available", None)):
        try:
            mps_available = bool(mps.is_available())
        except Exception:
            mps_available = False
        if mps_available:
            allocated: int | None = None
            try:
                allocated = int(torch.mps.current_allocated_memory())
                if allocated < 0:
                    allocated = None
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
                allocated = None
            observations.append(DeviceCapacityObservation(
                "mps", None, None, allocated,
                "torch.mps.current_allocated_memory" if allocated is not None else "unavailable",
                "process-only" if allocated is not None else "unknown",
                False,
                "Portable MPS total and device-wide free memory are not exposed by this contract.",
            ))

    observations.append(_cpu_memory_observation())
    return tuple(observations)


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
        lease_store_path: str | Path | None = None,
        lease_ttl_seconds: int = 300,
        busy_timeout_ms: int = 5_000,
    ) -> None:
        if not isinstance(capacities_bytes, Mapping) or not capacities_bytes:
            raise ValueError("At least one explicit device capacity is required.")
        if type(max_active_per_device) is not int or not 1 <= max_active_per_device <= 8:
            raise ValueError("Maximum active requests must be an integer from 1 through 8.")
        if type(max_queue_per_device) is not int or not 0 <= max_queue_per_device <= 128:
            raise ValueError("Maximum queue depth must be an integer from 0 through 128.")
        if type(lease_ttl_seconds) is not int or not 10 <= lease_ttl_seconds <= 86_400:
            raise ValueError("Durable lease TTL must be an integer from 10 through 86400 seconds.")
        if type(busy_timeout_ms) is not int or not 1 <= busy_timeout_ms <= 60_000:
            raise ValueError("SQLite busy timeout must be an integer from 1 through 60000 milliseconds.")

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
        self._lease_ttl_seconds = lease_ttl_seconds
        self._busy_timeout_ms = busy_timeout_ms
        self._host_id = socket.gethostname()[:255]
        self._owner_pid = os.getpid()
        self._owner_identity = _process_start_identity(self._owner_pid)
        self._lease_store_path: Path | None = None
        if lease_store_path is not None:
            raw_path = Path(lease_store_path).expanduser()
            if raw_path.is_symlink():
                raise ValueError("Durable lease database cannot be a symbolic link.")
            try:
                parent = raw_path.parent.resolve(strict=True)
            except (OSError, RuntimeError):
                raise ValueError("Durable lease database parent must already exist locally.") from None
            if not parent.is_dir():
                raise ValueError("Durable lease database parent must be a directory.")
            store_path = parent / raw_path.name
            if store_path.exists() and not store_path.is_file():
                raise ValueError("Durable lease database path must be a regular file.")
            self._lease_store_path = store_path
            self._initialize_lease_store()

    def _connect_lease_store(self) -> sqlite3.Connection:
        if self._lease_store_path is None:
            raise RuntimeError("Durable lease storage is not enabled.")
        connection = sqlite3.connect(
            self._lease_store_path,
            timeout=self._busy_timeout_ms / 1000,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
        return connection

    def _initialize_lease_store(self) -> None:
        connection = self._connect_lease_store()
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS kriya_compute_leases (
                    token TEXT PRIMARY KEY,
                    device_id TEXT NOT NULL,
                    model_bytes INTEGER NOT NULL,
                    kv_cache_bytes INTEGER NOT NULL,
                    batch_bytes INTEGER NOT NULL,
                    workspace_bytes INTEGER NOT NULL,
                    owner_pid INTEGER NOT NULL,
                    owner_identity TEXT,
                    host_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    heartbeat_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS kriya_compute_waiters (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    token TEXT NOT NULL UNIQUE,
                    device_id TEXT NOT NULL,
                    model_bytes INTEGER NOT NULL,
                    kv_cache_bytes INTEGER NOT NULL,
                    batch_bytes INTEGER NOT NULL,
                    workspace_bytes INTEGER NOT NULL,
                    owner_pid INTEGER NOT NULL,
                    owner_identity TEXT,
                    host_id TEXT NOT NULL,
                    created_at REAL NOT NULL
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS kriya_compute_leases_device_idx "
                "ON kriya_compute_leases(device_id, expires_at)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS kriya_compute_waiters_device_idx "
                "ON kriya_compute_waiters(device_id, sequence)"
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS kriya_compute_devices (
                    device_id TEXT PRIMARY KEY,
                    capacity_bytes INTEGER NOT NULL,
                    max_active INTEGER NOT NULL,
                    queue_limit INTEGER NOT NULL
                )"""
            )
            connection.execute("BEGIN IMMEDIATE")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version not in {0, 1}:
                raise ValueError("Durable compute lease database schema is newer than this KRIYA version.")
            existing_devices = {
                row["device_id"]: (row["capacity_bytes"], row["max_active"], row["queue_limit"])
                for row in connection.execute(
                    "SELECT device_id, capacity_bytes, max_active, queue_limit FROM kriya_compute_devices"
                ).fetchall()
            }
            expected_devices = {
                device: (state.capacity_bytes, state.max_active, state.queue_limit)
                for device, state in self._states.items()
            }
            if not existing_devices:
                connection.executemany(
                    "INSERT INTO kriya_compute_devices(device_id, capacity_bytes, max_active, queue_limit) VALUES (?, ?, ?, ?)",
                    [(device, *values) for device, values in sorted(expected_devices.items())],
                )
            elif existing_devices != expected_devices:
                raise ValueError(
                    "Durable compute schedulers must use identical device capacities and queue limits."
                )
            connection.execute("PRAGMA user_version=1")
            connection.commit()
        finally:
            if connection.in_transaction:
                connection.rollback()
            connection.close()

    @contextmanager
    def _lease_transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect_lease_store()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _reservation_values(reservation: MemoryReservation) -> tuple[int, int, int, int]:
        return (
            reservation.model_bytes,
            reservation.kv_cache_bytes,
            reservation.batch_bytes,
            reservation.workspace_bytes,
        )

    def _owner_matches(self, row: sqlite3.Row) -> bool:
        return (
            row["owner_pid"] == os.getpid()
            and row["host_id"] == self._host_id
            and (row["owner_identity"] is None or self._owner_identity is None or row["owner_identity"] == self._owner_identity)
        )

    def _reconcile_expired_locked(self, connection: sqlite3.Connection, now: float) -> int:
        expired_rows = connection.execute(
            "SELECT token, owner_pid, owner_identity, host_id FROM kriya_compute_leases WHERE expires_at <= ?",
            (now,),
        ).fetchall()
        expired_dead_tokens = [
            row["token"]
            for row in expired_rows
            if row["host_id"] != self._host_id
            or not _process_is_same_live_process(row["owner_pid"], row["owner_identity"])
        ]
        removed = 0
        if expired_dead_tokens:
            placeholders = ",".join("?" for _ in expired_dead_tokens)
            removed += connection.execute(
                f"DELETE FROM kriya_compute_leases WHERE token IN ({placeholders})",
                expired_dead_tokens,
            ).rowcount
        removed += connection.execute(
            "DELETE FROM kriya_compute_waiters WHERE created_at <= ?", (now - 86_400,)
        ).rowcount
        for table in ("kriya_compute_leases", "kriya_compute_waiters"):
            rows = connection.execute(
                f"SELECT token, owner_pid, owner_identity, host_id FROM {table} WHERE host_id = ?",
                (self._host_id,),
            ).fetchall()
            dead_tokens = [
                row["token"]
                for row in rows
                if not _process_is_same_live_process(row["owner_pid"], row["owner_identity"])
            ]
            if dead_tokens:
                placeholders = ",".join("?" for _ in dead_tokens)
                removed += connection.execute(
                    f"DELETE FROM {table} WHERE token IN ({placeholders})", dead_tokens
                ).rowcount
        return removed

    def _state(self, device_id: str) -> tuple[str, _DeviceState]:
        device = _device_key(device_id)
        state = self._states.get(device)
        if state is None:
            raise UnknownDeviceCapacity(
                "No verified memory capacity is configured for the requested device."
            )
        return device, state

    def _insert_durable_lease(
        self,
        connection: sqlite3.Connection,
        token: str,
        device: str,
        reservation: MemoryReservation,
        now: float,
    ) -> None:
        connection.execute(
            """INSERT INTO kriya_compute_leases
                (token, device_id, model_bytes, kv_cache_bytes, batch_bytes,
                 workspace_bytes, owner_pid, owner_identity, host_id,
                 created_at, heartbeat_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                token,
                device,
                *self._reservation_values(reservation),
                os.getpid(),
                _process_start_identity(os.getpid()),
                self._host_id,
                now,
                now,
                now + self._lease_ttl_seconds,
            ),
        )

    @staticmethod
    def _durable_active_totals(
        connection: sqlite3.Connection,
        device: str,
        now: float,
    ) -> tuple[int, int]:
        row = connection.execute(
            """SELECT COUNT(*) AS active_count,
                      COALESCE(SUM(model_bytes + kv_cache_bytes + batch_bytes + workspace_bytes), 0) AS reserved_bytes
                 FROM kriya_compute_leases
                WHERE device_id = ?""",
            (device,),
        ).fetchone()
        return int(row["active_count"]), int(row["reserved_bytes"])

    def _acquire_durable(
        self,
        device: str,
        state: _DeviceState,
        reservation: MemoryReservation,
        *,
        timeout: float,
        cancel_event: Event | None,
    ) -> ComputeLease:
        if cancel_event is not None and cancel_event.is_set():
            raise ComputeAdmissionCancelled("Compute request was cancelled before admission.")
        token = uuid.uuid4().hex
        started = time.monotonic()
        deadline = started + timeout
        now = time.time()
        waiter_sequence: int | None = None
        with self._lease_transaction() as connection:
            self._reconcile_expired_locked(connection, now)
            active_count, reserved_bytes = self._durable_active_totals(connection, device, now)
            queued = connection.execute(
                "SELECT COUNT(*) AS count FROM kriya_compute_waiters WHERE device_id = ?",
                (device,),
            ).fetchone()
            if (
                int(queued["count"]) == 0
                and active_count < state.max_active
                and reserved_bytes + reservation.total_bytes <= state.capacity_bytes
            ):
                self._insert_durable_lease(connection, token, device, reservation, now)
                return ComputeLease(device, reservation, 0, 0, token)
            if state.queue_limit == 0 or int(queued["count"]) >= state.queue_limit:
                raise ComputeQueueFull("The device compute queue is full; retry after capacity becomes available.")
            cursor = connection.execute(
                """INSERT INTO kriya_compute_waiters
                    (token, device_id, model_bytes, kv_cache_bytes, batch_bytes,
                     workspace_bytes, owner_pid, owner_identity, host_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    token,
                    device,
                    *self._reservation_values(reservation),
                    os.getpid(),
                    _process_start_identity(os.getpid()),
                    self._host_id,
                    now,
                ),
            )
            waiter_sequence = int(cursor.lastrowid)

        admitted = False
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise ComputeAdmissionCancelled("Compute request was cancelled while waiting in the queue.")
                now = time.time()
                with self._lease_transaction() as connection:
                    self._reconcile_expired_locked(connection, now)
                    waiter = connection.execute(
                        "SELECT sequence FROM kriya_compute_waiters WHERE token = ?",
                        (token,),
                    ).fetchone()
                    if waiter is None:
                        raise ComputeAdmissionCancelled("Durable compute queue entry was removed during reconciliation.")
                    head = connection.execute(
                        "SELECT MIN(sequence) AS sequence FROM kriya_compute_waiters WHERE device_id = ?",
                        (device,),
                    ).fetchone()
                    active_count, reserved_bytes = self._durable_active_totals(connection, device, now)
                    head_sequence = None if head is None else head["sequence"]
                    if (
                        head_sequence is not None
                        and int(waiter["sequence"]) == int(head_sequence)
                        and active_count < state.max_active
                        and reserved_bytes + reservation.total_bytes <= state.capacity_bytes
                    ):
                        queue_position = int(connection.execute(
                            "SELECT COUNT(*) AS count FROM kriya_compute_waiters WHERE device_id = ? AND sequence <= ?",
                            (device, waiter_sequence),
                        ).fetchone()["count"])
                        connection.execute("DELETE FROM kriya_compute_waiters WHERE token = ?", (token,))
                        self._insert_durable_lease(connection, token, device, reservation, now)
                        admitted = True
                        return ComputeLease(
                            device,
                            reservation,
                            queue_position,
                            max(0, int((time.monotonic() - started) * 1000)),
                            token,
                        )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ComputeAdmissionTimeout("The compute queue wait exceeded the configured deadline.")
                time.sleep(min(0.05, remaining))
        finally:
            if not admitted:
                with self._lease_transaction() as connection:
                    connection.execute("DELETE FROM kriya_compute_waiters WHERE token = ?", (token,))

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

        if self._lease_store_path is not None:
            return self._acquire_durable(
                device,
                state,
                reservation,
                timeout=timeout,
                cancel_event=cancel_event,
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
        if self._lease_store_path is not None:
            if not isinstance(lease._token, str):
                raise RuntimeError("The durable compute lease token is invalid.")
            with self._lease_transaction() as connection:
                row = connection.execute(
                    "SELECT * FROM kriya_compute_leases WHERE token = ? AND device_id = ?",
                    (lease._token, device),
                ).fetchone()
                if row is None:
                    raise RuntimeError("Compute lease was already released, expired, or reconciled.")
                if not self._owner_matches(row):
                    raise RuntimeError("Compute lease belongs to another process and cannot be released here.")
                stored_reservation = MemoryReservation(
                    row["model_bytes"], row["kv_cache_bytes"],
                    row["batch_bytes"], row["workspace_bytes"],
                )
                if stored_reservation != lease.reservation:
                    raise RuntimeError("Compute lease reservation does not match its durable record.")
                connection.execute("DELETE FROM kriya_compute_leases WHERE token = ?", (lease._token,))
            return
        with self._condition:
            reservation = state.active.get(lease._token)
            if reservation is None or reservation != lease.reservation:
                raise RuntimeError("Compute lease was already released or belongs to another scheduler.")
            del state.active[lease._token]
            self._condition.notify_all()

    def heartbeat(self, lease: ComputeLease) -> None:
        """Extend one durable lease; local-mode leases need no heartbeat."""
        if not isinstance(lease, ComputeLease):
            raise ValueError("A ComputeLease from this scheduler is required.")
        if self._lease_store_path is None:
            device, state = self._state(lease.device_id)
            with self._condition:
                if state.active.get(lease._token) != lease.reservation:
                    raise ComputeLeaseLost("Compute lease is no longer active.")
            return
        if not isinstance(lease._token, str):
            raise ComputeLeaseLost("The durable compute lease token is invalid.")
        now = time.time()
        device, _state = self._state(lease.device_id)
        with self._lease_transaction() as connection:
            row = connection.execute(
                "SELECT * FROM kriya_compute_leases WHERE token = ? AND device_id = ?",
                (lease._token, device),
            ).fetchone()
            if row is None or row["expires_at"] <= now or not self._owner_matches(row):
                raise ComputeLeaseLost("Durable compute lease expired or belongs to another process.")
            stored_reservation = MemoryReservation(
                row["model_bytes"], row["kv_cache_bytes"],
                row["batch_bytes"], row["workspace_bytes"],
            )
            if stored_reservation != lease.reservation:
                raise ComputeLeaseLost("Durable compute lease reservation changed unexpectedly.")
            connection.execute(
                "UPDATE kriya_compute_leases SET heartbeat_at = ?, expires_at = ? WHERE token = ?",
                (now, now + self._lease_ttl_seconds, lease._token),
            )

    def reconcile_stale_leases(self) -> int:
        """Delete expired leases and locally verifiable dead-process records."""
        if self._lease_store_path is None:
            return 0
        with self._lease_transaction() as connection:
            return self._reconcile_expired_locked(connection, time.time())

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
        if self._lease_store_path is not None:
            stop = Event()
            heartbeat_errors: list[BaseException] = []

            def renew() -> None:
                interval = max(1.0, self._lease_ttl_seconds / 3)
                last_success = time.monotonic()
                while not stop.wait(interval):
                    try:
                        self.heartbeat(lease)
                    except ComputeLeaseLost as exc:
                        heartbeat_errors.append(exc)
                        lease.lost_event.set()
                        return
                    except Exception as exc:
                        if time.monotonic() - last_success >= max(1.0, self._lease_ttl_seconds / 2):
                            heartbeat_errors.append(exc)
                            lease.lost_event.set()
                            return
                        if stop.wait(0.25):
                            return
                        continue
                    last_success = time.monotonic()

            worker = threading.Thread(target=renew, name="kriya-compute-lease-heartbeat", daemon=True)
            worker.start()
            work_error: BaseException | None = None
            try:
                yield lease
            except BaseException as exc:
                work_error = exc
                raise
            finally:
                stop.set()
                worker.join(timeout=max(2.0, self._lease_ttl_seconds / 3 + self._busy_timeout_ms / 1000 + 1.0))
                release_error: Exception | None = None
                try:
                    self.release(lease)
                except Exception as exc:
                    release_error = exc
                if heartbeat_errors and work_error is None:
                    raise ComputeLeaseLost("Durable compute lease heartbeat failed during work.") from heartbeat_errors[0]
                if release_error is not None and work_error is None:
                    raise release_error
            return
        try:
            yield lease
        finally:
            self.release(lease)

    def snapshot(self, device_id: str) -> DeviceSchedulerSnapshot:
        """Return bounded counters for one device without exposing ticket IDs."""
        device, state = self._state(device_id)
        if self._lease_store_path is not None:
            now = time.time()
            with self._lease_transaction() as connection:
                self._reconcile_expired_locked(connection, now)
                active_count, reserved_bytes = self._durable_active_totals(connection, device, now)
                waiting_count = int(connection.execute(
                    "SELECT COUNT(*) AS count FROM kriya_compute_waiters WHERE device_id = ?",
                    (device,),
                ).fetchone()["count"])
            return DeviceSchedulerSnapshot(
                device_id=device,
                capacity_bytes=state.capacity_bytes,
                active_count=active_count,
                reserved_bytes=reserved_bytes,
                waiting_count=waiting_count,
                queue_limit=state.queue_limit,
                max_active=state.max_active,
            )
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
        if self._lease_store_path is not None:
            return tuple(self.snapshot(device) for device in sorted(self._states))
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
