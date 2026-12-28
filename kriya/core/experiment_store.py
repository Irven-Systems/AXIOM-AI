"""Transactional local persistence for autonomous experiments and trials.

The store uses one SQLite database file. Payloads remain caller-defined JSON
objects; lifecycle fields and timestamps are stored canonically and cannot be
overwritten through payload updates.
"""

from __future__ import annotations

import json
import errno
import os
import re
import socket
import sqlite3
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")

EXPERIMENT_STATES = frozenset({"created", "running", "completed", "failed", "cancelled", "paused"})
TERMINAL_EXPERIMENT_STATES = frozenset({"completed", "failed", "cancelled"})
EXPERIMENT_TRANSITIONS: dict[str, frozenset[str]] = {
    "created": frozenset({"running"}),
    "running": frozenset({"completed", "failed", "cancelled", "paused"}),
    "paused": frozenset({"running", "failed", "cancelled"}),
    "completed": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
}

TRIAL_STATES = frozenset({"pending", "running", "promoted", "completed", "failed", "cancelled", "rejected"})
TERMINAL_TRIAL_STATES = frozenset({"completed", "failed", "cancelled", "rejected"})
TRIAL_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"running", "rejected", "cancelled"}),
    "running": frozenset({"promoted", "completed", "rejected", "failed", "cancelled"}),
    "promoted": frozenset({"running", "completed", "failed", "cancelled"}),
    "completed": frozenset(),
    "failed": frozenset(),
    "cancelled": frozenset(),
    "rejected": frozenset(),
}

_CANONICAL_FIELDS = frozenset({
    "id", "experiment_id", "status", "created_at", "updated_at", "started_at", "finished_at", "version",
})
_MAX_PAYLOAD_BYTES = 2_000_000


class ExperimentStoreError(RuntimeError):
    """Base class for durable experiment store errors."""


class ExperimentStoreVersionError(ExperimentStoreError):
    """Raised when the database schema is newer than this implementation."""


class ExperimentConflictError(ExperimentStoreError):
    """Raised when an idempotency key is reused with different initial data."""


class ExperimentConcurrencyError(ExperimentStoreError):
    """Raised when an optional expected version does not match the stored row."""


class ExperimentTransitionError(ExperimentStoreError):
    """Raised when a state transition is not allowed."""


class ExperimentStore:
    """Persist experiments and trials in a local SQLite database.

    ``path`` is the database file, not a workspace directory. Each operation
    opens its own connection, uses WAL mode, and writes under ``BEGIN IMMEDIATE``
    so multiple local engine processes cannot interleave state changes.
    """

    SCHEMA_VERSION = 1
    DEFAULT_BUSY_TIMEOUT_MS = 5_000

    def __init__(self, path: Path, *, busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS) -> None:
        if isinstance(busy_timeout_ms, bool) or not isinstance(busy_timeout_ms, int) or busy_timeout_ms < 1:
            raise ValueError("busy_timeout_ms must be a positive integer.")
        self.path = Path(path)
        if not self.path.name:
            raise ValueError("Experiment database path must name a file.")
        self.busy_timeout_ms = busy_timeout_ms
        self._initialize()

    def create_experiment(self, id: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Create a ``created`` experiment, or return an exact retry's record."""
        experiment_id = _validate_id(id, "experiment ID")
        initial = _normalize_payload(payload)
        serialized = _encode_payload(initial)
        now = _now()
        with self._transaction() as connection:
            current = connection.execute(
                "SELECT * FROM experiments WHERE id = ?", (experiment_id,),
            ).fetchone()
            if current is not None:
                if current["initial_payload_json"] != serialized:
                    raise ExperimentConflictError(f"Experiment ID already exists with different initial data: {experiment_id}")
                return _experiment_record(current)
            connection.execute(
                """INSERT INTO experiments
                   (id, status, payload_json, initial_payload_json, created_at, updated_at, version)
                   VALUES (?, 'created', ?, ?, ?, ?, 1)""",
                (experiment_id, serialized, serialized, now, now),
            )
            row = connection.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
            assert row is not None
            return _experiment_record(row)

    def create_trial(
        self,
        experiment_id: str,
        id: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a ``pending`` trial, or return an exact retry's record."""
        normalized_experiment_id = _validate_id(experiment_id, "experiment ID")
        trial_id = _validate_id(id, "trial ID")
        initial = _normalize_payload(payload)
        serialized = _encode_payload(initial)
        now = _now()
        with self._transaction() as connection:
            if connection.execute(
                "SELECT 1 FROM experiments WHERE id = ?", (normalized_experiment_id,),
            ).fetchone() is None:
                raise KeyError(f"Experiment was not found: {normalized_experiment_id}")
            self._validate_checkpoint_parent(connection, normalized_experiment_id, trial_id, initial)
            current = connection.execute(
                "SELECT * FROM trials WHERE experiment_id = ? AND id = ?",
                (normalized_experiment_id, trial_id),
            ).fetchone()
            if current is not None:
                if current["initial_payload_json"] != serialized:
                    raise ExperimentConflictError(
                        f"Trial ID already exists with different initial data: {normalized_experiment_id}/{trial_id}"
                    )
                return _trial_record(current)
            connection.execute(
                """INSERT INTO trials
                   (experiment_id, id, status, payload_json, initial_payload_json,
                    created_at, updated_at, version)
                   VALUES (?, ?, 'pending', ?, ?, ?, ?, 1)""",
                (normalized_experiment_id, trial_id, serialized, serialized, now, now),
            )
            row = connection.execute(
                "SELECT * FROM trials WHERE experiment_id = ? AND id = ?",
                (normalized_experiment_id, trial_id),
            ).fetchone()
            assert row is not None
            return _trial_record(row)

    def transition_trial(
        self,
        experiment_id: str,
        id: str,
        target: str,
        changes: Mapping[str, Any] | None = None,
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        """Apply a validated trial transition and optional payload changes.

        Repeating a transition with identical values is a no-op. ``expected_version``
        provides compare-and-swap protection for workers updating the same trial.
        """
        normalized_experiment_id = _validate_id(experiment_id, "experiment ID")
        trial_id = _validate_id(id, "trial ID")
        if not isinstance(target, str) or target not in TRIAL_STATES:
            raise ValueError(f"Unsupported trial state: {target!r}")
        patch = _normalize_payload(changes)
        _check_expected_version(expected_version)
        now = _now()
        with self._transaction() as connection:
            row = self._trial_row(connection, normalized_experiment_id, trial_id)
            _check_row_version(row, expected_version, f"{normalized_experiment_id}/{trial_id}")
            current_state = row["status"]
            current_payload = _decode_payload(row["payload_json"])
            if target != current_state and target not in TRIAL_TRANSITIONS[current_state]:
                raise ExperimentTransitionError(f"Trial cannot transition from {current_state!r} to {target!r}.")
            if current_state in TERMINAL_TRIAL_STATES and target != current_state:
                raise ExperimentTransitionError(f"Terminal trial state {current_state!r} cannot be changed.")
            updated_payload = {**current_payload, **patch}
            if target == "running" and "process_identity" in patch:
                updated_payload["resume_required"] = False
            if target in TERMINAL_TRIAL_STATES:
                updated_payload["resume_required"] = False
            if target == current_state and updated_payload == current_payload:
                return _trial_record(row)
            if current_state in TERMINAL_TRIAL_STATES:
                raise ExperimentTransitionError(f"Terminal trial state {current_state!r} is immutable.")
            self._validate_checkpoint_parent(connection, normalized_experiment_id, trial_id, updated_payload)
            started_at = row["started_at"] or (now if target == "running" else None)
            finished_at = now if target in TERMINAL_TRIAL_STATES else None
            connection.execute(
                """UPDATE trials
                   SET status = ?, payload_json = ?, updated_at = ?, started_at = ?, finished_at = ?, version = version + 1
                   WHERE experiment_id = ? AND id = ?""",
                (
                    target, _encode_payload(updated_payload), now, started_at, finished_at,
                    normalized_experiment_id, trial_id,
                ),
            )
            updated = self._trial_row(connection, normalized_experiment_id, trial_id)
            return _trial_record(updated)

    def update_trial(
        self,
        experiment_id: str,
        id: str,
        changes: Mapping[str, Any] | None = None,
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        """Merge JSON payload fields without changing a trial's lifecycle state."""
        normalized_experiment_id = _validate_id(experiment_id, "experiment ID")
        trial_id = _validate_id(id, "trial ID")
        patch = _normalize_payload(changes)
        _check_expected_version(expected_version)
        with self._transaction() as connection:
            row = self._trial_row(connection, normalized_experiment_id, trial_id)
            _check_row_version(row, expected_version, f"{normalized_experiment_id}/{trial_id}")
            current_payload = _decode_payload(row["payload_json"])
            updated_payload = {**current_payload, **patch}
            if updated_payload == current_payload:
                return _trial_record(row)
            if row["status"] in TERMINAL_TRIAL_STATES:
                raise ExperimentTransitionError(f"Terminal trial state {row['status']!r} is immutable.")
            self._validate_checkpoint_parent(connection, normalized_experiment_id, trial_id, updated_payload)
            now = _now()
            connection.execute(
                """UPDATE trials SET payload_json = ?, updated_at = ?, version = version + 1
                   WHERE experiment_id = ? AND id = ?""",
                (_encode_payload(updated_payload), now, normalized_experiment_id, trial_id),
            )
            return _trial_record(self._trial_row(connection, normalized_experiment_id, trial_id))

    def transition_experiment(
        self,
        id: str,
        target: str,
        changes: Mapping[str, Any] | None = None,
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        """Apply the experiment state machine, including pause and resume."""
        experiment_id = _validate_id(id, "experiment ID")
        if not isinstance(target, str) or target not in EXPERIMENT_STATES:
            raise ValueError(f"Unsupported experiment state: {target!r}")
        patch = _normalize_payload(changes)
        _check_expected_version(expected_version)
        now = _now()
        with self._transaction() as connection:
            row = connection.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
            if row is None:
                raise KeyError(f"Experiment was not found: {experiment_id}")
            _check_row_version(row, expected_version, experiment_id)
            current_state = row["status"]
            current_payload = _decode_payload(row["payload_json"])
            if target != current_state and target not in EXPERIMENT_TRANSITIONS[current_state]:
                raise ExperimentTransitionError(
                    f"Experiment cannot transition from {current_state!r} to {target!r}."
                )
            updated_payload = {**current_payload, **patch}
            if target == current_state and updated_payload == current_payload:
                return _experiment_record(row)
            if current_state in TERMINAL_EXPERIMENT_STATES:
                raise ExperimentTransitionError(f"Terminal experiment state {current_state!r} is immutable.")
            started_at = row["started_at"] or (now if target == "running" else None)
            finished_at = now if target in TERMINAL_EXPERIMENT_STATES else None
            connection.execute(
                """UPDATE experiments
                   SET status = ?, payload_json = ?, updated_at = ?, started_at = ?, finished_at = ?, version = version + 1
                   WHERE id = ?""",
                (target, _encode_payload(updated_payload), now, started_at, finished_at, experiment_id),
            )
            updated = connection.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
            assert updated is not None
            return _experiment_record(updated)

    def update_experiment(
        self,
        id: str,
        changes: Mapping[str, Any] | None = None,
        *,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        """Merge experiment payload fields without changing lifecycle state."""
        experiment_id = _validate_id(id, "experiment ID")
        patch = _normalize_payload(changes)
        _check_expected_version(expected_version)
        with self._transaction() as connection:
            row = connection.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
            if row is None:
                raise KeyError(f"Experiment was not found: {experiment_id}")
            _check_row_version(row, expected_version, experiment_id)
            current_payload = _decode_payload(row["payload_json"])
            updated_payload = {**current_payload, **patch}
            if updated_payload == current_payload:
                return _experiment_record(row)
            if row["status"] in TERMINAL_EXPERIMENT_STATES:
                raise ExperimentTransitionError(f"Terminal experiment state {row['status']!r} is immutable.")
            now = _now()
            connection.execute(
                "UPDATE experiments SET payload_json = ?, updated_at = ?, version = version + 1 WHERE id = ?",
                (_encode_payload(updated_payload), now, experiment_id),
            )
            updated = connection.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
            assert updated is not None
            return _experiment_record(updated)

    def get_experiment(self, id: str) -> dict[str, Any] | None:
        """Return one experiment or ``None`` when the identifier is unknown."""
        experiment_id = _validate_id(id, "experiment ID")
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
        return None if row is None else _experiment_record(row)

    def list_experiments(self, *, limit: int = 1_000) -> list[dict[str, Any]]:
        """List newest experiments first for compatible-run warm starts."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10_000:
            raise ValueError("Experiment list limit must be between 1 and 10000.")
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC, id DESC LIMIT ?", (limit,),
            ).fetchall()
        return [_experiment_record(row) for row in rows]

    def list_trials(
        self,
        experiment_id: str,
        *,
        resumable_only: bool = False,
        limit: int = 1_000,
    ) -> list[dict[str, Any]]:
        """List trials in stable creation order, optionally excluding terminals."""
        normalized_experiment_id = _validate_id(experiment_id, "experiment ID")
        if type(resumable_only) is not bool:
            raise ValueError("resumable_only must be a boolean.")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10_000:
            raise ValueError("Trial list limit must be between 1 and 10000.")
        with self._connection() as connection:
            if resumable_only:
                placeholders = ",".join("?" for _ in TERMINAL_TRIAL_STATES)
                rows = connection.execute(
                    f"""SELECT * FROM trials WHERE experiment_id = ?
                        AND status NOT IN ({placeholders}) ORDER BY created_at, id LIMIT ?""",
                    (normalized_experiment_id, *sorted(TERMINAL_TRIAL_STATES), limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM trials WHERE experiment_id = ? ORDER BY created_at, id LIMIT ?",
                    (normalized_experiment_id, limit),
                ).fetchall()
        return [_trial_record(row) for row in rows]

    def reconcile_stale_workers(self) -> dict[str, Any]:
        """Mark only workers whose persisted process identity is provably stale.

        A stale running trial remains nonterminal and receives ``resume_required``
        plus an evidence record. Unknown identities are left untouched.
        """
        reconciled: list[dict[str, Any]] = []
        now = _now()
        with self._transaction() as connection:
            rows = connection.execute("SELECT * FROM trials WHERE status = 'running' ORDER BY created_at, id").fetchall()
            for row in rows:
                payload = _decode_payload(row["payload_json"])
                identity = payload.get("process_identity")
                if not isinstance(identity, dict):
                    continue
                stale, reason = _process_identity_is_stale(identity)
                if not stale:
                    continue
                updated_payload = {
                    **payload,
                    "process_identity": None,
                    "last_process_identity": identity,
                    "resume_required": True,
                    "worker_reconciliation": {
                        "state": "stale",
                        "reason": reason,
                        "checked_at": now,
                        "process_identity": identity,
                    },
                }
                connection.execute(
                    """UPDATE trials SET payload_json = ?, updated_at = ?, version = version + 1
                       WHERE experiment_id = ? AND id = ?""",
                    (
                        _encode_payload(updated_payload), now, row["experiment_id"], row["id"],
                    ),
                )
                updated = self._trial_row(connection, row["experiment_id"], row["id"])
                reconciled.append(_trial_record(updated))
        return {"count": len(reconciled), "trials": reconciled, "checked_at": now}

    def _validate_checkpoint_parent(
        self,
        connection: sqlite3.Connection,
        experiment_id: str,
        trial_id: str,
        payload: Mapping[str, Any],
    ) -> None:
        parent_id = payload.get("checkpoint_parent_id")
        if parent_id is None:
            return
        parent_id = _validate_id(parent_id, "checkpoint parent trial ID")
        if parent_id == trial_id:
            raise ValueError("A trial cannot be its own checkpoint parent.")
        exists = connection.execute(
            "SELECT 1 FROM trials WHERE experiment_id = ? AND id = ?",
            (experiment_id, parent_id),
        ).fetchone()
        if exists is None:
            raise ValueError(f"Checkpoint parent trial does not exist: {parent_id}")

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        self._check_path()
        connection = sqlite3.connect(
            str(self.path), timeout=self.busy_timeout_ms / 1000, isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA synchronous = FULL")
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.rollback()
                raise
            else:
                connection.commit()

    def _initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._check_path()
        connection = sqlite3.connect(
            str(self.path), timeout=self.busy_timeout_ms / 1000, isolation_level=None,
        )
        try:
            connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute("BEGIN IMMEDIATE")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version < 0:
                raise ExperimentStoreVersionError("Experiment database schema version cannot be negative.")
            if version > self.SCHEMA_VERSION:
                raise ExperimentStoreVersionError(
                    f"Experiment database schema {version} is newer than supported schema {self.SCHEMA_VERSION}."
                )
            if version == 0:
                connection.execute(
                    """CREATE TABLE experiments (
                        id TEXT PRIMARY KEY,
                        status TEXT NOT NULL CHECK (status IN ('created', 'running', 'completed', 'failed', 'cancelled', 'paused')),
                        payload_json TEXT NOT NULL,
                        initial_payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        started_at TEXT,
                        finished_at TEXT,
                        version INTEGER NOT NULL CHECK (version >= 1)
                    )"""
                )
                connection.execute(
                    """CREATE TABLE trials (
                        experiment_id TEXT NOT NULL,
                        id TEXT NOT NULL,
                        status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'promoted', 'completed', 'failed', 'cancelled', 'rejected')),
                        payload_json TEXT NOT NULL,
                        initial_payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        started_at TEXT,
                        finished_at TEXT,
                        version INTEGER NOT NULL CHECK (version >= 1),
                        PRIMARY KEY (experiment_id, id),
                        FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE CASCADE
                    )"""
                )
                connection.execute(
                    "CREATE INDEX trials_by_experiment_status ON trials(experiment_id, status, created_at, id)"
                )
                connection.execute(f"PRAGMA user_version = {self.SCHEMA_VERSION}")
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _check_path(self) -> None:
        if self.path.is_symlink():
            raise ValueError(f"Experiment database must not be a symbolic link: {self.path}")
        if self.path.exists() and not self.path.is_file():
            raise ValueError(f"Experiment database path must be a file: {self.path}")

    @staticmethod
    def _trial_row(connection: sqlite3.Connection, experiment_id: str, trial_id: str) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM trials WHERE experiment_id = ? AND id = ?", (experiment_id, trial_id),
        ).fetchone()
        if row is None:
            raise KeyError(f"Trial was not found: {experiment_id}/{trial_id}")
        return row


def current_process_identity() -> dict[str, Any]:
    """Return an identity suitable for ``payload['process_identity']``.

    On Linux the start identity includes the boot ID and kernel start tick, so
    reconciliation can distinguish a reused PID from the original worker.
    Other platforms still record the host and PID; a live PID without a
    comparable start identity is treated as unknown by recovery.
    """
    return {
        "pid": os.getpid(),
        "start_identity": _process_start_identity(os.getpid()),
        "host_id": socket.gethostname(),
    }


def _process_start_identity(pid: int) -> str | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        tail = stat_text.rsplit(")", 1)[1].strip().split()
        start_ticks = tail[19]
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except (OSError, IndexError, UnicodeError):
        return None
    return f"{boot_id}:{start_ticks}"


def _process_identity_is_stale(identity: Mapping[str, Any]) -> tuple[bool, str | None]:
    pid = identity.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False, None
    if pid > 2_147_483_647:
        return False, None
    host_id = identity.get("host_id")
    if host_id is not None and host_id != socket.gethostname():
        return False, None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True, "pid_not_running"
    except PermissionError:
        return False, None
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return True, "pid_not_running"
        return False, None
    expected_start = identity.get("start_identity")
    if not isinstance(expected_start, str) or not expected_start:
        return False, None
    current_start = _process_start_identity(pid)
    if current_start is None:
        return False, None
    if current_start != expected_start:
        return True, "pid_start_identity_mismatch"
    return False, None


def _validate_id(value: str, label: str) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be 1 to 128 ASCII letters, digits, '.', '_', ':', or '-'.")
    return value


def _normalize_payload(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if payload is None:
        return {}
    if not isinstance(payload, Mapping):
        raise ValueError("Experiment payloads must be JSON objects.")
    normalized = dict(payload)
    reserved = sorted(_CANONICAL_FIELDS.intersection(normalized))
    if reserved:
        raise ValueError(f"Payload cannot set canonical field(s): {', '.join(reserved)}")
    _encode_payload(normalized)
    return normalized


def _encode_payload(payload: Mapping[str, Any]) -> str:
    if not isinstance(payload, Mapping):
        raise ValueError("Experiment payloads must be JSON objects.")
    try:
        _validate_json_value(dict(payload), set())
        serialized = json.dumps(
            dict(payload), ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"),
        )
        encoded = serialized.encode("utf-8")
    except (TypeError, ValueError, RecursionError, UnicodeEncodeError) as exc:
        raise ValueError("Experiment payload must contain only finite standard JSON values.") from exc
    if len(encoded) > _MAX_PAYLOAD_BYTES:
        raise ValueError("Experiment payload exceeds the 2 MB per-record limit.")
    return serialized


def _validate_json_value(value: Any, ancestors: set[int]) -> None:
    if value is None or type(value) in {bool, int, float}:
        return
    if isinstance(value, str):
        value.encode("utf-8")
        return
    if isinstance(value, dict):
        identity = id(value)
        if identity in ancestors:
            raise ValueError("Circular payload values are not supported.")
        ancestors.add(identity)
        try:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ValueError("Experiment payload object keys must be strings.")
                key.encode("utf-8")
                _validate_json_value(item, ancestors)
        finally:
            ancestors.remove(identity)
        return
    if isinstance(value, list):
        identity = id(value)
        if identity in ancestors:
            raise ValueError("Circular payload values are not supported.")
        ancestors.add(identity)
        try:
            for item in value:
                _validate_json_value(item, ancestors)
        finally:
            ancestors.remove(identity)
        return
    raise ValueError(f"Unsupported JSON value type: {type(value).__name__}.")


def _decode_payload(serialized: str) -> dict[str, Any]:
    try:
        payload = json.loads(serialized, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ExperimentStoreError("Stored experiment payload is not valid standard JSON.") from exc
    if not isinstance(payload, dict):
        raise ExperimentStoreError("Stored experiment payload is not a JSON object.")
    return payload


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON constant {value} is not supported.")


def _check_expected_version(version: int | None) -> None:
    if version is not None and (isinstance(version, bool) or not isinstance(version, int) or version < 1):
        raise ValueError("expected_version must be a positive integer.")


def _check_row_version(row: sqlite3.Row, expected: int | None, label: str) -> None:
    if expected is not None and row["version"] != expected:
        raise ExperimentConcurrencyError(
            f"Stored version changed for {label}: expected {expected}, found {row['version']}."
        )


def _experiment_record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        **_decode_payload(row["payload_json"]),
        "id": row["id"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "version": row["version"],
    }


def _trial_record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        **_decode_payload(row["payload_json"]),
        "id": row["id"],
        "experiment_id": row["experiment_id"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "version": row["version"],
    }


def _now() -> str:
    return datetime.now(UTC).isoformat()
