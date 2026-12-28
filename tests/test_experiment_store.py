from __future__ import annotations

import multiprocessing
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from kriya.core import experiment_store
from kriya.core.experiment_store import (
    ExperimentConcurrencyError,
    ExperimentConflictError,
    ExperimentStore,
    ExperimentStoreVersionError,
    ExperimentTransitionError,
)


def _read_experiment_in_fresh_process(database: str, output: Any) -> None:
    record = ExperimentStore(Path(database)).get_experiment("restart-proof")
    output.put(record)


def test_persisted_experiment_survives_a_fresh_process_open(tmp_path):
    database = tmp_path / "experiments.sqlite3"
    store = ExperimentStore(database)
    store.create_experiment("restart-proof", {"candidate_plan": [{"id": "trial-1"}]})
    store.create_trial("restart-proof", "trial-1", {"metrics": {"quality_score": 0.7}})
    store.transition_trial("restart-proof", "trial-1", "running")
    store.update_trial("restart-proof", "trial-1", {"checkpoint_lineage": {"completed_steps": 2}})

    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    worker = context.Process(target=_read_experiment_in_fresh_process, args=(str(database), output))
    worker.start()
    worker.join(10)

    assert worker.exitcode == 0
    record = output.get(timeout=1)
    assert record["candidate_plan"] == [{"id": "trial-1"}]
    persisted_trial = ExperimentStore(database).list_trials("restart-proof")[0]
    assert persisted_trial["checkpoint_lineage"] == {"completed_steps": 2}
    assert persisted_trial["status"] == "running"


def test_store_creates_idempotent_experiment_and_trial_with_json_metadata(tmp_path):
    database = tmp_path / "runs" / "experiments.sqlite3"
    store = ExperimentStore(database)
    experiment = store.create_experiment("exp-1", {
        "config": {"objective": "quality"},
        "budget": {"trials": 4, "seconds": 600},
        "metrics": {"baseline": 0.62},
    })
    assert experiment["id"] == "exp-1"
    assert experiment["status"] == "created"
    assert experiment["version"] == 1
    assert experiment["config"] == {"objective": "quality"}
    assert experiment["budget"]["trials"] == 4
    assert store.create_experiment("exp-1", {
        "metrics": {"baseline": 0.62},
        "budget": {"seconds": 600, "trials": 4},
        "config": {"objective": "quality"},
    }) == experiment

    baseline = store.create_trial("exp-1", "baseline", {"config": {"rank": 8}, "budget": {"steps": 10}})
    candidate = store.create_trial("exp-1", "candidate", {
        "config": {"rank": 16},
        "budget": {"steps": 20},
        "metrics": {"validation_loss": 0.41},
        "backend": "transformers-peft",
        "process_identity": {"pid": 123, "start_identity": "boot:42"},
        "artifact": {"path": "outputs/candidate", "sha256": "a" * 64},
        "checkpoint_parent_id": baseline["id"],
        "checkpoint": {"path": "checkpoints/step-10", "sha256": "b" * 64},
    })
    assert candidate["status"] == "pending"
    assert candidate["experiment_id"] == "exp-1"
    assert candidate["checkpoint_parent_id"] == "baseline"
    assert candidate["artifact"]["sha256"] == "a" * 64
    assert candidate["checkpoint"]["path"] == "checkpoints/step-10"
    assert store.create_trial("exp-1", "candidate", {
        "checkpoint": {"sha256": "b" * 64, "path": "checkpoints/step-10"},
        "checkpoint_parent_id": "baseline",
        "artifact": {"sha256": "a" * 64, "path": "outputs/candidate"},
        "backend": "transformers-peft",
        "metrics": {"validation_loss": 0.41},
        "budget": {"steps": 20},
        "config": {"rank": 16},
        "process_identity": {"start_identity": "boot:42", "pid": 123},
    }) == candidate

    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert connection.execute("PRAGMA user_version").fetchone()[0] == ExperimentStore.SCHEMA_VERSION


def test_trial_state_machine_updates_metrics_and_preserves_terminal_records(tmp_path):
    store = ExperimentStore(tmp_path / "experiments.sqlite3")
    store.create_experiment("exp")
    trial = store.create_trial("exp", "trial", {"config": {"rank": 4}, "budget": {"steps": 5}})
    trial = store.transition_trial("exp", "trial", "running", {"process_identity": {"pid": 4321}})
    assert trial["status"] == "running"
    assert trial["started_at"] is not None
    assert trial["version"] == 2

    updated = store.update_trial("exp", "trial", {
        "metrics": {"validation_loss": 0.3},
        "artifact": {"path": "out/model", "sha256": "c" * 64},
    }, expected_version=trial["version"])
    assert updated["status"] == "running"
    assert updated["metrics"]["validation_loss"] == 0.3
    assert updated["artifact"]["sha256"] == "c" * 64
    assert store.update_trial("exp", "trial", {"metrics": {"validation_loss": 0.3}})["version"] == 3
    assert store.get_experiment("exp")["id"] == "exp"

    promoted = store.transition_trial("exp", "trial", "promoted", {
        "checkpoint": {"path": "checkpoints/step-5", "sha256": "d" * 64},
        "fidelity": {"steps": 5},
    })
    assert promoted["status"] == "promoted"
    resumed = store.transition_trial("exp", "trial", "running", {
        "budget": {"steps": 10},
        "process_identity": {"pid": 5432, "start_identity": "boot:99"},
    })
    assert resumed["status"] == "running"
    assert resumed["budget"]["steps"] == 10
    completed = store.transition_trial("exp", "trial", "completed", {"metrics": {"validation_loss": 0.2}})
    assert completed["finished_at"] is not None
    assert store.transition_trial("exp", "trial", "completed") == completed
    assert store.list_trials("exp", resumable_only=True) == []
    assert store.list_trials("exp")[0]["status"] == "completed"
    assert store.list_experiments()[0]["id"] == "exp"

    with pytest.raises(ExperimentTransitionError):
        store.transition_trial("exp", "trial", "running")
    with pytest.raises(ExperimentTransitionError):
        store.update_trial("exp", "trial", {"metrics": {"validation_loss": 0.1}})
    with pytest.raises(ExperimentTransitionError):
        store.transition_trial("exp", "trial", "completed", {"metrics": {"validation_loss": 0.1}})


def test_running_trial_can_be_rejected_after_measured_fidelity(tmp_path):
    store = ExperimentStore(tmp_path / "experiments.sqlite3")
    store.create_experiment("exp")
    store.create_trial("exp", "candidate")
    store.transition_trial("exp", "candidate", "running", {"fidelity_steps": 1})
    rejected = store.transition_trial(
        "exp", "candidate", "rejected", {"rejection_reason": "measured validation score"},
    )
    assert rejected["status"] == "rejected"
    assert rejected["rejection_reason"] == "measured validation score"


def test_experiment_pause_resume_and_terminal_idempotency(tmp_path):
    store = ExperimentStore(tmp_path / "experiments.sqlite3")
    created = store.create_experiment("exp")
    running = store.transition_experiment("exp", "running", expected_version=created["version"])
    paused = store.transition_experiment("exp", "paused", {"pause_reason": "user"})
    updated = store.update_experiment("exp", {"budget_remaining": {"seconds": 450}})
    assert updated["status"] == "paused"
    assert updated["budget_remaining"]["seconds"] == 450
    assert store.update_experiment("exp", {"budget_remaining": {"seconds": 450}}) == updated
    resumed = store.transition_experiment("exp", "running")
    assert resumed["status"] == "running"
    assert resumed["started_at"] == running["started_at"]
    assert paused["pause_reason"] == "user"
    completed = store.transition_experiment("exp", "completed")
    assert store.transition_experiment("exp", "completed") == completed
    with pytest.raises(ExperimentTransitionError):
        store.transition_experiment("exp", "running")


def test_concurrent_idempotent_trial_creates_are_serialized_by_sqlite(tmp_path):
    database = tmp_path / "experiments.sqlite3"
    store = ExperimentStore(database)
    store.create_experiment("exp")

    def create_trial(_index):
        return ExperimentStore(database).create_trial("exp", "shared", {"budget": {"steps": 20}})

    with ThreadPoolExecutor(max_workers=6) as workers:
        records = list(workers.map(create_trial, range(12)))
    assert all(record == records[0] for record in records)
    assert store.list_trials("exp") == [records[0]]


def test_create_conflicts_reserved_fields_and_json_validation(tmp_path):
    store = ExperimentStore(tmp_path / "experiments.sqlite3")
    store.create_experiment("exp", {"config": {"rank": 4}})
    with pytest.raises(ExperimentConflictError):
        store.create_experiment("exp", {"config": {"rank": 8}})
    with pytest.raises(ValueError, match="canonical"):
        store.create_experiment("another", {"status": "running"})
    with pytest.raises(ValueError, match="ID"):
        store.create_experiment("bad id")
    with pytest.raises(ValueError, match="finite standard JSON"):
        store.create_experiment("nan", {"value": float("nan")})
    with pytest.raises(ValueError, match="finite standard JSON"):
        store.create_experiment("object", {"value": object()})
    with pytest.raises(ValueError, match="finite standard JSON"):
        store.create_experiment("nested-key", {"metadata": {1: "not a JSON object key"}})


def test_updates_use_compare_and_swap_and_cannot_change_status(tmp_path):
    store = ExperimentStore(tmp_path / "experiments.sqlite3")
    store.create_experiment("exp")
    trial = store.create_trial("exp", "trial")
    updated = store.update_trial("exp", "trial", {"notes": "first"}, expected_version=trial["version"])
    with pytest.raises(ExperimentConcurrencyError):
        store.update_trial("exp", "trial", {"notes": "stale"}, expected_version=trial["version"])
    with pytest.raises(ValueError, match="canonical"):
        store.update_trial("exp", "trial", {"status": "completed"})
    assert store.get_experiment("exp")["status"] == "created"
    assert updated["status"] == "pending"


def test_reconcile_marks_only_proven_stale_worker_and_is_idempotent(tmp_path, monkeypatch):
    store = ExperimentStore(tmp_path / "experiments.sqlite3")
    store.create_experiment("exp")
    store.create_trial("exp", "stale", {"process_identity": {"pid": 101, "start_identity": "old"}})
    store.transition_trial("exp", "stale", "running")
    store.create_trial("exp", "unknown", {"process_identity": {"pid": 202}})
    store.transition_trial("exp", "unknown", "running")

    monkeypatch.setattr(
        experiment_store,
        "_process_identity_is_stale",
        lambda identity: (identity.get("pid") == 101, "pid_start_identity_mismatch" if identity.get("pid") == 101 else None),
    )
    result = store.reconcile_stale_workers()
    assert result["count"] == 1
    reconciled = result["trials"][0]
    assert reconciled["id"] == "stale"
    assert reconciled["status"] == "running"
    assert reconciled["resume_required"] is True
    assert reconciled["process_identity"] is None
    assert reconciled["last_process_identity"]["pid"] == 101
    assert reconciled["worker_reconciliation"]["reason"] == "pid_start_identity_mismatch"
    assert store.reconcile_stale_workers()["count"] == 0
    assert store.get_experiment("exp") is not None
    trials = store.list_trials("exp", resumable_only=True)
    assert {trial["id"] for trial in trials} == {"stale", "unknown"}
    assert next(trial for trial in trials if trial["id"] == "unknown").get("resume_required") is not True


def test_checkpoint_lineage_must_reference_an_existing_trial(tmp_path):
    store = ExperimentStore(tmp_path / "experiments.sqlite3")
    store.create_experiment("exp")
    with pytest.raises(ValueError, match="does not exist"):
        store.create_trial("exp", "child", {"checkpoint_parent_id": "missing"})
    store.create_trial("exp", "parent")
    with pytest.raises(ValueError, match="own checkpoint parent"):
        store.create_trial("exp", "self", {"checkpoint_parent_id": "self"})


def test_schema_migration_and_future_version_rejection(tmp_path):
    database = tmp_path / "fresh.sqlite3"
    store = ExperimentStore(database)
    assert store.get_experiment("missing") is None
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1

    future = tmp_path / "future.sqlite3"
    with sqlite3.connect(future) as connection:
        connection.execute("PRAGMA user_version = 999")
    with pytest.raises(ExperimentStoreVersionError):
        ExperimentStore(future)


def test_store_rejects_database_symlink(tmp_path):
    actual = tmp_path / "actual.sqlite3"
    ExperimentStore(actual)
    link = tmp_path / "linked.sqlite3"
    link.symlink_to(actual)
    with pytest.raises(ValueError, match="symbolic link"):
        ExperimentStore(link)
