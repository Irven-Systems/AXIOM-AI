from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from kriya.core import autonomous_training
from kriya.core.autonomous_training import (
    AutonomousTrainingRequest,
    cancel_autonomous_experiment,
    get_autonomous_experiment,
    resume_autonomous_experiment,
    run_autonomous_experiment,
    start_autonomous_experiment,
)
from kriya.core.experiment_store import ExperimentStore


def _request(experiment_id: str) -> AutonomousTrainingRequest:
    return AutonomousTrainingRequest(
        model_path="models/tiny",
        dataset_path="data/train.jsonl",
        output_dir="outputs/adapter",
        time_budget_seconds=180,
        memory_budget_bytes=2 * 1024**3,
        max_steps=2,
        max_trials=2,
        sequence_length=32,
        experiment_id=experiment_id,
    )


def _prepare_workspace(root: Path) -> None:
    model_dir = root / "models" / "tiny"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "gpt2",
        "n_embd": 16,
        "n_layer": 1,
        "n_head": 2,
        "vocab_size": 32,
        "n_positions": 32,
    }), encoding="utf-8")
    dataset_path = root / "data" / "train.jsonl"
    dataset_path.parent.mkdir(parents=True)
    dataset_path.write_text("".join(
        json.dumps({"text": f"unique example number {index} carries token {index}."}) + "\n"
        for index in range(30)
    ), encoding="utf-8")


def _install_fake_engine(monkeypatch, *, interrupt_second_initial: bool = False):
    calls: list[dict[str, object]] = []
    interrupted = False

    monkeypatch.setattr(autonomous_training, "inspect_model", lambda _path: SimpleNamespace(
        has_transformers_weights=True,
        capabilities=["Text generation"],
        transformers_weight_size_bytes=1024,
        architecture="GPT-2",
        model_type="gpt2",
    ))
    monkeypatch.setattr(autonomous_training, "model_tree_fingerprint", lambda _path: "base-model-sha")

    def latest_checkpoint(output_dir: Path):
        checkpoint_root = output_dir / ".kriya-checkpoints"
        checkpoints = sorted(checkpoint_root.glob("step-*")) if checkpoint_root.is_dir() else []
        if not checkpoints:
            raise ValueError("No checkpoint")
        checkpoint = checkpoints[-1]
        return checkpoint, {
            "completed_steps": int(checkpoint.name.rsplit("-", 1)[1]),
            "training": {"device": "cpu"},
            "files": {"adapter": "fake"},
        }

    from kriya.core import fine_tuning_checkpoints

    monkeypatch.setattr(fine_tuning_checkpoints, "latest_checkpoint", latest_checkpoint)

    def fake_worker(config, *, job_home, trial_id, store, experiment_id, deadline, cancel_event):
        nonlocal interrupted
        calls.append({
            "trial_id": trial_id,
            "max_steps": config["max_steps"],
            "output_policy": config["output_policy"],
            "adaptive_recovery": config.get("adaptive_recovery"),
            "rank_pattern": config.get("rank_pattern"),
            "defer_adapter_export": config["defer_adapter_export"],
        })
        output_dir = Path(config["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_root = output_dir / ".kriya-checkpoints"
        checkpoint_root.mkdir(exist_ok=True)
        checkpoint = checkpoint_root / f"step-{config['max_steps']:08d}"
        checkpoint.mkdir(exist_ok=True)
        (checkpoint / "state.json").write_text("{}", encoding="utf-8")
        if config["defer_adapter_export"] is False:
            (output_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (output_dir / "adapter_model.safetensors").write_bytes(b"fake-adapter-weights")
        if interrupt_second_initial and config["output_policy"] == "empty" and len(calls) == 2 and not interrupted:
            interrupted = True
            raise InterruptedError("simulated parent interruption after a verified checkpoint")
        return {
            "last_loss": 0.5,
            "adapter_finalized": config["defer_adapter_export"] is False,
            "training_measurements": {
                "elapsed_seconds": 0.01,
                "tokens_per_second": 20.0,
                "tokens_processed": 8,
                "memory": {
                    "device": "cpu",
                    "peak_allocated_bytes": 1024 * 1024,
                    "process_peak_rss_bytes": 2 * 1024 * 1024,
                    "source": "test worker telemetry",
                },
            },
        }

    monkeypatch.setattr(autonomous_training, "_run_worker_process", fake_worker)
    monkeypatch.setattr(autonomous_training, "evaluate_adapter", lambda *args, **kwargs: {
        "quality_score": 0.5,
        "quality_standard_error": 0.1,
        "scored_tokens": 4,
    })
    monkeypatch.setattr(autonomous_training, "_adapter_reload_check", lambda *_args: {
        "status": "passed", "device": "cpu", "logits_shape": [1, 4, 32],
    })
    return calls


def test_recovery_reuses_completed_trial_loads_verified_manifest_and_resumes_checkpoint(tmp_path, monkeypatch):
    _prepare_workspace(tmp_path)
    calls = _install_fake_engine(monkeypatch, interrupt_second_initial=True)
    store = ExperimentStore(tmp_path / ".kriya" / "experiments.sqlite3")
    request = _request("resume-me")

    with pytest.raises(InterruptedError):
        run_autonomous_experiment(request, workspace_root=tmp_path, store=store)

    paused = store.get_experiment("resume-me")
    assert paused["status"] == "paused"
    assert paused["remaining_budget_seconds"] > 0
    assert paused["split_manifest_sha256"]
    before_resume = store.list_trials("resume-me")
    completed_initial = [
        trial for trial in before_resume
        if any(stage.get("stage_key") == "initial" for stage in trial.get("stage_records", []))
    ]
    interrupted = [trial for trial in before_resume if trial.get("resume_required")]
    assert len(completed_initial) == 1
    assert len(interrupted) == 1

    report = run_autonomous_experiment(request, workspace_root=tmp_path, store=store)
    assert report["status"] == "completed"
    assert report["dataset"]["test_used_for_selection"] is False
    assert report["dataset"]["split_manifest_sha256"] == paused["split_manifest_sha256"]
    initial_calls = [call for call in calls if call["output_policy"] == "empty"]
    assert len(initial_calls) == 2
    resumed_calls = [call for call in calls if call["output_policy"] == "resume"]
    assert resumed_calls
    assert all(call["adaptive_recovery"] is True for call in calls)
    assert all(call["rank_pattern"] is None for call in calls)
    assert len([call for call in calls if call["trial_id"] == completed_initial[0]["id"] and call["max_steps"] == 1]) == 1

    persisted = run_autonomous_experiment(request, workspace_root=tmp_path, store=store)
    assert persisted["adapter"]["sha256"] == report["adapter"]["sha256"]
    assert len(calls) == len(initial_calls) + len(resumed_calls)


def test_async_start_cancel_get_and_resume_share_the_durable_lifecycle(tmp_path, monkeypatch):
    store = ExperimentStore(tmp_path / ".kriya" / "experiments.sqlite3")
    request = _request("async-job")
    started = __import__("threading").Event()
    allow_resume = __import__("threading").Event()
    run_count = 0

    def fake_run(active_request, *, workspace_root, store, _claim_token=None, **_kwargs):
        nonlocal run_count
        run_count += 1
        experiment_id = active_request.experiment_id
        record = store.get_experiment(experiment_id)
        if record["status"] == "created":
            store.transition_experiment(experiment_id, "running", {
                "started_unix": time.time(),
                "remaining_budget_seconds": active_request.time_budget_seconds,
                "budget_deadline_unix": time.time() + active_request.time_budget_seconds,
            })
        started.set()
        if run_count == 1:
            deadline = time.time() + 3
            while time.time() < deadline:
                current = store.get_experiment(experiment_id)
                if current and current.get("pause_requested"):
                    store.transition_experiment(experiment_id, "paused", {
                        "remaining_budget_seconds": 120,
                        "budget_deadline_unix": None,
                        "pause_requested": False,
                    })
                    return
                time.sleep(0.01)
            raise AssertionError("cancel did not reach the background runner")
        if record["status"] == "paused":
            store.transition_experiment(experiment_id, "running", {
                "remaining_budget_seconds": 120,
                "budget_deadline_unix": time.time() + 120,
                "pause_requested": False,
            })
        store.transition_experiment(experiment_id, "completed", {
            "report": {"experiment_id": experiment_id, "status": "completed"},
            "remaining_budget_seconds": 90,
        })
        allow_resume.set()

    monkeypatch.setattr(autonomous_training, "run_autonomous_experiment", fake_run)
    started_record = start_autonomous_experiment(request, workspace_root=tmp_path, store=store)
    assert started_record["id"] == "async-job"
    assert started.wait(timeout=2)
    requested = cancel_autonomous_experiment("async-job", workspace_root=tmp_path, store=store)
    assert requested["pause_requested"] is True

    deadline = time.time() + 3
    while time.time() < deadline:
        current = get_autonomous_experiment("async-job", workspace_root=tmp_path, store=store)
        if current and current["status"] == "paused":
            break
        time.sleep(0.01)
    else:
        pytest.fail("experiment did not pause")
    assert current["remaining_budget_seconds"] == 120

    resumed = resume_autonomous_experiment("async-job", workspace_root=tmp_path, store=store)
    assert resumed["id"] == "async-job"
    assert allow_resume.wait(timeout=2)
    deadline = time.time() + 2
    while time.time() < deadline:
        current = get_autonomous_experiment("async-job", workspace_root=tmp_path, store=store)
        if current and current["status"] == "completed":
            break
        time.sleep(0.01)
    assert current["status"] == "completed"
    assert run_count == 2


def test_resume_refuses_unknown_trial_worker_liveness(tmp_path):
    store = ExperimentStore(tmp_path / ".kriya" / "experiments.sqlite3")
    request = _request("unknown-worker")
    payload = autonomous_training._request_record(request, tmp_path)
    store.create_experiment("unknown-worker", payload)
    store.transition_experiment("unknown-worker", "running", {
        "remaining_budget_seconds": 120,
        "budget_deadline_unix": time.time() + 120,
    })
    store.transition_experiment("unknown-worker", "paused", {
        "remaining_budget_seconds": 120,
        "budget_deadline_unix": None,
    })
    store.create_trial("unknown-worker", "candidate", {
        "process_identity": {"pid": 0, "start_identity": ""},
        "worker_launch_state": "active",
    })
    store.transition_trial("unknown-worker", "candidate", "running")

    with pytest.raises(autonomous_training.AutonomousTrainingError, match="liveness is unknown"):
        resume_autonomous_experiment("unknown-worker", workspace_root=tmp_path, store=store)


def test_same_id_request_match_includes_output_directory(tmp_path):
    original = _request("same-id")
    different_output = replace(original, output_dir="outputs/other-adapter")
    record = autonomous_training._request_record(original, tmp_path)

    assert autonomous_training._request_matches(record, original, tmp_path)
    assert not autonomous_training._request_matches(record, different_output, tmp_path)
