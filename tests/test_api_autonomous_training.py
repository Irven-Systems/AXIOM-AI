from __future__ import annotations

from dataclasses import asdict

import pytest
from fastapi.testclient import TestClient

from kriya.api.server import create_app


def _workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models" / "base").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train.jsonl").write_text('{"text":"local"}\n', encoding="utf-8")
    return tmp_path


def _payload(**overrides):
    payload = {
        "model_path": "models/base",
        "dataset_path": "data/train.jsonl",
        "objective": "balanced",
        "time_budget_seconds": 60,
        "memory_budget_bytes": 1024 * 1024 * 1024,
        "max_steps": 8,
        "max_trials": 4,
        "sequence_length": 64,
    }
    payload.update(overrides)
    return payload


def test_autonomous_experiment_http_create_returns_safe_workspace_scoped_summary(tmp_path, monkeypatch):
    from kriya.api import autonomous_training

    root = _workspace(tmp_path, monkeypatch)
    submitted = {}

    def fake_start(request, *, workspace_root):
        submitted["request"] = request
        submitted["root"] = workspace_root
        return {
            "id": "experiment-1",
            "status": "queued",
            "request": asdict(request),
            "report": {
                "candidate_count": 2,
                "pareto_trial_ids": ["trial-2"],
                "search_decisions": [{
                    "trial_id": "trial-2",
                    "method": "objective_ucb",
                    "objective": "accuracy",
                    "observation_count": 3,
                    "predicted_utility": 0.82,
                    "predicted_uncertainty": 0.05,
                    "warm_start_experiment_ids": ["private-experiment"],
                }],
                "selected_trial_id": "trial-2",
                "selected_config": {"lora_rank": 8, "learning_rate": 0.0003, "raw_dataset_value": "secret"},
                "selected_validation_metrics": {"quality_score": 0.81, "private_text": "secret"},
                "adapter": {
                    "path": str(root / "outputs" / "adapter"),
                    "sha256": {"adapter_model.safetensors": "a" * 64, "private": "secret"},
                },
                "resource_budget": {
                    "time_budget_seconds": 60,
                    "elapsed_seconds": 12.5,
                    "measured_training_seconds": 9.0,
                    "search_and_evaluation_overhead_seconds": 3.5,
                    "memory_budget_bytes": 1024,
                    "estimated_memory": {"kind": "uncalibrated_estimate", "estimated_peak_bytes": 500},
                    "private_path": str(root),
                },
                "compute_admission": {
                    "mode": "durable_local_lease",
                    "admitted": True,
                    "trainer_backend": "cuda",
                    "device_id": "cuda:0",
                    "measurement_source": "torch.cuda.device_properties+mem_get_info",
                    "measurement_scope": "device-wide",
                    "capacity_bytes": 2_000_000_000,
                    "free_bytes_at_preflight": 1_800_000_000,
                    "reservation_bytes": 500_000_000,
                    "lease_ttl_seconds": 60,
                    "secret_token": "private-secret",
                    "training": {"admitted": True, "device_id": "cuda:0", "reservation_bytes": 500_000_000, "waited_ms": 1},
                },
                "private_report": "must not be returned",
                "trial_records": [{
                    "id": "trial-2",
                    "status": "running",
                    "promotion_reason": "measured Pareto candidate ranked within promotion slots and projected cost fits budget",
                    "config": {"lora_rank": 8, "learning_rate": 0.0003, "private": "secret"},
                    "selection": {
                        "method": "objective_ucb",
                        "objective": "accuracy",
                        "observation_count": 3,
                        "predicted_utility": 0.82,
                        "predicted_uncertainty": 0.05,
                        "warm_start_experiment_ids": ["private-experiment"],
                    },
                    "metrics": {"quality_score": 0.81, "private_text": "secret"},
                    "adapter_path": str(root / "outputs" / "adapter"),
                    "training_result": {"training_measurements": {"memory": {
                        "device": "cuda:0",
                        "peak_allocated_bytes": 123456,
                        "source": "torch.cuda allocator high-water marks",
                        "private_path": str(root),
                    }}},
                    "stage_records": [{
                        "fidelity_steps": 2,
                        "resumed": True,
                        "validation_metrics": {"quality_score": 0.81, "secret": "hidden"},
                        "checkpoint": {
                            "completed_steps": 2,
                            "device": "cuda:0",
                            "continued_from_existing": True,
                            "state_sha256": "b" * 64,
                            "private_path": str(root),
                        },
                        "compute_admission": {
                            "training": {"admitted": True, "device_id": "cuda:0", "reservation_bytes": 500_000_000},
                        },
                    }],
                }],
            },
        }

    monkeypatch.setattr(autonomous_training.autonomous_core, "start_autonomous_experiment", fake_start, raising=False)
    response = TestClient(create_app()).post("/api/autonomous-experiments", json=_payload())

    assert response.status_code == 202
    body = response.json()["experiment"]
    assert body["id"] == "experiment-1"
    assert body["status"] == "queued"
    assert body["request"]["model_path"] == "models/base"
    assert body["artifact_path"] == "outputs/adapter"
    assert body["selected_config"] == {"lora_rank": 8, "learning_rate": 0.0003}
    assert body["selected_validation_metrics"] == {"quality_score": 0.81}
    assert body["trials"][0]["artifact_path"] == "outputs/adapter"
    assert body["trials"][0]["is_pareto"] is True
    assert body["search_decisions"][0] == {
        "trial_id": "trial-2",
        "method": "objective_ucb",
        "objective": "accuracy",
        "observation_count": 3,
        "predicted_utility": 0.82,
        "predicted_uncertainty": 0.05,
    }
    assert body["trials"][0]["search_selection"]["method"] == "objective_ucb"
    assert body["trials"][0]["decision_reason"] == "measured Pareto candidate ranked within promotion slots and projected cost fits budget"
    assert body["resource_budget"]["elapsed_seconds"] == 12.5
    assert body["compute_admission"]["mode"] == "durable_local_lease"
    assert body["compute_admission"]["reservation_bytes"] == 500_000_000
    assert body["compute_admission"]["stages"]["training"]["admitted"] is True
    assert body["resource_budget"]["memory_estimate"] == {"kind": "uncalibrated_estimate", "estimated_peak_bytes": 500}
    assert body["artifact_sha256"] == {"adapter_model.safetensors": "a" * 64}
    assert body["trials"][0]["memory_measurement"]["peak_allocated_bytes"] == 123456
    assert body["trials"][0]["stages"][0]["checkpoint"]["completed_steps"] == 2
    assert body["trials"][0]["stages"][0]["compute_admission"]["training"]["device_id"] == "cuda:0"
    assert "private_path" not in response.text
    assert "private" not in response.text
    assert "private-secret" not in response.text
    assert "private-experiment" not in response.text
    assert str(root) not in response.text
    assert submitted["root"] == root
    assert submitted["request"].objective == "balanced"
    assert submitted["request"].max_trials == 4


def test_autonomous_experiment_http_routes_share_core_status_cancel_resume_helpers(tmp_path, monkeypatch):
    from kriya.api import autonomous_training

    root = _workspace(tmp_path, monkeypatch)
    calls = []

    def helper(name, status):
        def run(experiment_id, *, workspace_root):
            calls.append((name, experiment_id, workspace_root))
            return {"id": experiment_id, "status": status, "objective": "quality"}
        return run

    monkeypatch.setattr(autonomous_training.autonomous_core, "get_autonomous_experiment", helper("status", "running"), raising=False)
    monkeypatch.setattr(autonomous_training.autonomous_core, "cancel_autonomous_experiment", helper("cancel", "paused"), raising=False)
    monkeypatch.setattr(autonomous_training.autonomous_core, "resume_autonomous_experiment", helper("resume", "queued"), raising=False)
    client = TestClient(create_app())
    experiment_id = "experiment-2"

    assert client.get(f"/api/autonomous-experiments/{experiment_id}").json()["experiment"]["status"] == "running"
    assert client.post(f"/api/autonomous-experiments/{experiment_id}/cancel").json()["experiment"]["status"] == "paused"
    assert client.post(f"/api/autonomous-experiments/{experiment_id}/resume").json()["experiment"]["status"] == "queued"
    assert calls == [("status", experiment_id, root), ("cancel", experiment_id, root), ("resume", experiment_id, root)]


def test_autonomous_experiment_http_rejects_unbounded_and_non_relative_inputs(tmp_path, monkeypatch):
    from kriya.api import autonomous_training

    _workspace(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(
        autonomous_training.autonomous_core,
        "start_autonomous_experiment",
        lambda *_args, **_kwargs: calls.append("started"),
        raising=False,
    )
    client = TestClient(create_app())

    too_many_trials = client.post("/api/autonomous-experiments", json=_payload(max_trials=13))
    parent_escape = client.post("/api/autonomous-experiments", json=_payload(model_path="../outside"))
    absolute_path = client.post("/api/autonomous-experiments", json=_payload(dataset_path="/tmp/train.jsonl"))
    assert too_many_trials.status_code == 422
    assert parent_escape.status_code == 422
    assert absolute_path.status_code == 422
    assert "../outside" not in parent_escape.text
    assert "/tmp/train.jsonl" not in absolute_path.text
    assert calls == []


def test_autonomous_experiment_http_rejects_symlinked_workspace_inputs(tmp_path, monkeypatch):
    from kriya.api import autonomous_training

    _workspace(tmp_path, monkeypatch)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.jsonl"
    outside.write_text('{"text":"outside"}\n', encoding="utf-8")
    (tmp_path / "data" / "linked.jsonl").symlink_to(outside)
    called = []
    monkeypatch.setattr(
        autonomous_training.autonomous_core,
        "start_autonomous_experiment",
        lambda *_args, **_kwargs: called.append(True),
        raising=False,
    )

    response = TestClient(create_app()).post(
        "/api/autonomous-experiments",
        json=_payload(dataset_path="data/linked.jsonl"),
    )
    assert response.status_code == 422
    assert called == []


def test_autonomous_experiment_http_status_is_workspace_scoped_and_not_found_is_404(tmp_path, monkeypatch):
    from kriya.api import autonomous_training

    root = _workspace(tmp_path, monkeypatch)
    calls = []

    def fake_get(experiment_id, *, workspace_root):
        calls.append((experiment_id, workspace_root))
        return None

    monkeypatch.setattr(autonomous_training.autonomous_core, "get_autonomous_experiment", fake_get, raising=False)
    response = TestClient(create_app()).get("/api/autonomous-experiments/missing")

    assert response.status_code == 404
    assert calls == [("missing", root)]


def test_autonomous_experiment_http_resume_missing_id_is_not_found(tmp_path, monkeypatch):
    from kriya.api import autonomous_training

    _workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(
        autonomous_training.autonomous_core,
        "resume_autonomous_experiment",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyError("missing")),
        raising=False,
    )
    response = TestClient(create_app()).post("/api/autonomous-experiments/missing/resume")
    assert response.status_code == 404


@pytest.mark.parametrize("experiment_id", ["a" * 65, "bad:id", "bad.id"])
def test_autonomous_experiment_http_matches_core_id_contract(tmp_path, monkeypatch, experiment_id):
    _workspace(tmp_path, monkeypatch)
    response = TestClient(create_app()).post(
        "/api/autonomous-experiments",
        json=_payload(experiment_id=experiment_id),
    )
    assert response.status_code == 422
