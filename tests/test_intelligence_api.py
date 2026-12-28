from __future__ import annotations

import json

from fastapi.testclient import TestClient

from kriya.api.server import create_app


def _workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "models" / "tiny-tokenizer").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models" / "tiny-tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    return TestClient(create_app())


def test_split_manifest_endpoint_is_versioned_bounded_and_does_not_return_values(tmp_path, monkeypatch):
    client = _workspace(tmp_path, monkeypatch)
    (tmp_path / "data" / "rows.jsonl").write_text(
        "\n".join(json.dumps({"text": f"private-{index}", "group": str(index)}) for index in range(10)) + "\n",
        encoding="utf-8",
    )

    response = client.post("/api/intelligence/dataset/splits", json={
        "schema_version": 1,
        "path": "data/rows.jsonl",
        "seed": 17,
        "group_field": "group",
        "max_rows": 20,
    })

    assert response.status_code == 200
    payload = response.json()
    assert payload["schema_version"] == 1
    assert payload["manifest"]["row_count"] == 10
    assert payload["scope"]["files_written"] is False
    assert "private-" not in response.text
    assert not (tmp_path / "data" / "rows.split.json").exists()


def test_split_manifest_rejects_bad_schema_and_path_escape(tmp_path, monkeypatch):
    client = _workspace(tmp_path, monkeypatch)
    missing_version = client.post("/api/intelligence/dataset/splits", json={"path": "data/x.jsonl"})
    assert missing_version.status_code == 422
    boolean_version = client.post("/api/intelligence/dataset/splits", json={
        "schema_version": True,
        "path": "data/x.jsonl",
    })
    assert boolean_version.status_code == 422

    escaped = client.post("/api/intelligence/dataset/splits", json={
        "schema_version": 1,
        "path": "../outside.jsonl",
    })
    assert escaped.status_code == 422


def test_adapter_allocation_and_paired_score_routes_return_versioned_plans(tmp_path, monkeypatch):
    client = _workspace(tmp_path, monkeypatch)
    allocation = client.post("/api/intelligence/adapters/allocate", json={
        "schema_version": 1,
        "targets": [{"name": "q_proj", "in_features": 64, "out_features": 64, "copies": 2}],
        "remaining_memory_bytes": 1_000_000,
        "preferred_rank": 8,
    })
    assert allocation.status_code == 200
    assert allocation.json()["plan"]["status"] == "ready"
    assert allocation.json()["plan"]["selected_rank"] == 8

    scores = client.post("/api/intelligence/evaluation/paired-scores", json={
        "schema_version": 1,
        "baseline": [{"row_id": "a", "score": 0.2}, {"row_id": "b", "score": 0.3}],
        "candidate": [{"row_id": "a", "score": 0.5}, {"row_id": "b", "score": 0.6}],
        "metric": "quality",
        "replicates": 100,
    })
    assert scores.status_code == 200
    comparison = scores.json()["comparison"]
    assert comparison["row_count"] == 2
    assert comparison["effect"]["direction"] == "improved"

    bad_ratio = client.post("/api/intelligence/dataset/splits", json={
        "schema_version": 1,
        "path": "data/rows.jsonl",
        "ratios": {"train": True, "validation": 0.0, "test": 0.0},
    })
    bad_safety = client.post("/api/intelligence/adapters/allocate", json={
        "schema_version": 1,
        "targets": [{"name": "q_proj", "in_features": 64, "out_features": 64}],
        "safety_factor": True,
    })
    huge_budget = client.post("/api/intelligence/adapters/allocate", json={
        "schema_version": 1,
        "targets": [{"name": "q_proj", "in_features": 64, "out_features": 64}],
        "remaining_memory_bytes": 2**63,
    })
    bad_score = client.post("/api/intelligence/evaluation/paired-scores", json={
        "schema_version": 1,
        "baseline": [{"row_id": "a", "score": True}, {"row_id": "b", "score": 0.3}],
        "candidate": [{"row_id": "a", "score": 0.4}, {"row_id": "b", "score": 0.5}],
        "metric": "quality",
        "replicates": 100,
    })
    assert bad_ratio.status_code == 422
    assert bad_safety.status_code == 422
    assert huge_budget.status_code == 422
    assert bad_score.status_code == 422


def test_rank_measured_trials_uses_only_supplied_metrics(tmp_path, monkeypatch):
    client = _workspace(tmp_path, monkeypatch)
    response = client.post("/api/intelligence/optimizer/rank-measured-trials", json={
        "schema_version": 1,
        "priority": "quality",
        "trials": [
            {"config": {"rank": 4}, "metrics": {"quality_score": 0.72}},
            {"config": {"rank": 8}, "metrics": {"quality_score": 0.81}},
        ],
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["ranking"]["selected"]["config"] == {"rank": 8}
    assert payload["scope"] == {
        "measurements_supplied_by_caller": True,
        "new_benchmark_runs": 0,
        "training_started": False,
        "inference_started": False,
    }

    rejected = client.post("/api/intelligence/optimizer/rank-measured-trials", json={
        "schema_version": 1,
        "trials": [{"config": {"rank": 4}, "metrics": {"quality_score": 0.7, "made_up": 9}}],
    })
    assert rejected.status_code == 422


def test_rank_measured_trials_ranks_all_inputs_beyond_old_default_and_applies_constraints(tmp_path, monkeypatch):
    client = _workspace(tmp_path, monkeypatch)
    trials = [
        {"config": {"trial": f"{index:02d}"}, "metrics": {"quality_score": 0.25}}
        for index in range(25)
    ]
    trials.append({"config": {"trial": "zz-tail-best"}, "metrics": {"quality_score": 0.95}})

    response = client.post("/api/intelligence/optimizer/rank-measured-trials", json={
        "schema_version": 1,
        "priority": "quality",
        "min_quality_score": 0.5,
        "trials": trials,
    })

    assert response.status_code == 200
    ranking = response.json()["ranking"]
    assert ranking["candidate_count"] == 26
    assert len(ranking["evaluations"]) == 26
    assert ranking["selected"]["config"] == {"trial": "zz-tail-best"}
    assert ranking["selected"]["feasible"] is True
    assert ranking["evaluation_budget"] == 64
    assert sum(not row["feasible"] for row in ranking["evaluations"]) == 25

    insufficient_budget = client.post("/api/intelligence/optimizer/rank-measured-trials", json={
        "schema_version": 1,
        "max_evaluations": 24,
        "trials": trials,
    })
    assert insufficient_budget.status_code == 422


def test_tokenize_endpoint_loads_local_tokenizer_and_publishes_new_output(tmp_path, monkeypatch):
    from kriya.api import intelligence

    class FakeTokenizer:
        def encode(self, text, *, add_special_tokens=True):
            return [len(text), 2] if add_special_tokens else [len(text)]

    monkeypatch.setattr(intelligence, "_load_local_tokenizer", lambda _path: FakeTokenizer())
    client = _workspace(tmp_path, monkeypatch)
    source = tmp_path / "data" / "raw.jsonl"
    source.write_text('{"text":"one"}\n{"text":"two"}\n', encoding="utf-8")

    response = client.post("/api/intelligence/dataset/tokenize", json={
        "schema_version": 1,
        "source_path": "data/raw.jsonl",
        "tokenizer_path": "models/tiny-tokenizer",
        "output_path": "data/tokenized.jsonl",
        "max_sequence_length": 8,
    })
    assert response.status_code == 201
    payload = response.json()
    assert payload["scope"]["training_started"] is False
    assert payload["manifest"]["prepared_rows"] == 2
    output_rows = [json.loads(line) for line in (tmp_path / "data" / "tokenized.jsonl").read_text().splitlines()]
    assert output_rows[0] == {"attention_mask": [1, 1], "input_ids": [3, 2], "labels": [3, 2], "source_row": 0}
    assert "one" not in (tmp_path / "data" / "tokenized.jsonl").read_text()

    duplicate = client.post("/api/intelligence/dataset/tokenize", json={
        "schema_version": 1,
        "source_path": "data/raw.jsonl",
        "tokenizer_path": "models/tiny-tokenizer",
        "output_path": "data/tokenized.jsonl",
    })
    assert duplicate.status_code == 422


def test_tokenize_rejects_traversal_and_tokenizer_symlink(tmp_path, monkeypatch):
    from kriya.api import intelligence

    monkeypatch.setattr(intelligence, "_load_local_tokenizer", lambda _path: object())
    client = _workspace(tmp_path, monkeypatch)
    (tmp_path / "data" / "raw.jsonl").write_text('{"text":"hello"}\n', encoding="utf-8")
    outside = tmp_path / "outside-tokenizer"
    outside.mkdir(exist_ok=True)
    (outside / "tokenizer.json").write_text("{}", encoding="utf-8")
    try:
        (tmp_path / "models" / "outside-link").symlink_to(outside, target_is_directory=True)
    except OSError:
        return

    base = {
        "schema_version": 1,
        "source_path": "data/raw.jsonl",
        "output_path": "data/prepared.jsonl",
    }
    traversal = client.post("/api/intelligence/dataset/tokenize", json={
        **base,
        "tokenizer_path": "models/../data/raw.jsonl",
    })
    assert traversal.status_code == 422
    linked = client.post("/api/intelligence/dataset/tokenize", json={
        **base,
        "tokenizer_path": "models/outside-link",
    })
    assert linked.status_code == 422


def test_intelligence_post_routes_use_read_scope_except_tokenize():
    from kriya.api.server import _required_api_scope

    assert _required_api_scope("POST", "/api/intelligence/dataset/splits") == "read"
    assert _required_api_scope("POST", "/api/intelligence/adapters/allocate") == "read"
    assert _required_api_scope("POST", "/api/intelligence/evaluation/paired-scores") == "read"
    assert _required_api_scope("POST", "/api/intelligence/optimizer/rank-measured-trials") == "read"
    assert _required_api_scope("POST", "/api/intelligence/dataset/tokenize") == "write"


def test_fine_tuning_start_preserves_adaptive_learning_rate_settings(monkeypatch):
    from kriya.api import fine_tuning

    submitted = {}
    monkeypatch.setattr(fine_tuning, "start_finetuning_job", lambda config: submitted.update(config) or {"id": "a" * 32, "status": "queued"})
    response = TestClient(create_app()).post("/api/fine-tuning/jobs", json={
        "model_path": "/models/base",
        "dataset_path": "/data/train.jsonl",
        "output_dir": "/runs/adapter",
        "learning_rate": 0.0001,
        "learning_rate_policy": "loss_plateau",
        "learning_rate_factor": 0.6,
        "learning_rate_patience": 4,
        "minimum_learning_rate": 0.000005,
        "learning_rate_improvement_threshold": 0.002,
    })
    assert response.status_code == 202
    assert submitted["learning_rate_policy"] == "loss_plateau"
    assert submitted["learning_rate_factor"] == 0.6
    assert submitted["learning_rate_patience"] == 4
    assert submitted["minimum_learning_rate"] == 0.000005
    assert submitted["learning_rate_improvement_threshold"] == 0.002

    bad_bool = TestClient(create_app()).post("/api/fine-tuning/jobs", json={
        "model_path": "/models/base",
        "dataset_path": "/data/train.jsonl",
        "output_dir": "/runs/adapter",
        "max_steps": True,
        "learning_rate": True,
    })
    assert bad_bool.status_code == 422
