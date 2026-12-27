from __future__ import annotations

import json

import pytest

from kriya.mcp import server as mcp_server


class _AllowTools:
    def require(self, _name, *, arguments=None):
        return None


def _workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "models" / "tiny-tokenizer").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models" / "tiny-tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(mcp_server, "ToolPermissionStore", _AllowTools)


def test_mcp_split_manifest_and_ranked_trial_tools_are_versioned_and_non_executing(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    (tmp_path / "data" / "rows.jsonl").write_text(
        "\n".join(json.dumps({"text": f"private-{i}", "group": str(i)}) for i in range(8)) + "\n",
        encoding="utf-8",
    )
    split = mcp_server.kriya_dataset_split_manifest(
        path="data/rows.jsonl",
        schema_version=1,
        seed=7,
        group_field="group",
        max_rows=20,
    )
    assert split["schema_version"] == 1
    assert split["manifest"]["row_count"] == 8
    assert split["scope"]["files_written"] is False

    ranked = mcp_server.kriya_optimizer_rank_trials(
        schema_version=1,
        priority="quality",
        trials=[
            {"config": {"rank": 4}, "metrics": {"quality_score": 0.7}},
            {"config": {"rank": 8}, "metrics": {"quality_score": 0.8}},
        ],
    )
    assert ranked["ranking"]["selected"]["config"] == {"rank": 8}
    assert ranked["scope"]["new_benchmark_runs"] == 0

    tail_trials = [
        {"config": {"trial": f"{index:02d}"}, "metrics": {"quality_score": 0.2}}
        for index in range(25)
    ]
    tail_trials.append({"config": {"trial": "zz-tail-best"}, "metrics": {"quality_score": 0.99}})
    ranked_all = mcp_server.kriya_optimizer_rank_trials(
        schema_version=1,
        priority="quality",
        trials=tail_trials,
    )
    assert ranked_all["ranking"]["candidate_count"] == 26
    assert ranked_all["ranking"]["selected"]["config"] == {"trial": "zz-tail-best"}
    assert ranked_all["ranking"]["evaluation_budget"] == 64

    with pytest.raises(ValueError, match="max_evaluations"):
        mcp_server.kriya_optimizer_rank_trials(
            schema_version=1,
            trials=tail_trials,
            max_evaluations=24,
        )


def test_mcp_tokenize_and_adapter_allocation_tools_use_local_bounded_data(tmp_path, monkeypatch):
    from kriya.api import intelligence

    class FakeTokenizer:
        def encode(self, text, *, add_special_tokens=True):
            return [len(text), 2] if add_special_tokens else [len(text)]

    _workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(intelligence, "_load_local_tokenizer", lambda _path: FakeTokenizer())
    (tmp_path / "data" / "raw.jsonl").write_text('{"text":"abc"}\n', encoding="utf-8")

    tokenized = mcp_server.kriya_dataset_tokenize(
        source_path="data/raw.jsonl",
        tokenizer_path="models/tiny-tokenizer",
        output_path="data/tokenized.jsonl",
        schema_version=1,
    )
    assert tokenized["manifest"]["prepared_rows"] == 1
    assert tokenized["scope"]["network_accessed"] is False
    assert "abc" not in (tmp_path / "data" / "tokenized.jsonl").read_text()

    allocation = mcp_server.kriya_adapter_allocation_plan(
        schema_version=1,
        targets=[{"name": "q_proj", "in_features": 64, "out_features": 64}],
        remaining_memory_bytes=1_000_000,
        preferred_rank=8,
    )
    assert allocation["plan"]["selected_rank"] == 8


def test_mcp_paired_score_tool_rejects_unequal_row_ids_and_bad_version(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        mcp_server.kriya_paired_score_compare(
            schema_version=1,
            metric="accuracy",
            baseline=[{"row_id": "a", "score": 0.2}, {"row_id": "b", "score": 0.3}],
            candidate=[{"row_id": "a", "score": 0.3}, {"row_id": "c", "score": 0.4}],
            replicates=100,
        )
    with pytest.raises(ValueError):
        mcp_server.kriya_dataset_split_manifest(path="data/rows.jsonl", schema_version=2)


def test_mcp_training_start_preserves_adaptive_learning_rate_settings(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    (tmp_path / "models" / "base").mkdir()
    (tmp_path / "data" / "train.jsonl").write_text('{"text":"train"}\n', encoding="utf-8")
    monkeypatch.setattr(
        mcp_server,
        "resolve_workspace_input",
        lambda raw, root, _label: root / raw,
    )
    monkeypatch.setattr(
        mcp_server,
        "resolve_workspace_output",
        lambda raw, root, **_kwargs: root / raw,
    )
    submitted = {}

    def fake_start(config, workspace_guard=None):
        submitted.update(config)
        return {
            "id": "a" * 32,
            "status": "queued",
            "config": config,
            "completed_steps": 0,
        }

    monkeypatch.setattr(mcp_server, "start_finetuning_job", fake_start)
    result = mcp_server.kriya_training_job_start(
        model_path="models/base",
        dataset_path="data/train.jsonl",
        output_dir="outputs/adapter",
        learning_rate_policy="loss_plateau",
        learning_rate_factor=0.6,
        learning_rate_patience=4,
        minimum_learning_rate=0.000005,
        learning_rate_improvement_threshold=0.002,
    )
    config = result["job"]["config"]
    assert submitted["learning_rate_policy"] == config["learning_rate_policy"] == "loss_plateau"
    assert config["learning_rate_factor"] == 0.6
    assert config["learning_rate_patience"] == 4
    assert config["minimum_learning_rate"] == 0.000005
    assert config["learning_rate_improvement_threshold"] == 0.002
