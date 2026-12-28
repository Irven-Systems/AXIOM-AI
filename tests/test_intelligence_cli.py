from __future__ import annotations

import json

from typer.testing import CliRunner

from kriya.cli.main import app


def _workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "models" / "tiny-tokenizer").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models" / "tiny-tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")


def test_split_manifest_cli_emits_versioned_privacy_safe_json(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    (tmp_path / "data" / "rows.jsonl").write_text(
        "\n".join(json.dumps({"text": f"secret-{i}", "group": str(i)}) for i in range(10)) + "\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, [
        "--no-banner", "intelligence", "split-manifest",
        "--path", "data/rows.jsonl", "--seed", "7", "--group-field", "group",
    ])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["schema_version"] == 1
    assert payload["manifest"]["row_count"] == 10
    assert "secret-" not in result.output


def test_adapter_and_measured_trial_cli_commands_require_versioned_json(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    target_path = tmp_path / "data" / "targets.json"
    target_path.write_text(json.dumps({
        "schema_version": 1,
        "targets": [{"name": "q_proj", "in_features": 64, "out_features": 64}],
        "remaining_memory_bytes": 1_000_000,
        "preferred_rank": 8,
    }), encoding="utf-8")
    allocation = CliRunner().invoke(app, [
        "--no-banner", "intelligence", "adapter-plan", "--input-json", "data/targets.json",
    ])
    assert allocation.exit_code == 0, allocation.output
    assert json.loads(allocation.output)["plan"]["selected_rank"] == 8

    trials = tmp_path / "data" / "trials.json"
    trials.write_text(json.dumps({
        "schema_version": 1,
        "priority": "quality",
        "trials": [
            {"config": {"rank": 4}, "metrics": {"quality_score": 0.6}},
            {"config": {"rank": 8}, "metrics": {"quality_score": 0.8}},
        ],
    }), encoding="utf-8")
    ranked = CliRunner().invoke(app, [
        "--no-banner", "intelligence", "rank-trials", "--input-json", "data/trials.json",
    ])
    assert ranked.exit_code == 0, ranked.output
    payload = json.loads(ranked.output)
    assert payload["ranking"]["selected"]["config"] == {"rank": 8}
    assert payload["scope"]["new_benchmark_runs"] == 0

    paired = tmp_path / "data" / "paired.json"
    paired.write_text(json.dumps({
        "schema_version": 1,
        "metric": "quality",
        "replicates": 100,
        "baseline": [{"row_id": "a", "score": 0.2}, {"row_id": "b", "score": 0.3}],
        "candidate": [{"row_id": "a", "score": 0.5}, {"row_id": "b", "score": 0.6}],
    }), encoding="utf-8")
    comparison = CliRunner().invoke(app, [
        "--no-banner", "intelligence", "compare-scores", "--input-json", "data/paired.json",
    ])
    assert comparison.exit_code == 0, comparison.output
    assert json.loads(comparison.output)["comparison"]["effect"]["direction"] == "improved"


def test_tokenize_cli_uses_selected_local_tokenizer_and_writes_token_only_copy(tmp_path, monkeypatch):
    from kriya.api import intelligence

    class FakeTokenizer:
        def encode(self, text, *, add_special_tokens=True):
            return [len(text), 3] if add_special_tokens else [len(text)]

    monkeypatch.setattr(intelligence, "_load_local_tokenizer", lambda _path: FakeTokenizer())
    _workspace(tmp_path, monkeypatch)
    (tmp_path / "data" / "raw.jsonl").write_text('{"text":"hello"}\n', encoding="utf-8")

    result = CliRunner().invoke(app, [
        "--no-banner", "intelligence", "tokenize",
        "--source", "data/raw.jsonl",
        "--tokenizer", "models/tiny-tokenizer",
        "--output", "data/prepared.jsonl",
    ])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["manifest"]["prepared_rows"] == 1
    assert payload["scope"]["training_started"] is False
    assert "hello" not in (tmp_path / "data" / "prepared.jsonl").read_text()


def test_rank_trials_cli_ranks_tail_candidate_past_old_default(tmp_path, monkeypatch):
    _workspace(tmp_path, monkeypatch)
    trials = [
        {"config": {"trial": f"{index:02d}"}, "metrics": {"quality_score": 0.2}}
        for index in range(25)
    ]
    trials.append({"config": {"trial": "zz-tail-best"}, "metrics": {"quality_score": 0.99}})
    payload = {"schema_version": 1, "priority": "quality", "trials": trials}
    (tmp_path / "data" / "trials-tail.json").write_text(json.dumps(payload), encoding="utf-8")

    result = CliRunner().invoke(app, [
        "--no-banner", "intelligence", "rank-trials", "--input-json", "data/trials-tail.json",
    ])
    assert result.exit_code == 0, result.output
    ranking = json.loads(result.output)["ranking"]
    assert ranking["candidate_count"] == 26
    assert ranking["selected"]["config"] == {"trial": "zz-tail-best"}
    assert ranking["evaluation_budget"] == 64

    payload["max_evaluations"] = 24
    (tmp_path / "data" / "trials-tail.json").write_text(json.dumps(payload), encoding="utf-8")
    under_budget = CliRunner().invoke(app, [
        "--no-banner", "intelligence", "rank-trials", "--input-json", "data/trials-tail.json",
    ])
    assert under_budget.exit_code != 0


def test_train_run_passes_adaptive_learning_rate_settings(monkeypatch):
    from kriya.cli import fine_tuning

    submitted = {}

    def fake_run(config, on_progress=None):
        submitted.update(config)
        return {"id": "a" * 32, "status": "completed", "result": {"output_dir": "adapter"}, "completed_steps": 2}

    monkeypatch.setattr(fine_tuning, "run_finetuning_inline", fake_run)
    result = CliRunner().invoke(app, [
        "--no-banner", "train", "run",
        "--model-path", "models/base",
        "--dataset", "data/train.jsonl",
        "--output-dir", "outputs/adapter",
        "--learning-rate-policy", "loss_plateau",
        "--learning-rate-factor", "0.6",
        "--learning-rate-patience", "4",
        "--minimum-learning-rate", "0.000005",
        "--learning-rate-improvement-threshold", "0.002",
    ])
    assert result.exit_code == 0, result.output
    assert submitted["learning_rate_policy"] == "loss_plateau"
    assert submitted["learning_rate_factor"] == 0.6
    assert submitted["learning_rate_patience"] == 4
    assert submitted["minimum_learning_rate"] == 0.000005
    assert submitted["learning_rate_improvement_threshold"] == 0.002
