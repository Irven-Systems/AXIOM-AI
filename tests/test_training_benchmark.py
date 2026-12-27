from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from kriya.evaluation.training_benchmark import (
    TrainingBenchmarkRequest,
    _random_candidates,
    run_training_benchmark,
)


def _request(**overrides):
    values = {
        "model_path": "models/tiny",
        "dataset_path": "data/train.jsonl",
        "time_budget_seconds": 60,
        "max_steps": 2,
        "sequence_length": 32,
        "random_trials": 2,
        "methods": ("fixed_rank", "manual_peft", "random_search", "kriya_auto", "unsloth", "adalora"),
        "benchmark_id": "bench-test",
    }
    values.update(overrides)
    return TrainingBenchmarkRequest(**values)


def test_random_search_candidates_are_seeded_unique_and_bounded():
    first = _random_candidates(17, 8)
    second = _random_candidates(17, 8)
    assert first == second
    assert len(first) == 8
    assert len({(row["lora_rank"], row["learning_rate"]) for row in first}) == len(first)
    assert all(row["lora_rank"] in {4, 8, 16, 32} for row in first)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_steps", 0),
        ("sequence_length", 31),
        ("random_trials", 13),
        ("manual_learning_rate", float("nan")),
        ("methods", ("fixed_rank", "fixed_rank")),
        ("dataset_path", "../outside.jsonl"),
    ],
)
def test_request_rejects_invalid_bounds_or_paths(field, value):
    from kriya.evaluation.training_benchmark import _validate_request

    with pytest.raises(ValueError):
        _validate_request(_request(**{field: value}))


def test_run_benchmark_uses_actual_runner_contract_and_persists_hashed_results(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "models" / "tiny").mkdir(parents=True)
    (workspace / "models" / "tiny" / "config.json").write_text(
        json.dumps({
            "model_type": "gpt2",
            "architectures": ["GPT2LMHeadModel"],
            "hidden_size": 8,
            "n_embd": 8,
            "n_layer": 1,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "n_head": 2,
            "vocab_size": 64,
            "n_vocab": 64,
            "n_positions": 32,
        }),
        encoding="utf-8",
    )
    data_dir = workspace / "data"
    data_dir.mkdir()
    dataset = data_dir / "train.jsonl"
    dataset.write_text(
        "\n".join(json.dumps({"text": f"sample row number {index} with words"}) for index in range(20)) + "\n",
        encoding="utf-8",
    )
    evaluator_calls: list[str] = []
    training_calls: list[dict] = []

    def fake_training(config, deadline):
        output = Path(config["output_dir"])
        output.mkdir()
        (output / "adapter_model.safetensors").write_bytes(b"test adapter")
        training_calls.append(config)
        return {
            "id": f"job-{len(training_calls)}",
            "status": "completed",
            "result": {
                "output_dir": str(output),
                "adapter_finalized": True,
                "device": "cpu",
                "training_measurements": {
                    "elapsed_seconds": 1.0,
                    "tokens_processed": 100,
                    "tokens_per_second": 100.0,
                    "memory": {
                        "peak_allocated_bytes": None,
                        "peak_reserved_bytes": None,
                        "process_peak_rss_bytes": 1024,
                        "source": "resource.getrusage process peak RSS; not device memory",
                    },
                },
            },
        }

    def fake_evaluator(_model, _adapter, path, **_kwargs):
        evaluator_calls.append(Path(path).name)
        return {"quality_score": 0.7 if Path(path).name == "validation.jsonl" else 0.6}

    def fake_autonomous(*, workspace_root, store):
        assert workspace_root == workspace.resolve()
        assert store is None
        output = workspace / ".kriya" / "training-benchmarks" / "bench-test" / "adapters" / "kriya-auto"
        output.mkdir(parents=True)
        (output / "adapter_model.safetensors").write_bytes(b"kriya adapter")
        return {
            "experiment_id": "benchmark-bench-test",
            "status": "completed",
            "objective": "accuracy",
            "selected_trial_id": "trial-1",
            "selected_config": {"lora_rank": 8, "learning_rate": 0.0001},
            "selected_validation_metrics": {"quality_score": 0.8},
            "held_out_test_metrics": {"quality_score": 0.65},
            "candidate_count": 2,
            "pareto_trial_ids": ["trial-1"],
            "resource_budget": {
                "elapsed_seconds": 5.0,
                "measured_training_seconds": 3.0,
                "search_and_evaluation_overhead_seconds": 2.0,
            },
            "backend": "cpu",
            "adapter": {"path": str(output), "sha256": {"adapter_model.safetensors": "a" * 64}},
            "trial_records": [{
                "id": "trial-1",
                "finalization_result": {
                    "training_measurements": {"elapsed_seconds": 0.0, "tokens_per_second": 10.0, "memory": {"source": "cpu process RSS"}},
                },
            }],
        }

    report = run_training_benchmark(
        _request(),
        workspace_root=workspace,
        evaluator=fake_evaluator,
        peft_runner=fake_training,
        autonomous_runner=fake_autonomous,
    )

    assert report["status"] == "completed"
    assert len(training_calls) == 4  # fixed, manual, and two real random-search candidate invocations
    assert evaluator_calls.count("test.jsonl") == 3  # Kriya reports its own selected test; PEFT tests run once per selected method
    assert all(call["max_steps"] == 2 and call["sequence_length"] == 32 for call in training_calls)
    methods = {row["method"]: row for row in report["methods"]}
    assert methods["fixed_rank"]["quality_score"] == 0.6
    assert methods["manual_peft"]["quality_score"] == 0.6
    assert methods["random_search"]["quality_score"] == 0.6
    assert methods["kriya_auto"]["quality_score"] == 0.65
    assert methods["unsloth"]["status"] == "unsupported"
    assert methods["adalora"]["status"] == "unsupported"
    raw_path = workspace / report["raw_results_path"]
    raw_text = raw_path.read_text(encoding="utf-8")
    assert hashlib.sha256(raw_text.encode("utf-8")).hexdigest() == report["raw_results"]["sha256"]
    raw = json.loads(raw_text)
    random_rows = [row for row in raw["runs"] if row.get("method") == "random_search"]
    assert len(random_rows) == 2
    fixed_row = next(row for row in raw["runs"] if row.get("method") == "fixed_rank")
    assert fixed_row["memory_prediction"]["calibration_status"].startswith("unavailable:")
    assert fixed_row["memory_observation"]["measurement_source"].startswith("process peak RSS")
    assert sum(
        isinstance(row.get("metrics"), dict)
        and row["metrics"].get("held_out_test") is not None
        for row in random_rows
    ) == 1
    assert report["protocol"]["test_split_used_for_selection"] is False


def test_default_benchmark_id_cannot_overwrite_existing_output(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "models" / "tiny").mkdir(parents=True)
    (workspace / "models" / "tiny" / "config.json").write_text("{}", encoding="utf-8")
    (workspace / "data").mkdir()
    (workspace / "data" / "train.jsonl").write_text('{"text":"one"}\n', encoding="utf-8")
    (workspace / ".kriya" / "training-benchmarks" / "bench-test").mkdir(parents=True)
    with pytest.raises(ValueError, match="already has local output"):
        run_training_benchmark(_request(methods=("fixed_rank",)), workspace_root=workspace)


def test_memory_budget_rejects_infeasible_baseline_before_worker_start(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "models" / "large").mkdir(parents=True)
    (workspace / "models" / "large" / "config.json").write_text(
        json.dumps({
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 8192,
            "num_hidden_layers": 64,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "vocab_size": 50000,
            "intermediate_size": 22000,
        }),
        encoding="utf-8",
    )
    (workspace / "data").mkdir()
    (workspace / "data" / "train.jsonl").write_text(
        "\n".join(json.dumps({"text": f"unique training sample {index} words"}) for index in range(20)) + "\n",
        encoding="utf-8",
    )
    runner_calls = []

    report = run_training_benchmark(
        _request(
            model_path="models/large",
            methods=("fixed_rank",),
            memory_budget_bytes=256 * 1024 * 1024,
            benchmark_id="memory-test",
        ),
        workspace_root=workspace,
        peft_runner=lambda config, _deadline: runner_calls.append(config),
        evaluator=lambda *_args, **_kwargs: {"quality_score": 0.5},
    )

    assert runner_calls == []
    raw = json.loads((workspace / report["raw_results_path"]).read_text(encoding="utf-8"))
    assert raw["runs"][0]["status"] == "infeasible_memory"
    assert raw["runs"][0]["memory_prediction"]["conservative_upper_bound_bytes"] > 256 * 1024 * 1024
