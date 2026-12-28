from __future__ import annotations

import json
from pathlib import Path

import pytest

from kriya.core.autonomous_training import AutonomousTrainingRequest, run_autonomous_experiment


def _tiny_local_gpt2(model_dir: Path, dataset_path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    import torch

    model_dir.mkdir(parents=True)
    vocab = {
        "[PAD]": 0, "[UNK]": 1, "[BOS]": 2, "[EOS]": 3,
        "User": 4, "Assistant": 5, "hello": 6, "world": 7,
        "one": 8, "two": 9, "three": 10, ":": 11, ".": 12,
    }
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    tokenizer.save_pretrained(model_dir)
    torch.manual_seed(7)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=len(vocab), n_positions=32, n_ctx=32, n_embd=16,
        n_layer=1, n_head=2, bos_token_id=2, eos_token_id=3, pad_token_id=0,
        attn_pdrop=0.0, embd_pdrop=0.0, resid_pdrop=0.0,
    ))
    model.save_pretrained(model_dir, safe_serialization=True)
    rows = [
        {"text": f"User: hello world. Assistant: {word} {index}."}
        for index, word in enumerate(("one", "three", "hello", "world", "two") * 4)
    ]
    dataset_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_real_autonomous_training_promotes_persists_exports_and_reloads(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("tokenizers")
    pytest.importorskip("accelerate")

    model_dir = tmp_path / "models" / "tiny-gpt2"
    model_dir.parent.mkdir()
    dataset_path = tmp_path / "data" / "train.jsonl"
    dataset_path.parent.mkdir()
    _tiny_local_gpt2(model_dir, dataset_path)

    request = AutonomousTrainingRequest(
        model_path="models/tiny-gpt2",
        dataset_path="data/train.jsonl",
        output_dir="outputs/autonomous-adapter",
        objective="accuracy",
        time_budget_seconds=180,
        memory_budget_bytes=2 * 1024**3,
        max_steps=2,
        max_trials=2,
        sequence_length=32,
        experiment_id="real-autonomous-e2e",
    )
    report = run_autonomous_experiment(request, workspace_root=tmp_path)

    assert report["status"] == "completed"
    assert report["candidate_count"] == 2
    assert report["selected_trial_id"]
    assert report["adapter"]["reload_check"]["status"] == "passed"
    assert report["adapter"]["reload_check"]["device"] in {"cpu", "mps", "cuda"}
    assert report["adapter"]["sha256"]["adapter_config.json"]
    assert report["held_out_test_metrics"]["scored_tokens"] > 0
    assert report["dataset"]["test_used_for_selection"] is False
    admission = report["compute_admission"]
    assert admission["mode"] == "durable_local_lease"
    assert admission["admitted"] is True
    assert admission["reservation_bytes"] > 0
    assert admission["free_bytes_at_preflight"] >= admission["reservation_bytes"]
    completed = [row for row in report["trial_records"] if row.get("status") == "completed"]
    assert len(completed) == 1
    assert completed[0]["adapter_finalized"] is True
    assert completed[0]["finalization_result"]["resumed_from_step"] == 2
    assert [stage["resumed"] for stage in completed[0]["stage_records"]] == [False, True]
    assert completed[0]["stage_records"][0]["compute_admission"]["training"]["admitted"] is True
    assert completed[0]["stage_records"][0]["compute_admission"]["validation"]["admitted"] is True
    assert isinstance(completed[0]["training_result"]["training_measurements"]["tokens_per_second"], (int, float))

    persisted = run_autonomous_experiment(request, workspace_root=tmp_path)
    assert persisted["experiment_id"] == report["experiment_id"]
    assert persisted["adapter"]["sha256"] == report["adapter"]["sha256"]
