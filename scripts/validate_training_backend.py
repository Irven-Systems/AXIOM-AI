"""Run a network-free smoke test of KRIYA's local fine-tuning backend.

This validation creates a tiny random GPT-2 model and tokenizer in a temporary
directory, trains a small LoRA adapter, and verifies the resulting files. It is
not a benchmark and does not validate fit or quality for user models.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any


def detect_training_backend(torch_module: Any) -> tuple[str, str]:
    """Return the backend label and torch device selected by KRIYA's trainer."""
    if torch_module.cuda.is_available():
        if getattr(torch_module.version, "hip", None):
            return "rocm", "cuda"
        return "cuda", "cuda"
    mps = getattr(getattr(torch_module, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps", "mps"
    return "cpu", "cpu"


def _write_local_fixture(
    model_dir: Path, dataset_path: Path, torch_module: Any
) -> None:
    """Create a tiny local tokenizer/model and two synthetic JSONL rows."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    model_dir.mkdir(parents=True, exist_ok=False)
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[BOS]": 2,
        "[EOS]": 3,
        "User": 4,
        "Assistant": 5,
        "hello": 6,
        "world": 7,
        "one": 8,
        "two": 9,
        "three": 10,
        ":": 11,
        ".": 12,
    }
    tokenizer_json = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer_json.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_json,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    tokenizer.save_pretrained(model_dir)

    torch_module.manual_seed(7)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_positions=32,
            n_ctx=32,
            n_embd=16,
            n_layer=1,
            n_head=2,
            bos_token_id=2,
            eos_token_id=3,
            pad_token_id=0,
            attn_pdrop=0.0,
            embd_pdrop=0.0,
            resid_pdrop=0.0,
        )
    )
    model.save_pretrained(model_dir, safe_serialization=True)
    rows = (
        {"text": "User: hello world. Assistant: one."},
        {"text": "User: one two. Assistant: three."},
    )
    dataset_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def validate_training_backend(
    *, require_device: str | None = None, max_steps: int = 2
) -> dict[str, Any]:
    """Train and inspect a tiny local adapter, returning a value-only summary."""
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "PyTorch is unavailable. Install KRIYA's optional training dependencies "
            "with: python -m pip install -e '.[training]'"
        ) from exc

    if (
        isinstance(max_steps, bool)
        or not isinstance(max_steps, int)
        or not 1 <= max_steps <= 2
    ):
        raise ValueError("max_steps must be 1 or 2 for this bounded smoke test.")
    backend, torch_device = detect_training_backend(torch)
    if require_device is not None:
        allowed = {"cpu", "mps", "cuda", "rocm"}
        if require_device not in allowed:
            raise ValueError("require_device must be cpu, mps, cuda, or rocm.")
        if backend != require_device:
            raise RuntimeError(
                f"Required backend {require_device!r} is unavailable or would not "
                f"be selected; KRIYA would select {backend!r}. "
                "Training was not started."
            )

    from kriya.core.fine_tuning import run_finetuning_inline, validate_config

    with tempfile.TemporaryDirectory(prefix="kriya-training-backend-") as temporary:
        root = Path(temporary)
        model_dir = root / "model"
        dataset_path = root / "training.jsonl"
        output_dir = root / "adapter"
        _write_local_fixture(model_dir, dataset_path, torch)
        config = validate_config(
            {
                "model_path": str(model_dir),
                "dataset_path": str(dataset_path),
                "output_dir": str(output_dir),
                "max_steps": max_steps,
                "sequence_length": 32,
                "lora_rank": 2,
                "checkpoint_interval": 0,
                "output_policy": "empty",
            }
        )
        job_home = root / "job-history"
        previous_home = os.environ.get("KRIYA_FINETUNE_HOME")
        had_previous_home = "KRIYA_FINETUNE_HOME" in os.environ
        os.environ["KRIYA_FINETUNE_HOME"] = str(job_home)
        try:
            job = run_finetuning_inline(config)
        finally:
            if had_previous_home:
                os.environ["KRIYA_FINETUNE_HOME"] = previous_home or ""
            else:
                os.environ.pop("KRIYA_FINETUNE_HOME", None)
        result = job.get("result") if isinstance(job, dict) else None
        if not isinstance(result, dict):
            raise RuntimeError(
                "KRIYA's training job completed without a structured result."
            )
        if job.get("status") != "completed":
            raise RuntimeError(
                "KRIYA's local training backend did not complete the smoke run: "
                + str(job.get("error") or job.get("status") or "unknown status")
            )
        selected_device = result.get("device")
        if selected_device != torch_device:
            raise RuntimeError(
                f"KRIYA selected {selected_device!r}, but the detected backend maps to "
                f"torch device {torch_device!r}."
            )
        adapter_files = result.get("adapter_files")
        if not isinstance(adapter_files, list):
            raise RuntimeError("KRIYA did not report adapter output files.")
        required = {"adapter_config.json"}
        if not required.issubset(adapter_files) or not (
            {"adapter_model.safetensors", "adapter_model.bin"} & set(adapter_files)
        ):
            raise RuntimeError("KRIYA did not save a complete LoRA adapter.")

        return {
            "status": "passed",
            "backend": backend,
            "device": selected_device,
            "completed_steps": job.get("completed_steps"),
            "adapter_file_count": len(adapter_files),
            "model_source": "locally generated synthetic GPT-2",
            "dataset_rows": 2,
            "network_model_downloads": False,
            "benchmark": False,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-device",
        choices=("cpu", "mps", "cuda", "rocm"),
        help="require this exact selected backend; fail before training otherwise",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2,
        choices=(1, 2),
        help="bounded optimizer steps to run (default: 2)",
    )
    args = parser.parse_args(argv)
    try:
        result = validate_training_backend(
            require_device=args.require_device,
            max_steps=args.max_steps,
        )
    except Exception as exc:  # noqa: BLE001 - CLI reports a concise validation failure
        print(
            json.dumps(
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
