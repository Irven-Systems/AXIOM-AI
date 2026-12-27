from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scripts.validate_training_backend as backend_script
from scripts.validate_training_backend import (
    detect_training_backend,
    validate_training_backend,
)


def test_backend_detection_matches_trainer_priority() -> None:
    cuda_first = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    mps_only = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    cpu_only = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    rocm = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        version=SimpleNamespace(hip="6.2"),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )

    assert detect_training_backend(cuda_first) == ("cuda", "cuda")
    assert detect_training_backend(mps_only) == ("mps", "mps")
    assert detect_training_backend(cpu_only) == ("cpu", "cpu")
    assert detect_training_backend(rocm) == ("rocm", "cuda")


def test_required_backend_mismatch_fails_before_building_a_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    monkeypatch.setattr(
        "scripts.validate_training_backend.detect_training_backend",
        lambda _torch: ("cpu", "cpu"),
    )
    monkeypatch.setattr(
        "scripts.validate_training_backend._write_local_fixture",
        lambda *_args: pytest.fail(
            "A required-device mismatch must fail before model creation."
        ),
    )

    with pytest.raises(RuntimeError, match="Training was not started"):
        validate_training_backend(require_device="mps", max_steps=1)


@pytest.mark.parametrize(
    "initial_home",
    [None, "/tmp/kriya-training-backend-test-prior-home"],
)
def test_job_history_uses_temporary_home_and_restores_environment(
    monkeypatch: pytest.MonkeyPatch, initial_home: str | None
) -> None:
    pytest.importorskip("torch")

    from kriya.core import fine_tuning

    if initial_home is None:
        monkeypatch.delenv("KRIYA_FINETUNE_HOME", raising=False)
    else:
        monkeypatch.setenv("KRIYA_FINETUNE_HOME", initial_home)

    monkeypatch.setattr(
        backend_script,
        "detect_training_backend",
        lambda _torch: ("cpu", "cpu"),
    )

    def write_fixture(model_dir: Path, dataset_path: Path, _torch: object) -> None:
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        dataset_path.write_text('{"text":"synthetic"}\n', encoding="utf-8")

    monkeypatch.setattr(backend_script, "_write_local_fixture", write_fixture)
    monkeypatch.setattr(fine_tuning, "validate_config", lambda config: config)
    observed_jobs_directory: list[Path] = []

    def fake_run(config: dict[str, object]) -> dict[str, object]:
        observed_jobs_directory.append(fine_tuning.jobs_directory())
        output_dir = Path(str(config["output_dir"]))
        output_dir.mkdir()
        (output_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        (output_dir / "adapter_model.safetensors").write_bytes(b"synthetic")
        return {
            "status": "completed",
            "completed_steps": 1,
            "result": {
                "device": "cpu",
                "adapter_files": [
                    "adapter_config.json",
                    "adapter_model.safetensors",
                ],
            },
        }

    monkeypatch.setattr(fine_tuning, "run_finetuning_inline", fake_run)

    result = validate_training_backend(require_device="cpu", max_steps=1)

    default_jobs_directory = (
        Path.home() / ".local" / "share" / "kriya" / "fine-tuning" / "jobs"
    ).resolve()
    assert result["status"] == "passed"
    assert len(observed_jobs_directory) == 1
    assert observed_jobs_directory[0] != default_jobs_directory
    assert observed_jobs_directory[0].parent.name == "job-history"
    if initial_home is None:
        assert "KRIYA_FINETUNE_HOME" not in os.environ
    else:
        assert os.environ["KRIYA_FINETUNE_HOME"] == initial_home


def test_local_training_backend_smoke_runs_on_the_selected_device() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    pytest.importorskip("peft")
    pytest.importorskip("accelerate")

    import torch

    expected_backend, _ = detect_training_backend(torch)
    result = validate_training_backend(require_device=expected_backend, max_steps=1)

    assert result["status"] == "passed"
    assert result["backend"] == expected_backend
    assert result["completed_steps"] == 1
    assert result["adapter_file_count"] >= 2
    assert result["network_model_downloads"] is False
    assert result["benchmark"] is False
