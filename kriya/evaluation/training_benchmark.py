"""Executable, bounded local benchmarks for real fine-tuning runs.

This module compares existing Kriya/PEFT paths on deterministic materialized
splits. It records measurements from the training and evaluation workers; it
never accepts caller-supplied scores. Baseline LoRA and autonomous Kriya runs
are supported. Unsloth and AdaLoRA are reported as unsupported because this
repository does not currently provide those training implementations.

Run explicitly with ``python -m kriya.evaluation.training_benchmark``. The
default matrix can perform several real training runs and is not invoked by
package import, tests, or application startup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import stat
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from kriya.core.storage import atomic_write_text
from kriya.path_safety import find_existing_relative_path, open_regular_file

MAX_BENCHMARK_STEPS = 1000
MAX_RANDOM_TRIALS = 12
MAX_BENCHMARK_SECONDS = 7 * 24 * 60 * 60
MAX_REPORT_BYTES = 4 * 1024 * 1024
SUPPORTED_METHODS = frozenset({"fixed_rank", "manual_peft", "random_search", "kriya_auto"})
KNOWN_METHODS = SUPPORTED_METHODS | {"unsloth", "adalora"}
OBJECTIVES = frozenset({"accuracy", "quality", "speed", "balanced"})
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_TEXT_FIELD = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


class TrainingBenchmarkError(RuntimeError):
    """A benchmark could not be validated, safely stored, or executed."""


@dataclass(frozen=True)
class TrainingBenchmarkRequest:
    """Inputs shared by every actual runner in one benchmark matrix.

    ``time_budget_seconds`` is a per-method wall-clock budget. A method may
    contain several bounded trials; the random-search baseline shares that
    method's budget across its candidates. Fine-tuning cancellation is
    cooperative at step boundaries, so a single in-flight step and model load
    can finish after the deadline. This limit is reported as soft for PEFT
    baselines; the autonomous engine has its own worker deadline.
    """

    model_path: str
    dataset_path: str
    objective: Literal["accuracy", "quality", "speed", "balanced"] = "accuracy"
    time_budget_seconds: int = 3600
    memory_budget_bytes: int | None = None
    max_steps: int = 12
    sequence_length: int = 128
    text_field: str = "text"
    seed: int = 1729
    fixed_rank: int = 8
    manual_rank: int = 16
    manual_learning_rate: float = 0.0002
    random_trials: int = 3
    methods: tuple[str, ...] = ("fixed_rank", "manual_peft", "random_search", "kriya_auto")
    benchmark_id: str | None = None


def _validate_request(request: TrainingBenchmarkRequest) -> None:
    if not isinstance(request, TrainingBenchmarkRequest):
        raise ValueError("A TrainingBenchmarkRequest is required.")
    for name, value in (("model_path", request.model_path), ("dataset_path", request.dataset_path)):
        if not isinstance(value, str) or not value.strip() or len(value) > 4096:
            raise ValueError(f"{name} must be a non-empty workspace-relative path.")
        if value != value.strip() or value.startswith("/") or "\\" in value:
            raise ValueError(f"{name} must be a safe workspace-relative path.")
        parts = value.split("/")
        while parts and parts[0] == ".":
            parts = parts[1:]
        if not parts or any(part in {"", ".", ".."} for part in parts) or (len(parts[0]) >= 2 and parts[0][1] == ":"):
            raise ValueError(f"{name} must be a safe workspace-relative path.")
    if not isinstance(request.objective, str) or request.objective not in OBJECTIVES:
        raise ValueError("Objective must be accuracy, quality, speed, or balanced.")
    if type(request.time_budget_seconds) is not int or not 15 <= request.time_budget_seconds <= MAX_BENCHMARK_SECONDS:
        raise ValueError("Each method time budget must be between 15 seconds and 7 days.")
    if request.memory_budget_bytes is not None and (
        type(request.memory_budget_bytes) is not int
        or not 256 * 1024 * 1024 <= request.memory_budget_bytes <= 2**63 - 1
    ):
        raise ValueError("Memory budget must be at least 256 MiB and fit in a signed 64-bit byte count.")
    if type(request.max_steps) is not int or not 1 <= request.max_steps <= MAX_BENCHMARK_STEPS:
        raise ValueError(f"max_steps must be an integer from 1 through {MAX_BENCHMARK_STEPS}.")
    if type(request.sequence_length) is not int or not 32 <= request.sequence_length <= 2048:
        raise ValueError("sequence_length must be an integer from 32 through 2048.")
    if type(request.seed) is not int or not 0 <= request.seed <= 2**31 - 1:
        raise ValueError("seed must be a non-negative 32-bit integer.")
    if not isinstance(request.text_field, str) or not _TEXT_FIELD.fullmatch(request.text_field):
        raise ValueError("text_field must be a short JSON field name.")
    for name, value in (("fixed_rank", request.fixed_rank), ("manual_rank", request.manual_rank)):
        if type(value) is not int or not 1 <= value <= 64:
            raise ValueError(f"{name} must be an integer from 1 through 64.")
    try:
        manual_rate = float(request.manual_learning_rate)
    except (OverflowError, TypeError, ValueError):
        manual_rate = float("nan")
    if (
        isinstance(request.manual_learning_rate, bool)
        or not isinstance(request.manual_learning_rate, (int, float))
        or not math.isfinite(manual_rate)
        or not 0.000001 <= manual_rate <= 0.01
    ):
        raise ValueError("manual_learning_rate must be finite and between 0.000001 and 0.01.")
    if type(request.random_trials) is not int or not 2 <= request.random_trials <= MAX_RANDOM_TRIALS:
        raise ValueError(f"random_trials must be an integer from 2 through {MAX_RANDOM_TRIALS}.")
    if not isinstance(request.methods, tuple) or not request.methods or len(request.methods) > len(KNOWN_METHODS):
        raise ValueError(f"methods must be a unique non-empty tuple from: {', '.join(sorted(KNOWN_METHODS))}.")
    if any(not isinstance(method, str) or method not in KNOWN_METHODS for method in request.methods):
        raise ValueError(f"methods must be a unique non-empty tuple from: {', '.join(sorted(KNOWN_METHODS))}.")
    if len(set(request.methods)) != len(request.methods):
        raise ValueError("Benchmark methods must not contain duplicates.")
    if request.benchmark_id is not None and (
        not isinstance(request.benchmark_id, str) or not _ID.fullmatch(request.benchmark_id)
    ):
        raise ValueError("benchmark_id must contain 1–64 safe identifier characters.")


def _safe_directory(root: Path, relative: str) -> Path:
    """Create each output path component without following reparse points."""
    if not isinstance(relative, str) or not relative or "\\" in relative or relative.startswith("/"):
        raise TrainingBenchmarkError("Benchmark storage path must be workspace-relative.")
    parts = relative.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise TrainingBenchmarkError("Benchmark storage path contains an unsafe component.")
    current = root
    for part in parts:
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            try:
                current.mkdir(mode=0o700)
            except FileExistsError:
                pass
            except OSError as exc:
                raise TrainingBenchmarkError("Benchmark storage directory could not be created safely.") from exc
            info = current.lstat()
        except OSError as exc:
            raise TrainingBenchmarkError("Benchmark storage directory could not be inspected safely.") from exc
        if current.is_symlink() or getattr(current, "is_junction", lambda: False)() or not current.is_dir():
            raise TrainingBenchmarkError("Benchmark storage path must not contain symlinks or non-directories.")
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if bool(reparse_flag and getattr(info, "st_file_attributes", 0) & reparse_flag) or bool(getattr(info, "st_reparse_tag", 0)):
            raise TrainingBenchmarkError("Benchmark storage path must not contain filesystem reparse points.")
    return current


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def _sha256(path: Path, *, maximum_bytes: int | None = None) -> str:
    digest = hashlib.sha256()
    total = 0
    with open_regular_file(path) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            total += len(chunk)
            if maximum_bytes is not None and total > maximum_bytes:
                raise TrainingBenchmarkError("Input file exceeds the benchmark byte limit.")
            digest.update(chunk)
    return digest.hexdigest()


def _adapter_hashes(adapter_path: Path) -> dict[str, str]:
    if adapter_path.is_symlink() or not adapter_path.is_dir():
        raise TrainingBenchmarkError("Selected adapter is not a safe local directory.")
    files: dict[str, str] = {}
    total_bytes = 0
    for path in sorted(adapter_path.rglob("*")):
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise TrainingBenchmarkError("Adapter output contains a symbolic link.")
        if path.is_file():
            relative = path.relative_to(adapter_path).as_posix()
            total_bytes += path.stat().st_size
            if len(files) >= 512 or total_bytes > 512 * 1024 * 1024:
                raise TrainingBenchmarkError("Adapter output exceeds benchmark hashing limits.")
            files[relative] = _sha256(path)
    if not files:
        raise TrainingBenchmarkError("Selected adapter directory has no regular files.")
    return files


def _random_candidates(seed: int, count: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    ranks = (4, 8, 16, 32)
    rates = (0.00003, 0.00005, 0.0001, 0.0002, 0.0003)
    candidate_space = [(rank, rate) for rank in ranks for rate in rates]
    return [
        {"lora_rank": rank, "learning_rate": rate}
        for rank, rate in rng.sample(candidate_space, count)
    ]


def _backend_name(hardware: Any) -> str:
    if getattr(hardware, "cuda_available", False):
        return "cuda"
    try:
        import torch

        if getattr(getattr(torch.backends, "mps", None), "is_available", lambda: False)():
            return "mps"
    except (ImportError, OSError):
        pass
    return "cpu"


def _metric_quality(metrics: Any) -> float | None:
    if not isinstance(metrics, dict):
        return None
    value = metrics.get("quality_score")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) and 0.0 <= result <= 1.0 else None


def _select_candidate(rows: list[dict[str, Any]], objective: str) -> dict[str, Any] | None:
    if not rows:
        return None

    def validation_quality(row: dict[str, Any]) -> float | None:
        metrics = row.get("metrics")
        candidate_metrics = metrics.get("validation") if isinstance(metrics, dict) else row.get("validation_metrics")
        return _metric_quality(candidate_metrics)

    def throughput(row: dict[str, Any]) -> float | None:
        measurements = row.get("training_measurements")
        value = measurements.get("tokens_per_second") if isinstance(measurements, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        return number if math.isfinite(number) and number >= 0 else None

    if objective in {"accuracy", "quality"}:
        return max(rows, key=lambda row: validation_quality(row) if validation_quality(row) is not None else -1.0)
    if objective == "speed":
        return max(rows, key=lambda row: throughput(row) if throughput(row) is not None else -1.0)

    qualities = [value for row in rows if (value := validation_quality(row)) is not None]
    speeds = [value for row in rows if (value := throughput(row)) is not None]
    quality_min, quality_max = (min(qualities), max(qualities)) if qualities else (0.0, 0.0)
    speed_min, speed_max = (min(speeds), max(speeds)) if speeds else (0.0, 0.0)

    def balanced_score(row: dict[str, Any]) -> float:
        quality = validation_quality(row)
        speed = throughput(row)
        normalized_quality = (
            (quality - quality_min) / (quality_max - quality_min)
            if quality is not None and quality_max > quality_min
            else 0.5 if quality is not None else 0.0
        )
        normalized_speed = (
            (speed - speed_min) / (speed_max - speed_min)
            if speed is not None and speed_max > speed_min
            else 0.5 if speed is not None else 0.0
        )
        return (normalized_quality + normalized_speed) / 2.0

    return max(rows, key=balanced_score)


def _wait_for_training_job(config: dict[str, Any], deadline: float) -> dict[str, Any]:
    """Start a real fine-tuning job and request cooperative stop at deadline."""
    from kriya.core.fine_tuning import (
        cancel_finetuning_job,
        get_job,
        start_finetuning_job,
    )

    job = start_finetuning_job(config)
    job_id = job.get("id")
    if not isinstance(job_id, str):
        raise TrainingBenchmarkError("Fine-tuning worker did not return a durable job ID.")
    cancellation_requested = False
    while True:
        current = get_job(job_id)
        if current is None:
            raise TrainingBenchmarkError("Fine-tuning job disappeared before it completed.")
        if current.get("status") in {"completed", "failed", "cancelled"}:
            current["benchmark_deadline_reached"] = cancellation_requested
            return current
        if time.monotonic() >= deadline and not cancellation_requested:
            cancellation_requested = True
            cancel_finetuning_job(job_id)
        time.sleep(0.05)


def _execute_peft_run(
    *,
    method: str,
    candidate_id: str,
    candidate: dict[str, Any],
    request: TrainingBenchmarkRequest,
    model_path: Path,
    train_path: Path,
    validation_path: Path,
    output_path: Path,
    method_deadline: float,
    evaluator: Callable[..., dict[str, Any]],
    training_runner: Callable[[dict[str, Any], float], dict[str, Any]],
) -> dict[str, Any]:
    from kriya.core.fine_tuning import TRAINING_MAX_DATASET_BYTES

    if train_path.stat().st_size > TRAINING_MAX_DATASET_BYTES:
        raise TrainingBenchmarkError("Materialized train split exceeds the local trainer's 50 MiB limit.")
    config = {
        "model_path": str(model_path),
        "dataset_path": str(train_path),
        "output_dir": str(output_path),
        "text_field": request.text_field,
        "max_steps": request.max_steps,
        "sequence_length": request.sequence_length,
        "learning_rate": candidate["learning_rate"],
        "learning_rate_policy": "constant",
        "lora_rank": candidate["lora_rank"],
        "checkpoint_interval": 0,
        "adaptive_recovery": False,
        "output_policy": "new",
    }
    started = time.monotonic()
    job = training_runner(config, method_deadline)
    completed = time.monotonic()
    result = job.get("result") if isinstance(job.get("result"), dict) else {}
    measurements = result.get("training_measurements") if isinstance(result.get("training_measurements"), dict) else {}
    adapter_path = Path(result.get("output_dir", output_path))
    row: dict[str, Any] = {
        "method": method,
        "candidate_id": candidate_id,
        "candidate": candidate,
        "status": job.get("status"),
        "elapsed_seconds": max(0.0, completed - started),
        "training_measurements": measurements,
        "device": result.get("device"),
        "job_id": job.get("id"),
        "budget_deadline_reached": job.get("benchmark_deadline_reached", False),
        "metrics": None,
        "adapter_path": None,
        "adapter_sha256": None,
        "failure": None,
    }
    if job.get("status") != "completed":
        error = job.get("error")
        row["failure"] = {
            "type": "training_failed",
            "message": str(error)[:400] if error else "Fine-tuning did not complete.",
        }
        return row
    if not result.get("adapter_finalized", True):
        row["failure"] = {"type": "adapter_not_finalized", "message": "Fine-tuning returned no finalized adapter."}
        row["status"] = "failed"
        return row
    if time.monotonic() >= method_deadline:
        row["status"] = "budget_exhausted"
        row["failure"] = {"type": "time_budget", "message": "Method deadline was reached before validation."}
        return row
    try:
        validation = evaluator(
            model_path,
            adapter_path,
            validation_path,
            text_field=request.text_field,
            sequence_length=request.sequence_length,
            deadline=method_deadline,
        )
        row["validation_metrics"] = validation
        row["adapter_path"] = adapter_path
        row["adapter_sha256"] = _adapter_hashes(adapter_path)
        row["status"] = "completed"
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        row["status"] = "failed"
        row["failure"] = {"type": type(exc).__name__, "message": str(exc)[:400]}
    return row


def _record_summary(row: dict[str, Any], root: Path, *, backend: str | None) -> dict[str, Any]:
    measurements = row.get("training_measurements") if isinstance(row.get("training_measurements"), dict) else {}
    memory = measurements.get("memory") if isinstance(measurements.get("memory"), dict) else {}
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    validation = metrics.get("validation") if isinstance(metrics.get("validation"), dict) else row.get("validation_metrics")
    held_out = metrics.get("held_out_test") if isinstance(metrics.get("held_out_test"), dict) else None
    quality = _metric_quality(held_out)
    elapsed = row.get("elapsed_seconds")
    per_gpu_hour = None
    if quality is not None and isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) and elapsed > 0 and backend == "cuda":
        per_gpu_hour = quality / (float(elapsed) / 3600.0)
    adapter_path = row.get("adapter_path")
    adapter_relative = None
    if isinstance(adapter_path, Path):
        try:
            adapter_relative = adapter_path.resolve(strict=True).relative_to(root).as_posix()
        except (OSError, ValueError):
            adapter_relative = None
    return {
        "method": row.get("method"),
        "candidate_id": row.get("candidate_id"),
        "status": row.get("status"),
        "candidate": row.get("candidate"),
        "quality_score": quality,
        "validation_quality_score": _metric_quality(validation),
        "elapsed_seconds": elapsed,
        "tokens_per_second": measurements.get("tokens_per_second"),
        "training_seconds": measurements.get("elapsed_seconds"),
        "peak_memory": {
            "allocated_bytes": memory.get("peak_allocated_bytes"),
            "reserved_bytes": memory.get("peak_reserved_bytes"),
            "device_used_bytes": memory.get("device_used_bytes"),
            "source": memory.get("source", "unavailable"),
            "device_source": memory.get("device_source"),
        },
        "quality_per_gpu_hour": per_gpu_hour,
        "adapter_path": adapter_relative,
        "adapter_sha256": row.get("adapter_sha256"),
        "failure": row.get("failure"),
    }


def _atomic_json(path: Path, value: Any) -> str:
    serialized = _json_text(value)
    if len(serialized.encode("utf-8")) > MAX_REPORT_BYTES:
        raise TrainingBenchmarkError("Benchmark report exceeds the 4 MiB file limit.")
    if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
        raise TrainingBenchmarkError("Benchmark report destination must not be a symlink.")
    atomic_write_text(path, serialized)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def run_training_benchmark(
    request: TrainingBenchmarkRequest,
    *,
    workspace_root: Path,
    evaluator: Callable[..., dict[str, Any]] | None = None,
    peft_runner: Callable[[dict[str, Any], float], dict[str, Any]] | None = None,
    autonomous_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the selected benchmark methods using actual local training workers.

    ``time_budget_seconds`` applies independently to each method. The random
    search baseline shares its method budget across all sampled candidates.
    Test data is evaluated only after method-specific validation selection.
    """
    _validate_request(request)
    root = Path(workspace_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Workspace root must be an existing directory.")
    model_path = find_existing_relative_path(root, request.model_path, allow_directories=True)
    dataset_path = find_existing_relative_path(root, request.dataset_path, allow_directories=False)
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise ValueError("model_path must name a local Transformers model directory with config.json.")
    if dataset_path.suffix.lower() != ".jsonl":
        raise ValueError("dataset_path must name a local JSONL file.")
    model_config_path = model_path / "config.json"
    if model_config_path.is_symlink():
        raise ValueError("Model config.json must not be a symlink.")
    if model_config_path.stat().st_size > 1_048_576:
        raise ValueError("Model config.json exceeds the 1 MiB benchmark limit.")
    if dataset_path.is_symlink():
        raise ValueError("Dataset path must not be a symlink.")
    if dataset_path.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("Dataset exceeds the local trainer's 50 MiB benchmark input limit.")
    benchmark_id = request.benchmark_id or uuid.uuid4().hex
    benchmark_relative = f".kriya/training-benchmarks/{benchmark_id}"
    benchmark_candidate = root / benchmark_relative
    try:
        benchmark_candidate.lstat()
    except FileNotFoundError:
        pass
    else:
        raise ValueError("Benchmark ID already has local output; choose a new benchmark ID.")
    benchmark_root = _safe_directory(root, benchmark_relative)
    if any(benchmark_root.iterdir()):
        raise ValueError("Benchmark output directory must be new and empty.")
    _safe_directory(root, f".kriya/training-benchmarks/{benchmark_id}/data")
    _safe_directory(root, f".kriya/training-benchmarks/{benchmark_id}/adapters")
    from kriya.datasets.preparation import materialize_jsonl_splits, verify_dataset_artifacts

    relative = f".kriya/training-benchmarks/{benchmark_id}/data"
    output_paths = {
        name: f"{relative}/{name}.jsonl"
        for name in ("train", "validation", "test")
    }
    source_hash = _sha256(dataset_path, maximum_bytes=50 * 1024 * 1024)
    with open_regular_file(dataset_path) as source:
        artifacts = materialize_jsonl_splits(
            source,
            workspace_root=root,
            output_paths=output_paths,
            manifest_path=f"{relative}/splits.manifest.json",
            seed=request.seed,
            ratios={"train": 0.8, "validation": 0.1, "test": 0.1},
            text_field=request.text_field,
        )
    if artifacts.source_fingerprint != source_hash or not verify_dataset_artifacts(
        artifacts,
        workspace_root=root,
        source_path=dataset_path.relative_to(root).as_posix(),
    ):
        raise TrainingBenchmarkError("Prepared benchmark split fingerprints failed verification.")
    if any(artifacts.counts.get(name, 0) < 1 for name in ("train", "validation", "test")):
        raise TrainingBenchmarkError("Benchmark dataset needs at least one leakage-aware group per split.")
    try:
        materialized_manifest = json.loads(artifacts.manifest_path.read_text(encoding="utf-8"))
        split_plan_sha256 = materialized_manifest["split_plan_sha256"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise TrainingBenchmarkError("Materialized split-plan fingerprint is missing or invalid.") from exc

    if evaluator is None:
        from kriya.core.autonomous_training import evaluate_adapter

        evaluator = evaluate_adapter
    if peft_runner is None:
        peft_runner = _wait_for_training_job
    using_default_autonomous_runner = autonomous_runner is None
    if autonomous_runner is None:
        from kriya.core.autonomous_training import (
            AutonomousTrainingRequest as AutoRequest,
            run_autonomous_experiment,
        )

        def default_autonomous_runner(**kwargs: Any) -> dict[str, Any]:
            auto_request = AutoRequest(
                model_path=request.model_path,
                dataset_path=request.dataset_path,
                output_dir=f".kriya/training-benchmarks/{benchmark_id}/adapters/kriya-auto",
                objective=request.objective,
                time_budget_seconds=request.time_budget_seconds,
                memory_budget_bytes=request.memory_budget_bytes,
                max_steps=request.max_steps,
                max_trials=request.random_trials,
                sequence_length=request.sequence_length,
                text_field=request.text_field,
                seed=request.seed,
                experiment_id=f"benchmark-{benchmark_id}",
            )
            return run_autonomous_experiment(auto_request, **kwargs)

        autonomous_runner = default_autonomous_runner

    model_fingerprint = None
    try:
        from kriya.core.hardware import detect_hardware
        from kriya.core.memory_calibration import estimate_memory, make_memory_observation

        with open_regular_file(model_config_path) as config_stream:
            model_config_raw = config_stream.read(1_048_577)
        if len(model_config_raw) > 1_048_576:
            raise ValueError("Model config.json exceeds the 1 MiB benchmark limit.")
        model_config = json.loads(model_config_raw.decode("utf-8"))
        if not isinstance(model_config, dict):
            raise ValueError("Model config must be a JSON object.")
        hardware = detect_hardware()
    except (OSError, ValueError, TypeError) as exc:
        raise TrainingBenchmarkError("Local model configuration or hardware profile could not be read safely.") from exc
    memory_observations: list[dict[str, Any]] = []
    detected_backend = _backend_name(hardware)
    try:
        from kriya.core.fine_tuning_checkpoints import model_tree_fingerprint

        model_fingerprint = model_tree_fingerprint(model_path)
    except (OSError, ValueError) as exc:
        raise TrainingBenchmarkError("Local model files could not be fingerprinted safely.") from exc

    raw_rows: list[dict[str, Any]] = []
    method_summaries: list[dict[str, Any]] = []
    backend: str | None = None
    for method in request.methods:
        if method in {"unsloth", "adalora"}:
            raw_rows.append({
                "method": method,
                "status": "unsupported",
                "failure": {
                    "type": "unsupported_backend",
                    "message": f"{method} is not implemented by the current local training backend.",
                },
            })
            method_summaries.append({
                "method": method,
                "status": "unsupported",
                "reason": f"{method} is not implemented by the current local training backend.",
            })
            continue
        method_started = time.monotonic()
        method_deadline = method_started + request.time_budget_seconds
        candidates: list[dict[str, Any]] = []
        if method == "fixed_rank":
            candidates = [{"lora_rank": request.fixed_rank, "learning_rate": 0.0001}]
        elif method == "manual_peft":
            candidates = [{"lora_rank": request.manual_rank, "learning_rate": float(request.manual_learning_rate)}]
        elif method == "random_search":
            candidates = _random_candidates(request.seed, request.random_trials)
        run_rows: list[dict[str, Any]] = []
        if method in {"fixed_rank", "manual_peft", "random_search"}:
            for index, candidate in enumerate(candidates, start=1):
                if time.monotonic() >= method_deadline:
                    run_rows.append({
                        "method": method,
                        "candidate_id": f"candidate-{index:02d}",
                        "candidate": candidate,
                        "status": "budget_exhausted",
                        "failure": {"type": "time_budget", "message": "No time remained to start this candidate."},
                    })
                    continue
                candidate_parent = _safe_directory(
                    root,
                    f".kriya/training-benchmarks/{benchmark_id}/adapters/{method}",
                )
                candidate_path = candidate_parent / f"candidate-{index:02d}"
                if candidate_path.exists() or candidate_path.is_symlink():
                    raise TrainingBenchmarkError("Benchmark candidate output must be new and empty.")
                training_shape = {
                    "backend": detected_backend,
                    "sequence_length": request.sequence_length,
                    "lora_rank": candidate["lora_rank"],
                    "batch_size": 1,
                }
                memory_prediction = estimate_memory(
                    model_config,
                    training_shape,
                    hardware,
                    observations=memory_observations,
                ).to_dict()
                if (
                    request.memory_budget_bytes is not None
                    and isinstance(memory_prediction.get("conservative_upper_bound_bytes"), int)
                    and memory_prediction["conservative_upper_bound_bytes"] > request.memory_budget_bytes
                ):
                    run_rows.append({
                        "method": method,
                        "candidate_id": f"candidate-{index:02d}",
                        "candidate": candidate,
                        "status": "infeasible_memory",
                        "memory_prediction": memory_prediction,
                        "failure": {
                            "type": "memory_budget",
                            "message": "Conservative memory prediction exceeds the declared budget; no worker was started.",
                        },
                    })
                    continue
                try:
                    raw = _execute_peft_run(
                        method=method,
                        candidate_id=f"candidate-{index:02d}",
                        candidate=candidate,
                        request=request,
                        model_path=model_path,
                        train_path=artifacts.split_paths["train"],
                        validation_path=artifacts.split_paths["validation"],
                        output_path=candidate_path,
                        method_deadline=method_deadline,
                        evaluator=evaluator,
                        training_runner=peft_runner,
                    )
                    raw["memory_prediction"] = memory_prediction
                    measurement = raw.get("training_measurements", {}).get("memory") if isinstance(raw.get("training_measurements"), dict) else None
                    if isinstance(measurement, dict):
                        try:
                            observation = make_memory_observation(
                                model_config=model_config,
                                training_config=training_shape,
                                hardware=hardware,
                                memory_measurement=measurement,
                                estimated_peak_bytes=memory_prediction.get("estimated_peak_bytes"),
                            )
                        except (TypeError, ValueError):
                            observation = None
                        if observation is not None:
                            memory_observations.append(observation)
                            raw["memory_observation"] = observation
                    run_rows.append(raw)
                except (OSError, ValueError, RuntimeError, TimeoutError, TrainingBenchmarkError) as exc:
                    run_rows.append({
                        "method": method,
                        "candidate_id": f"candidate-{index:02d}",
                        "candidate": candidate,
                        "status": "failed",
                        "failure": {"type": type(exc).__name__, "message": str(exc)[:400]},
                    })
        else:
            try:
                report = autonomous_runner(
                    workspace_root=root,
                    store=None,
                )
                split_plan_match: bool | None = None
                if using_default_autonomous_runner:
                    auto_id = report.get("experiment_id") if isinstance(report, dict) else None
                    if not isinstance(auto_id, str) or not _ID.fullmatch(auto_id):
                        raise TrainingBenchmarkError("Autonomous runner returned no safe experiment ID for split verification.")
                    auto_manifest_path = root / ".kriya" / "autonomous" / auto_id / "data" / "splits.manifest.json"
                    try:
                        auto_manifest = json.loads(auto_manifest_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as exc:
                        raise TrainingBenchmarkError("Autonomous engine did not persist a readable split manifest.") from exc
                    split_plan_match = auto_manifest.get("split_plan_sha256") == split_plan_sha256
                    if not split_plan_match:
                        raise TrainingBenchmarkError("Autonomous and baseline training split plans differ.")
                auto_quality = _metric_quality(report.get("held_out_test_metrics"))
                auto_device = report.get("backend")
                backend = str(auto_device) if isinstance(auto_device, str) else backend
                trial_records = report.get("trial_records") if isinstance(report.get("trial_records"), list) else []
                selected_trial = next(
                    (trial for trial in trial_records if isinstance(trial, dict) and trial.get("id") == report.get("selected_trial_id")),
                    {},
                )
                training_result = selected_trial.get("finalization_result") or selected_trial.get("training_result")
                training_measurements = training_result.get("training_measurements") if isinstance(training_result, dict) else None
                auto_adapter_path = report.get("adapter", {}).get("path")
                auto_row = {
                    "method": method,
                    "candidate_id": report.get("selected_trial_id"),
                    "candidate": report.get("selected_config"),
                    "status": report.get("status"),
                    "elapsed_seconds": report.get("resource_budget", {}).get("elapsed_seconds"),
                    "training_measurements": training_measurements,
                    "device": auto_device,
                    "metrics": {
                        "validation": report.get("selected_validation_metrics"),
                        "held_out_test": report.get("held_out_test_metrics"),
                    },
                    "adapter_path": Path(auto_adapter_path) if isinstance(auto_adapter_path, str) else None,
                    "adapter_sha256": report.get("adapter", {}).get("sha256"),
                    "search_overhead_seconds": report.get("resource_budget", {}).get("search_and_evaluation_overhead_seconds"),
                    "training_seconds_total": report.get("resource_budget", {}).get("measured_training_seconds"),
                    "candidate_count": report.get("candidate_count"),
                    "pareto_trial_ids": report.get("pareto_trial_ids"),
                    "split_plan_match": split_plan_match,
                    "kriya_summary": {
                        "objective": report.get("objective"),
                        "resource_budget": report.get("resource_budget"),
                        "selected_validation_metrics": report.get("selected_validation_metrics"),
                        "held_out_test_metrics": report.get("held_out_test_metrics"),
                    },
                    "failure": None if auto_quality is not None else {"type": "missing_metric", "message": "Autonomous report did not contain held-out quality."},
                }
                run_rows.append(auto_row)
            except (OSError, ValueError, RuntimeError, TimeoutError, TrainingBenchmarkError) as exc:
                run_rows.append({
                    "method": method,
                    "candidate_id": None,
                    "candidate": None,
                    "status": "failed",
                    "failure": {"type": type(exc).__name__, "message": str(exc)[:400]},
                })
        completed_candidates = [row for row in run_rows if row.get("status") == "completed"]
        selected_row = (
            completed_candidates[0]
            if method == "kriya_auto" and completed_candidates
            else _select_candidate(completed_candidates, request.objective)
        )
        if selected_row is not None and method != "kriya_auto":
            validation = selected_row.get("validation_metrics")
            test_metrics = None
            test_failure = None
            if time.monotonic() >= method_deadline:
                test_failure = {
                    "type": "time_budget",
                    "message": "Method deadline was reached before held-out test evaluation.",
                }
            else:
                try:
                    test_metrics = evaluator(
                        model_path,
                        selected_row["adapter_path"],
                        artifacts.split_paths["test"],
                        text_field=request.text_field,
                        sequence_length=request.sequence_length,
                        deadline=method_deadline,
                    )
                except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
                    test_failure = {"type": type(exc).__name__, "message": str(exc)[:400]}
            selected_row["metrics"] = {
                "validation": validation,
                "held_out_test": test_metrics,
            }
            selected_row["held_out_test_failure"] = test_failure
        raw_rows.extend(run_rows)
        method_elapsed = max(0.0, time.monotonic() - method_started)
        training_seconds = sum(
            float((row.get("training_measurements") or {}).get("elapsed_seconds") or 0.0)
            for row in run_rows
            if isinstance(row.get("training_measurements"), dict)
        )
        if selected_row is not None:
            method_backend = selected_row.get("device")
            if isinstance(method_backend, str):
                backend = method_backend.split(":", 1)[0]
            method_summary = _record_summary(selected_row, root, backend=backend)
            method_summary.update({
                "method": method,
                "status": "completed",
                "candidate_count": len(candidates) if method != "kriya_auto" else selected_row.get("candidate_count"),
                "search_overhead_seconds": (
                    selected_row.get("search_overhead_seconds")
                    if method == "kriya_auto" and isinstance(selected_row.get("search_overhead_seconds"), (int, float))
                    else max(0.0, method_elapsed - training_seconds)
                ),
                "training_seconds_total": (
                    selected_row.get("training_seconds_total")
                    if method == "kriya_auto" and isinstance(selected_row.get("training_seconds_total"), (int, float))
                    else training_seconds
                ),
                "pareto_trial_ids": selected_row.get("pareto_trial_ids"),
                "unsupported_baselines": {
                    name: {"status": "unsupported", "reason": f"{name} is not implemented by the current local training backend."}
                    for name in ("unsloth", "adalora")
                },
            })
        else:
            method_summary = {
                "method": method,
                "status": "failed" if run_rows and all(row.get("status") == "failed" for row in run_rows) else "incomplete",
                "candidate_count": len(candidates),
                "elapsed_seconds": method_elapsed,
                "training_seconds_total": training_seconds,
                "search_overhead_seconds": max(0.0, method_elapsed - training_seconds),
                "failure_count": sum(row.get("status") == "failed" for row in run_rows),
            }
        for row in run_rows:
            adapter_value = row.get("adapter_path")
            if isinstance(adapter_value, Path):
                try:
                    row["adapter_path"] = adapter_value.resolve(strict=True).relative_to(root).as_posix()
                except (OSError, ValueError):
                    row["adapter_path"] = None
            elif isinstance(adapter_value, str):
                try:
                    row["adapter_path"] = Path(adapter_value).resolve(strict=True).relative_to(root).as_posix()
                except (OSError, ValueError):
                    row["adapter_path"] = None
        method_summaries.append(method_summary)

    # Only the artifacts already selected by validation enter held-out test
    # metrics. Reports explicitly expose methods that could not be run.
    raw_document = {
        "schema_version": 1,
        "benchmark_id": benchmark_id,
        "seed": request.seed,
        "model_fingerprint": model_fingerprint,
        "backend_detected": detected_backend,
        "source_dataset_sha256": source_hash,
        "split_manifest_sha256": artifacts.manifest_sha256,
        "split_plan_sha256": split_plan_sha256,
        "split_paths": {
            name: path.relative_to(root).as_posix()
            for name, path in artifacts.split_paths.items()
        },
        "runs": raw_rows,
    }
    raw_path = benchmark_root / "raw-results.json"
    raw_sha256 = _atomic_json(raw_path, raw_document)
    ablations = {
        "memory_calibration": {
            "status": "not_run",
            "reason": "The autonomous engine does not expose a controlled calibration on/off switch yet.",
        },
        "multi_fidelity_search": {
            "status": "not_run",
            "reason": "The autonomous engine does not expose a safe single-fidelity comparison switch yet.",
        },
        "gradient_informed_allocation": {
            "status": "not_run",
            "reason": "The current training path does not yet expose an integrated probe/no-probe allocation switch.",
        },
        "adaptive_training": {
            "status": "not_run",
            "reason": "The current benchmark adapter does not expose a paired adaptive-training ablation.",
        },
        "dataset_adaptation": {
            "status": "not_run",
            "reason": "The current engine does not expose a controlled data-adaptation on/off switch.",
        },
    }
    report = {
        "schema_version": 1,
        "kind": "kriya_training_benchmark",
        "benchmark_id": benchmark_id,
        "status": "completed" if any(item.get("status") == "completed" for item in method_summaries) else "failed",
        "protocol": {
            "objective": request.objective,
            "seed": request.seed,
            "time_budget_seconds_per_method": request.time_budget_seconds,
            "memory_budget_bytes": request.memory_budget_bytes,
            "max_steps": request.max_steps,
            "sequence_length": request.sequence_length,
            "random_trials": request.random_trials,
            "split_ratios": {"train": 0.8, "validation": 0.1, "test": 0.1},
            "split_seed": request.seed,
            "time_budget_scope": "per method; PEFT baseline cancellation is cooperative at optimizer-step boundaries",
            "test_split_used_for_selection": False,
        },
        "model_fingerprint": model_fingerprint,
        "source_dataset_sha256": source_hash,
        "split_manifest_sha256": artifacts.manifest_sha256,
        "split_plan_sha256": split_plan_sha256,
        "methods": method_summaries,
        "unsupported_methods": {
            "unsloth": "No working Unsloth training backend is implemented in this repository.",
            "adalora": "No working AdaLoRA training backend is implemented in this repository.",
        },
        "ablation_studies": ablations,
        "raw_results": {
            "path": raw_path.relative_to(root).as_posix(),
            "sha256": raw_sha256,
        },
    }
    report_path = benchmark_root / "report.json"
    report_sha256 = _atomic_json(report_path, report)
    return {
        **report,
        "report_path": report_path.relative_to(root).as_posix(),
        "report_sha256": report_sha256,
        "raw_results_path": raw_path.relative_to(root).as_posix(),
    }


def _parse_methods(raw: str) -> tuple[str, ...]:
    values = tuple(item.strip().lower() for item in raw.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("At least one method must be selected.")
    return values


def main(argv: list[str] | None = None) -> int:
    """Run an explicit benchmark matrix from the shell."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Workspace-relative local Transformers model directory.")
    parser.add_argument("--dataset", required=True, help="Workspace-relative local JSONL dataset.")
    parser.add_argument("--workspace", default=".", help="Workspace root; defaults to the current directory.")
    parser.add_argument("--objective", choices=sorted(OBJECTIVES), default="accuracy")
    parser.add_argument("--time-budget-seconds", type=int, default=3600, help="Per-method wall-clock budget.")
    parser.add_argument("--memory-budget-bytes", type=int)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--fixed-rank", type=int, default=8)
    parser.add_argument("--manual-rank", type=int, default=16)
    parser.add_argument("--manual-learning-rate", type=float, default=0.0002)
    parser.add_argument("--random-trials", type=int, default=3)
    parser.add_argument("--methods", type=_parse_methods, default=tuple(sorted(SUPPORTED_METHODS)))
    parser.add_argument("--benchmark-id")
    args = parser.parse_args(argv)
    try:
        request = TrainingBenchmarkRequest(
            model_path=args.model,
            dataset_path=args.dataset,
            objective=args.objective,
            time_budget_seconds=args.time_budget_seconds,
            memory_budget_bytes=args.memory_budget_bytes,
            max_steps=args.max_steps,
            sequence_length=args.sequence_length,
            text_field=args.text_field,
            seed=args.seed,
            fixed_rank=args.fixed_rank,
            manual_rank=args.manual_rank,
            manual_learning_rate=args.manual_learning_rate,
            random_trials=args.random_trials,
            methods=tuple(args.methods),
            benchmark_id=args.benchmark_id,
        )
        report = run_training_benchmark(request, workspace_root=Path(args.workspace).resolve())
    except (TrainingBenchmarkError, OSError, ValueError, RuntimeError, TimeoutError) as exc:
        parser.exit(1, f"training benchmark failed: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via CLI smoke.
    raise SystemExit(main())


__all__ = [
    "TrainingBenchmarkError",
    "TrainingBenchmarkRequest",
    "main",
    "run_training_benchmark",
]
