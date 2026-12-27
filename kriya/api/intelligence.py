"""Versioned, bounded endpoints for dataset and training intelligence."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator, model_validator

from kriya.core.adapter_allocation import AdapterTargetShape, plan_adapter_allocation
from kriya.core.workspace_context import active_workspace_root
from kriya.datasets.preparation import (
    DEFAULT_MAX_SEQUENCE_LENGTH,
    DEFAULT_MAX_TOTAL_TOKENS,
    MAX_PREPARATION_MAX_BYTES,
    MAX_PREPARATION_MAX_LINE_BYTES,
    MAX_PREPARATION_MAX_ROWS,
    MAX_SEQUENCE_LENGTH,
    MAX_TOTAL_TOKENS,
    DEFAULT_PREPARATION_MAX_BYTES,
    DEFAULT_PREPARATION_MAX_LINE_BYTES,
    DEFAULT_PREPARATION_MAX_ROWS,
    DEFAULT_MAX_OUTPUT_BYTES,
    MAX_OUTPUT_BYTES,
    create_jsonl_split_manifest,
    prepare_tokenized_jsonl,
)
from kriya.evaluation.paired import compare_paired_scores
from kriya.optimizer.planner import search_configurations
from kriya.path_safety import open_regular_file, resolve_workspace_output_path
from kriya.core.training_preflight import resolve_workspace_input

router = APIRouter(prefix="/api/intelligence", tags=["intelligence"])


class _VersionedInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    schema_version: StrictInt = Field(ge=1, le=1)


class SplitRatios(BaseModel):
    model_config = ConfigDict(extra="forbid")
    train: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    validation: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    test: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator("train", "validation", "test", mode="before")
    @classmethod
    def reject_boolean_ratios(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Split ratios must be numeric values from zero through one.")
        return value


class SplitManifestRequest(_VersionedInput):
    path: str = Field(min_length=1, max_length=512)
    seed: StrictInt | str = 0
    ratios: SplitRatios | None = None
    label_field: str | None = Field(default=None, min_length=1, max_length=160)
    group_field: str | None = Field(default=None, min_length=1, max_length=160)
    max_bytes: int = Field(default=DEFAULT_PREPARATION_MAX_BYTES, ge=1, le=MAX_PREPARATION_MAX_BYTES, strict=True)
    max_rows: int = Field(default=DEFAULT_PREPARATION_MAX_ROWS, ge=1, le=MAX_PREPARATION_MAX_ROWS, strict=True)
    max_line_bytes: int = Field(default=DEFAULT_PREPARATION_MAX_LINE_BYTES, ge=1, le=MAX_PREPARATION_MAX_LINE_BYTES, strict=True)

    @field_validator("seed")
    @classmethod
    def bound_seed(cls, value: int | str) -> int | str:
        if isinstance(value, str) and len(value) > 128:
            raise ValueError("Split seed must be a short string or integer.")
        return value


class TokenizeDatasetRequest(_VersionedInput):
    source_path: str = Field(min_length=1, max_length=512)
    tokenizer_path: str = Field(min_length=1, max_length=512)
    output_path: str = Field(min_length=1, max_length=512)
    text_field: str = Field(default="text", min_length=1, max_length=160)
    max_sequence_length: int = Field(default=DEFAULT_MAX_SEQUENCE_LENGTH, ge=1, le=MAX_SEQUENCE_LENGTH, strict=True)
    max_total_tokens: int = Field(default=DEFAULT_MAX_TOTAL_TOKENS, ge=1, le=MAX_TOTAL_TOKENS, strict=True)
    max_output_bytes: int = Field(default=DEFAULT_MAX_OUTPUT_BYTES, ge=1, le=MAX_OUTPUT_BYTES, strict=True)
    max_bytes: int = Field(default=DEFAULT_PREPARATION_MAX_BYTES, ge=1, le=MAX_PREPARATION_MAX_BYTES, strict=True)
    max_rows: int = Field(default=DEFAULT_PREPARATION_MAX_ROWS, ge=1, le=MAX_PREPARATION_MAX_ROWS, strict=True)
    max_line_bytes: int = Field(default=DEFAULT_PREPARATION_MAX_LINE_BYTES, ge=1, le=MAX_PREPARATION_MAX_LINE_BYTES, strict=True)
    add_special_tokens: StrictBool = True

    @field_validator("source_path", "output_path")
    @classmethod
    def require_jsonl_paths(cls, value: str) -> str:
        if not value.lower().endswith(".jsonl"):
            raise ValueError("Dataset paths must end in .jsonl.")
        return value


class AdapterTargetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=128)
    in_features: StrictInt = Field(ge=1, le=1_000_000)
    out_features: StrictInt = Field(ge=1, le=1_000_000)
    copies: StrictInt = Field(default=1, ge=1, le=100_000)


class AdapterAllocationRequest(_VersionedInput):
    targets: list[AdapterTargetInput] = Field(min_length=1, max_length=256)
    remaining_memory_bytes: StrictInt | None = Field(default=None, ge=0, le=2**63 - 1)
    minimum_rank: StrictInt = Field(default=1, ge=1, le=64)
    preferred_rank: StrictInt = Field(default=16, ge=1, le=64)
    parameter_bytes: StrictInt = Field(default=4, ge=1, le=64)
    gradient_bytes: StrictInt = Field(default=4, ge=1, le=64)
    optimizer_state_bytes: StrictInt = Field(default=8, ge=1, le=64)
    safety_factor: float = Field(default=1.25, ge=1.0, le=4.0, allow_inf_nan=False)

    @field_validator("safety_factor", mode="before")
    @classmethod
    def reject_boolean_safety_factor(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Safety factor must be numeric.")
        return value

    @model_validator(mode="after")
    def unique_targets(self) -> "AdapterAllocationRequest":
        if len({target.name.strip() for target in self.targets}) != len(self.targets):
            raise ValueError("Target names must be unique.")
        if self.minimum_rank > self.preferred_rank:
            raise ValueError("Minimum rank cannot exceed preferred rank.")
        return self


class ScoreRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row_id: str = Field(min_length=1, max_length=256)
    score: float = Field(allow_inf_nan=False, ge=-1_000_000, le=1_000_000)

    @field_validator("score", mode="before")
    @classmethod
    def reject_boolean_score(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Score must be a finite number.")
        return value


class PairedScoresRequest(_VersionedInput):
    baseline: list[ScoreRow] = Field(min_length=2, max_length=10_000)
    candidate: list[ScoreRow] = Field(min_length=2, max_length=10_000)
    metric: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
    seed: StrictInt = Field(default=0, ge=0, le=2**63 - 1)
    replicates: StrictInt = Field(default=1_000, ge=100, le=5_000)
    confidence_level: float = Field(default=0.95, ge=0.5, le=0.999, allow_inf_nan=False)
    higher_is_better: StrictBool = True

    @field_validator("confidence_level", mode="before")
    @classmethod
    def reject_boolean_confidence_level(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Confidence level must be numeric.")
        return value


class MeasuredTrialInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    config: dict[str, Any] = Field(min_length=1, max_length=32)
    metrics: dict[str, float] = Field(min_length=1, max_length=3)

    @field_validator("config")
    @classmethod
    def bound_config_values(cls, value: dict[str, Any]) -> dict[str, Any]:
        if len(value) > 32:
            raise ValueError("Trial configurations may contain at most 32 settings.")
        for key, item in value.items():
            if not isinstance(key, str) or not key or len(key) > 100:
                raise ValueError("Trial configuration keys must be non-empty strings up to 100 characters.")
            if type(item) not in {str, int, float, bool}:
                raise ValueError("Trial configurations may contain only JSON scalar values.")
            if isinstance(item, str) and len(item) > 256:
                raise ValueError("Trial configuration strings may contain at most 256 characters.")
            if type(item) is int and not -(2**63) <= item <= 2**63 - 1:
                raise ValueError("Trial configuration integers must fit signed 64-bit bounds.")
            if isinstance(item, float) and (item != item or item in {float("inf"), float("-inf")}):
                raise ValueError("Trial configuration numbers must be finite.")
        return value

    @field_validator("metrics", mode="before")
    @classmethod
    def validate_supported_metrics(cls, value: Any) -> Any:
        supported = {"tokens_per_second", "peak_memory_gb", "quality_score"}
        if not isinstance(value, dict) or not value or len(value) > 3:
            raise ValueError("Trials must contain one to three supported measured metrics.")
        if set(value) - supported:
            raise ValueError("Supported metrics are tokens_per_second, peak_memory_gb, and quality_score.")
        for metric_value in value.values():
            if isinstance(metric_value, bool) or not isinstance(metric_value, (int, float)):
                raise ValueError("Measured trial metrics must be numeric and finite.")
        return value


class RankMeasuredTrialsRequest(_VersionedInput):
    trials: list[MeasuredTrialInput] = Field(min_length=1, max_length=64)
    priority: Literal["balanced", "speed", "quality", "memory"] = "balanced"
    target_tps: float | None = Field(default=None, ge=0, le=100_000, allow_inf_nan=False)
    max_memory_gb: float | None = Field(default=None, gt=0, le=1_000_000, allow_inf_nan=False)
    min_quality_score: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    max_evaluations: StrictInt = Field(default=64, ge=1, le=64)

    @field_validator("target_tps", "max_memory_gb", "min_quality_score", mode="before")
    @classmethod
    def reject_boolean_limits(cls, value: Any) -> Any:
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError("Search constraints must be finite numeric values.")
        return value

    @model_validator(mode="after")
    def budget_covers_all_measured_trials(self) -> "RankMeasuredTrialsRequest":
        if self.max_evaluations < len(self.trials):
            raise ValueError("max_evaluations must be at least the number of supplied measured trials.")
        return self


def _workspace_file(root: Path, raw: str, *, suffix: str = ".jsonl") -> Path:
    if not raw.startswith("data/"):
        raise ValueError("Dataset paths must be workspace-relative paths under data/.")
    try:
        path = resolve_workspace_input(raw, root, "Dataset path")
    except ValueError as exc:
        raise ValueError(str(exc)) from None
    if not path.is_file() or path.suffix.lower() != suffix:
        raise ValueError(f"Path must refer to a workspace {suffix} file.")
    return path


def _tokenizer_path(root: Path, raw: str) -> Path:
    if not raw.startswith("models/"):
        raise ValueError("Tokenizer path must be workspace-relative and inside models/.")
    try:
        path = resolve_workspace_input(raw, root, "Tokenizer path")
    except ValueError as exc:
        raise ValueError(str(exc)) from None
    if not path.is_dir():
        raise ValueError("Tokenizer path must refer to an existing local model directory.")
    return path


def _tokenizer_tree_fingerprint(path: Path, *, maximum_bytes: int = 256 * 1024 * 1024) -> str:
    """Hash a small, local, symlink-free tokenizer tree before invoking Transformers."""
    digest = hashlib.sha256()
    total_bytes = 0
    entries: list[tuple[str, Path, int]] = []
    for current, directories, filenames in os.walk(path, followlinks=False):
        current_path = Path(current)
        directories[:] = sorted(directories)
        for name in tuple(directories):
            child = current_path / name
            metadata = child.lstat()
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
                raise ValueError("Tokenizer directories must not contain links or special files.")
        for name in sorted(filenames):
            child = current_path / name
            metadata = child.lstat()
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
                raise ValueError("Tokenizer files must be regular files without links.")
            total_bytes += metadata.st_size
            if total_bytes > maximum_bytes or len(entries) >= 1024:
                raise ValueError("Tokenizer files exceed the bounded local asset limit.")
            entries.append((child.relative_to(path).as_posix(), child, metadata.st_size))
    for relative, child, expected_size in sorted(entries):
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        try:
            with open_regular_file(child) as stream:
                initial = os.fstat(stream.fileno())
                other_bytes = total_bytes - expected_size
                if not stat.S_ISREG(initial.st_mode) or initial.st_size > maximum_bytes - other_bytes:
                    raise ValueError("Tokenizer files exceed the bounded local asset limit.")
                bytes_read = 0
                while chunk := stream.read(64 * 1024):
                    bytes_read += len(chunk)
                    if other_bytes + bytes_read > maximum_bytes:
                        raise ValueError("Tokenizer files exceed the bounded local asset limit.")
                    digest.update(chunk)
                final = os.fstat(stream.fileno())
                if (initial.st_dev, initial.st_ino, initial.st_size, initial.st_mtime_ns) != (
                    final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns
                ) or bytes_read != initial.st_size:
                    raise ValueError("Tokenizer files changed while being fingerprinted.")
        except (OSError, ValueError) as exc:
            if isinstance(exc, ValueError) and "bounded" in str(exc):
                raise
            raise ValueError("Tokenizer files could not be read safely.") from exc
        digest.update(b"\0")
    if not entries:
        raise ValueError("Tokenizer directory contains no files.")
    return digest.hexdigest()


def _load_local_tokenizer(path: Path) -> Any:
    """Load a user-selected tokenizer offline, without allowing repository code."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ValueError("Install the training extra to tokenize local datasets.") from exc
    try:
        return AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
    except Exception as exc:  # tokenizer diagnostics may echo source text or local paths.
        raise ValueError(f"The local tokenizer could not be loaded ({type(exc).__name__}).") from None


def _copy_and_publish(staged: Path, destination: Path) -> None:
    """Atomically publish a completed staged output without overwriting a file."""
    try:
        os.link(staged, destination, follow_symlinks=False)
    except FileExistsError:
        raise ValueError("Output path already exists; choose a new output file.") from None
    except OSError as exc:
        raise ValueError("Tokenized output could not be published safely.") from exc
    try:
        os.unlink(staged)
    except OSError:
        # The hard-linked destination is complete and valid; a stale private
        # staging name is a cleanup issue, not a failed dataset operation.
        pass


def tokenize_workspace_dataset(
    *,
    root: Path,
    source_path: str,
    tokenizer_path: str,
    output_path: str,
    text_field: str = "text",
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    max_bytes: int = DEFAULT_PREPARATION_MAX_BYTES,
    max_rows: int = DEFAULT_PREPARATION_MAX_ROWS,
    max_line_bytes: int = DEFAULT_PREPARATION_MAX_LINE_BYTES,
    add_special_tokens: bool = True,
) -> dict[str, Any]:
    """Tokenize a workspace dataset into a new, privacy-preserving JSONL file."""
    source = _workspace_file(root, source_path)
    tokenizer_dir = _tokenizer_path(root, tokenizer_path)
    destination, available = resolve_workspace_output_path(
        output_path, root, allow_existing_output=True, return_availability=True
    )
    if not destination.is_relative_to(root) or destination.suffix.lower() != ".jsonl":
        raise ValueError("Output path must be a workspace-relative .jsonl file.")
    if not output_path.startswith("data/"):
        raise ValueError("Output path must be inside workspace data/.")
    if not available:
        raise ValueError("Output path already exists; choose a new output file.")
    if source.resolve() == destination.resolve(strict=False):
        raise ValueError("Output path must differ from the source dataset.")
    fingerprint_before = _tokenizer_tree_fingerprint(tokenizer_dir)
    tokenizer = _load_local_tokenizer(tokenizer_dir)
    fingerprint_after = _tokenizer_tree_fingerprint(tokenizer_dir)
    if fingerprint_before != fingerprint_after:
        raise ValueError("Tokenizer files changed while they were being loaded.")

    temporary_name: str | None = None
    try:
        with open_regular_file(source) as source_stream:
            initial = os.fstat(source_stream.fileno())
            with tempfile.NamedTemporaryFile(
                mode="w+b", prefix=f".{destination.name}.", suffix=".tmp",
                dir=destination.parent, delete=False,
            ) as output_stream:
                temporary_name = output_stream.name
                manifest = prepare_tokenized_jsonl(
                    source_stream,
                    output_stream,
                    tokenizer=tokenizer,
                    tokenizer_fingerprint=fingerprint_after,
                    text_field=text_field,
                    max_sequence_length=max_sequence_length,
                    max_total_tokens=max_total_tokens,
                    max_output_bytes=max_output_bytes,
                    max_bytes=max_bytes,
                    max_rows=max_rows,
                    max_line_bytes=max_line_bytes,
                    add_special_tokens=add_special_tokens,
                )
                output_stream.flush()
                os.fsync(output_stream.fileno())
            final = os.fstat(source_stream.fileno())
            if (initial.st_dev, initial.st_ino, initial.st_size, initial.st_mtime_ns) != (
                final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns
            ):
                raise ValueError("Dataset changed during tokenization; no output was published.")
        _copy_and_publish(Path(temporary_name), destination)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except OSError:
                pass
    return {
        "schema_version": 1,
        "operation": "tokenize-local-dataset",
        "source_path": source.relative_to(root).as_posix(),
        "tokenizer_path": tokenizer_dir.relative_to(root).as_posix(),
        "output_path": destination.relative_to(root).as_posix(),
        "manifest": manifest,
        "scope": {
            "files_written": True,
            "network_accessed": False,
            "remote_code_executed": False,
            "model_weights_loaded": False,
            "training_started": False,
            "source_text_returned": False,
            "output_overwritten": False,
        },
    }


def _rank_measured_trials(request: RankMeasuredTrialsRequest) -> dict[str, Any]:
    measured_by_config: dict[str, dict[str, float]] = {}
    candidates: list[dict[str, str | int | float | bool]] = []
    for trial in request.trials:
        if not trial.config:
            raise ValueError("Each measured trial must include a non-empty configuration.")
        canonical = json.dumps(trial.config, sort_keys=True, separators=(",", ":"))
        if canonical in measured_by_config:
            raise ValueError("Measured trials must have unique configurations.")
        measured_by_config[canonical] = trial.metrics
        candidates.append(trial.config)

    def evaluate(config: dict[str, Any], _budget: Any) -> dict[str, float]:
        return measured_by_config[json.dumps(config, sort_keys=True, separators=(",", ":"))]

    result = search_configurations(
        candidates,
        evaluate,
        priority=request.priority,
        target_tps=request.target_tps,
        max_memory_gb=request.max_memory_gb,
        min_quality_score=request.min_quality_score,
        max_evaluations=request.max_evaluations,
    ).to_dict()
    return {
        "schema_version": 1,
        "ranking": result,
        "scope": {
            "measurements_supplied_by_caller": True,
            "new_benchmark_runs": 0,
            "training_started": False,
            "inference_started": False,
        },
    }


@router.post("/dataset/splits")
def create_split_manifest(request: SplitManifestRequest) -> dict[str, Any]:
    root = active_workspace_root().resolve()
    try:
        candidate = _workspace_file(root, request.path)
        with open_regular_file(candidate) as stream:
            manifest = create_jsonl_split_manifest(
                stream,
                seed=request.seed,
                ratios=request.ratios.model_dump() if request.ratios else None,
                label_field=request.label_field,
                group_field=request.group_field,
                max_bytes=request.max_bytes,
                max_rows=request.max_rows,
                max_line_bytes=request.max_line_bytes,
            )
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {
        "schema_version": 1,
        "manifest": manifest,
        "scope": {
            "files_written": False,
            "dataset_values_returned": False,
            "model_loaded": False,
        },
    }


@router.post("/dataset/tokenize", status_code=201)
def tokenize_dataset(request: TokenizeDatasetRequest) -> dict[str, Any]:
    try:
        result = tokenize_workspace_dataset(root=active_workspace_root().resolve(), **request.model_dump(exclude={"schema_version"}))
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return result


@router.post("/adapters/allocate")
def allocate_adapter(request: AdapterAllocationRequest) -> dict[str, Any]:
    try:
        plan = plan_adapter_allocation(
            [AdapterTargetShape(**target.model_dump()) for target in request.targets],
            request.remaining_memory_bytes,
            minimum_rank=request.minimum_rank,
            preferred_rank=request.preferred_rank,
            parameter_bytes=request.parameter_bytes,
            gradient_bytes=request.gradient_bytes,
            optimizer_state_bytes=request.optimizer_state_bytes,
            safety_factor=request.safety_factor,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {
        "schema_version": 1,
        "plan": plan_to_dict(plan),
        "scope": {"files_written": False, "model_weights_loaded": False, "training_started": False},
    }


def plan_to_dict(plan: Any) -> dict[str, Any]:
    return {
        "status": plan.status,
        "selected_rank": plan.selected_rank,
        "minimum_rank": plan.minimum_rank,
        "preferred_rank": plan.preferred_rank,
        "remaining_memory_bytes": plan.remaining_memory_bytes,
        "target_names": list(plan.target_names),
        "rank_estimates": [vars(estimate) for estimate in plan.rank_estimates],
        "assumptions": list(plan.assumptions),
    }


@router.post("/evaluation/paired-scores")
def compare_paired_score_rows(request: PairedScoresRequest) -> dict[str, Any]:
    try:
        report = compare_paired_scores(
            [(row.row_id, row.score) for row in request.baseline],
            [(row.row_id, row.score) for row in request.candidate],
            metric=request.metric,
            seed=request.seed,
            replicates=request.replicates,
            confidence_level=request.confidence_level,
            higher_is_better=request.higher_is_better,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {"schema_version": 1, "comparison": report}


@router.post("/optimizer/rank-measured-trials")
def rank_measured_trials(request: RankMeasuredTrialsRequest) -> dict[str, Any]:
    try:
        return _rank_measured_trials(request)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
