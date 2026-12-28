"""CLI entry points for bounded dataset and training intelligence."""
from __future__ import annotations

import json
from typing import Any

import typer
from pydantic import ValidationError

from kriya.api.intelligence import (
    AdapterAllocationRequest,
    PairedScoresRequest,
    RankMeasuredTrialsRequest,
    SplitManifestRequest,
    TokenizeDatasetRequest,
    _rank_measured_trials,
    plan_to_dict,
    tokenize_workspace_dataset,
)
from kriya.cli.errors import emit_error
from kriya.core.adapter_allocation import AdapterTargetShape, plan_adapter_allocation
from kriya.core.training_preflight import resolve_workspace_input
from kriya.core.workspace_context import active_workspace_root
from kriya.datasets.preparation import create_jsonl_split_manifest
from kriya.evaluation.paired import compare_paired_scores
from kriya.path_safety import open_regular_file

intelligence_app = typer.Typer(
    help="Prepare datasets, plan adapter budgets, compare scores, and rank measured trials.",
    no_args_is_help=True,
)
_MAX_INPUT_JSON_BYTES = 4 * 1024 * 1024


def _read_versioned_json(raw_path: str) -> dict[str, Any]:
    root = active_workspace_root().resolve()
    try:
        path = resolve_workspace_input(raw_path, root, "Input JSON path")
        if not path.is_file() or path.stat().st_size > _MAX_INPUT_JSON_BYTES:
            raise ValueError("Input JSON must be a regular file no larger than 4 MiB.")
        with open_regular_file(path) as stream:
            raw = stream.read(_MAX_INPUT_JSON_BYTES + 1)
            if len(raw) > _MAX_INPUT_JSON_BYTES:
                raise ValueError("Input JSON grew beyond the 4 MiB read limit.")
            payload = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RuntimeError, ValueError) as exc:
        emit_error(str(exc), code="intelligence_input_failed")
    if not isinstance(payload, dict):
        emit_error("Versioned input JSON must contain an object.", code="intelligence_input_invalid")
    if payload.get("schema_version") != 1:
        emit_error("Input JSON must use schema_version 1.", code="intelligence_schema_unsupported")
    return payload


def _json_output(payload: dict[str, Any]) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False, sort_keys=True))


@intelligence_app.command("split-manifest")
def split_manifest(
    path: str = typer.Option(..., "--path", help="Workspace-relative data/*.jsonl source."),
    seed: str = typer.Option("0", "--seed", help="Deterministic split seed."),
    train_ratio: float = typer.Option(0.8, min=0, max=1),
    validation_ratio: float = typer.Option(0.1, min=0, max=1),
    test_ratio: float = typer.Option(0.1, min=0, max=1),
    label_field: str = typer.Option("", "--label-field"),
    group_field: str = typer.Option("", "--group-field"),
    max_mb: int = typer.Option(256, min=1, max=1024),
    max_rows: int = typer.Option(100_000, min=1, max=1_000_000),
    max_line_mb: int = typer.Option(1, min=1, max=16),
) -> None:
    """Create a deterministic split manifest without writing files or returning row values."""
    root = active_workspace_root().resolve()
    try:
        request = SplitManifestRequest(
            schema_version=1,
            path=path,
            seed=seed,
            ratios={"train": train_ratio, "validation": validation_ratio, "test": test_ratio},
            label_field=label_field or None,
            group_field=group_field or None,
            max_bytes=max_mb * 1024 * 1024,
            max_rows=max_rows,
            max_line_bytes=max_line_mb * 1024 * 1024,
        )
        source = resolve_workspace_input(path, root, "Dataset path")
        if not source.is_file() or source.suffix.lower() != ".jsonl":
            raise ValueError("Dataset path must be a workspace data/*.jsonl file.")
        if not path.startswith("data/"):
            raise ValueError("Dataset path must be inside workspace data/.")
        with open_regular_file(source) as stream:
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
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        emit_error(str(exc), code="dataset_split_manifest_failed")
    _json_output({
        "schema_version": 1,
        "manifest": manifest,
        "scope": {"files_written": False, "dataset_values_returned": False},
    })


@intelligence_app.command("tokenize")
def tokenize(
    source_path: str = typer.Option(..., "--source", help="Workspace-relative data/*.jsonl source."),
    tokenizer_path: str = typer.Option(..., "--tokenizer", help="Existing workspace-relative models/ tokenizer directory."),
    output_path: str = typer.Option(..., "--output", help="New workspace-relative data/*.jsonl destination; existing files are never replaced."),
    text_field: str = typer.Option("text", "--text-field"),
    max_sequence_length: int = typer.Option(4096, min=1, max=131_072),
    max_total_tokens: int = typer.Option(16_000_000, min=1, max=100_000_000),
    max_output_mb: int = typer.Option(512, min=1, max=4096),
    max_input_mb: int = typer.Option(256, min=1, max=1024),
    max_rows: int = typer.Option(100_000, min=1, max=1_000_000),
    max_line_mb: int = typer.Option(1, min=1, max=16),
    no_special_tokens: bool = typer.Option(False, "--no-special-tokens"),
) -> None:
    """Tokenize a bounded local dataset; this writes a token-only copy and starts no training."""
    try:
        request = TokenizeDatasetRequest(
            schema_version=1,
            source_path=source_path,
            tokenizer_path=tokenizer_path,
            output_path=output_path,
            text_field=text_field,
            max_sequence_length=max_sequence_length,
            max_total_tokens=max_total_tokens,
            max_output_bytes=max_output_mb * 1024 * 1024,
            max_bytes=max_input_mb * 1024 * 1024,
            max_rows=max_rows,
            max_line_bytes=max_line_mb * 1024 * 1024,
            add_special_tokens=not no_special_tokens,
        )
        if not request.tokenizer_path.startswith("models/") or not request.output_path.startswith("data/"):
            raise ValueError("Tokenizer paths must be under models/ and output paths under data/.")
        result = tokenize_workspace_dataset(
            root=active_workspace_root().resolve(),
            **request.model_dump(exclude={"schema_version"}),
        )
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        emit_error(str(exc), code="dataset_tokenization_failed")
    _json_output(result)


@intelligence_app.command("adapter-plan")
def adapter_plan(
    input_json: str = typer.Option(..., "--input-json", help="Version 1 JSON: targets, remaining_memory_bytes, and optional rank/state settings."),
) -> None:
    """Plan a uniform LoRA rank from caller-supplied target shapes and budget."""
    payload = _read_versioned_json(input_json)
    try:
        request = AdapterAllocationRequest.model_validate(payload)
        result = plan_adapter_allocation(
            [AdapterTargetShape(**target.model_dump()) for target in request.targets],
            request.remaining_memory_bytes,
            minimum_rank=request.minimum_rank,
            preferred_rank=request.preferred_rank,
            parameter_bytes=request.parameter_bytes,
            gradient_bytes=request.gradient_bytes,
            optimizer_state_bytes=request.optimizer_state_bytes,
            safety_factor=request.safety_factor,
        )
    except (ValueError, ValidationError) as exc:
        emit_error(str(exc), code="adapter_allocation_failed")
    _json_output({
        "schema_version": 1,
        "plan": plan_to_dict(result),
        "scope": {"files_written": False, "model_weights_loaded": False, "training_started": False},
    })


@intelligence_app.command("compare-scores")
def compare_scores(
    input_json: str = typer.Option(..., "--input-json", help="Version 1 JSON with baseline, candidate, and paired bootstrap settings."),
) -> None:
    """Compare caller-supplied paired baseline and candidate score rows."""
    payload = _read_versioned_json(input_json)
    try:
        request = PairedScoresRequest.model_validate(payload)
        comparison = compare_paired_scores(
            [(row.row_id, row.score) for row in request.baseline],
            [(row.row_id, row.score) for row in request.candidate],
            metric=request.metric,
            seed=request.seed,
            replicates=request.replicates,
            confidence_level=request.confidence_level,
            higher_is_better=request.higher_is_better,
        )
    except (ValueError, ValidationError) as exc:
        emit_error(str(exc), code="paired_score_comparison_failed")
    _json_output({"schema_version": 1, "comparison": comparison})


@intelligence_app.command("rank-trials")
def rank_trials(
    input_json: str = typer.Option(..., "--input-json", help="Version 1 JSON with caller-measured trial configs and metrics."),
) -> None:
    """Rank caller-measured trials; the command runs no benchmark or training."""
    payload = _read_versioned_json(input_json)
    try:
        request = RankMeasuredTrialsRequest.model_validate(payload)
        result = _rank_measured_trials(request)
    except (ValueError, ValidationError) as exc:
        emit_error(str(exc), code="measured_trial_ranking_failed")
    _json_output(result)
