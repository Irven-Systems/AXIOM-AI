"""HTTP routes for local autonomous training experiments."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, StrictInt, StrictStr, field_validator

from kriya.core import autonomous_training as autonomous_core
from kriya.core.autonomous_training import AutonomousTrainingRequest
from kriya.core.training_preflight import resolve_workspace_input
from kriya.core.workspace_context import active_workspace_root

router = APIRouter(prefix="/api/autonomous-experiments", tags=["autonomous-training"])

_EXPERIMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_OBJECTIVES = {"accuracy", "quality", "speed", "balanced"}
_METRIC_FIELDS = {
    "quality_score",
    "quality_standard_error",
    "tokens_per_second",
    "training_seconds",
    "validation_seconds",
    "peak_memory_gb",
    "training_tokens",
}
_MEMORY_BYTES_FIELDS = {
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "device_used_bytes",
    "device_total_bytes",
    "process_peak_rss_bytes",
    "allocated_bytes_at_end",
    "driver_allocated_bytes_at_end",
}
_CONFIG_FIELDS = {"lora_rank", "learning_rate"}
_REQUEST_NUMERIC_FIELDS = {
    "time_budget_seconds",
    "memory_budget_bytes",
    "max_steps",
    "max_trials",
    "sequence_length",
    "seed",
}


def _relative_path_value(value: str, label: str) -> str:
    """Reject non-relative and traversal paths before touching the filesystem."""
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > 4096
        or value.startswith(("/", "~"))
        or "\\" in value
        or "\x00" in value
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        raise ValueError(f"{label} must be a workspace-relative path.")
    parts = value.split("/")
    if (
        any(part in {"", ".", ".."} for part in parts)
        or (len(parts[0]) >= 2 and parts[0][1] == ":")
    ):
        raise ValueError(f"{label} must be a safe workspace-relative path.")
    return value


def _workspace_root() -> Path:
    """Return the selected workspace only when it is a canonical directory."""
    try:
        root = Path(active_workspace_root())
        resolved = root.resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError):
        raise HTTPException(status_code=400, detail="The selected workspace is unavailable.") from None
    if root != resolved or not resolved.is_dir():
        raise HTTPException(status_code=400, detail="The selected workspace is unavailable.")
    return resolved


class AutonomousExperimentCreateRequest(BaseModel):
    """Strict, bounded HTTP/MCP request shape for one local experiment."""

    model_config = {"extra": "forbid"}

    model_path: StrictStr = Field(min_length=1, max_length=4096)
    dataset_path: StrictStr = Field(min_length=1, max_length=4096)
    output_dir: StrictStr | None = Field(default=None, min_length=1, max_length=4096)
    objective: Literal["accuracy", "quality", "speed", "balanced"] = "accuracy"
    time_budget_seconds: StrictInt = Field(default=3600, ge=15, le=7 * 24 * 60 * 60)
    memory_budget_bytes: StrictInt | None = Field(default=None, ge=256 * 1024 * 1024, le=2**63 - 1)
    max_steps: StrictInt = Field(default=12, ge=1, le=1000)
    max_trials: StrictInt = Field(default=6, ge=2, le=12)
    sequence_length: StrictInt = Field(default=128, ge=32, le=2048)
    text_field: StrictStr = Field(default="text", min_length=1, max_length=64)
    seed: StrictInt = Field(default=1729, ge=0, le=2**31 - 1)
    experiment_id: StrictStr | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

    @field_validator("model_path", "dataset_path", "output_dir")
    @classmethod
    def validate_relative_paths(cls, value: str | None, info):
        if value is None:
            return None
        return _relative_path_value(value, info.field_name.replace("_", " ").capitalize())

    @field_validator("text_field")
    @classmethod
    def validate_text_field_name(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", value):
            raise ValueError("Text field must be a simple JSON field name.")
        return value

    def to_core_request(self) -> AutonomousTrainingRequest:
        return AutonomousTrainingRequest(**self.model_dump())


def validate_request_paths(request: AutonomousExperimentCreateRequest, root: Path) -> None:
    """Resolve existing inputs without following workspace symlinks and guard output parents."""
    try:
        model = resolve_workspace_input(request.model_path, root, "Model path")
        dataset = resolve_workspace_input(request.dataset_path, root, "Dataset path")
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(status_code=422, detail="Model and dataset paths must resolve inside the selected workspace.") from None
    if not model.is_dir():
        raise HTTPException(status_code=422, detail="Model path must name a local model directory.")
    if not dataset.is_file() or dataset.suffix.lower() != ".jsonl":
        raise HTTPException(status_code=422, detail="Dataset path must name a local JSONL file.")

    if request.output_dir is None:
        return
    parts = request.output_dir.split("/")
    if parts[0] == ".kriya":
        raise HTTPException(status_code=422, detail="Output directory must be outside KRIYA's private metadata directory.")
    current = root
    for index, part in enumerate(parts):
        current = current / part
        is_junction = getattr(current, "is_junction", lambda: False)
        if current.is_symlink() or is_junction():
            raise HTTPException(status_code=422, detail="Output directory cannot contain symbolic links or junctions.")
        if current.exists() and index < len(parts) - 1 and not current.is_dir():
            raise HTTPException(status_code=422, detail="Output directory parents must be directories.")
    try:
        if not current.resolve(strict=False).is_relative_to(root):
            raise HTTPException(status_code=422, detail="Output directory must stay inside the selected workspace.")
    except (OSError, RuntimeError):
        raise HTTPException(status_code=422, detail="Output directory could not be inspected safely.") from None


def _safe_relative_path(value: Any, root: Path) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        path = Path(value)
        if path.is_absolute():
            path = path.relative_to(root)
        return _relative_path_value(path.as_posix(), "Artifact path")
    except (OSError, ValueError):
        return None


def _safe_number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _safe_metrics(value: Any) -> dict[str, int | float]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, int | float] = {}
    for key in sorted(_METRIC_FIELDS):
        number = _safe_number(value.get(key))
        if number is not None:
            result[key] = number
    return result


def _safe_config(value: Any) -> dict[str, int | float]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, int | float] = {}
    for key in sorted(_CONFIG_FIELDS):
        number = _safe_number(value.get(key))
        if number is not None:
            result[key] = number
    return result


def _safe_memory_measurement(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, Any] = {}
    for key in sorted(_MEMORY_BYTES_FIELDS):
        number = value.get(key)
        if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
            result[key] = number
    device = value.get("device")
    if isinstance(device, str) and re.fullmatch(r"(?:cpu|mps|cuda)(?::[0-9]{1,2})?", device):
        result["device"] = device
    source = value.get("source")
    if isinstance(source, str) and source in {
        "torch.cuda allocator high-water marks",
        "torch.mps current counters; peak unavailable",
        "resource.getrusage process peak RSS; not device memory",
        "process peak RSS unavailable on this platform",
        "unavailable",
    }:
        result["source"] = source
    if value.get("device_source") == "torch.cuda.mem_get_info at training end":
        result["device_source"] = "torch.cuda.mem_get_info at training end"
    return result


def _safe_stage(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    result: dict[str, Any] = {}
    fidelity = value.get("fidelity_steps")
    if isinstance(fidelity, int) and not isinstance(fidelity, bool) and fidelity >= 0:
        result["fidelity_steps"] = fidelity
    resumed = value.get("resumed")
    if isinstance(resumed, bool):
        result["resumed"] = resumed
    validation = _safe_metrics(value.get("validation_metrics"))
    if validation:
        result["validation_metrics"] = validation
    training = value.get("training_measurements")
    if isinstance(training, dict):
        metrics = _safe_metrics(training)
        if metrics:
            result["training_measurements"] = metrics
        memory = _safe_memory_measurement(training.get("memory"))
        if memory:
            result["memory_measurement"] = memory
    checkpoint = value.get("checkpoint")
    if isinstance(checkpoint, dict):
        safe_checkpoint: dict[str, Any] = {}
        completed_steps = checkpoint.get("completed_steps")
        if isinstance(completed_steps, int) and not isinstance(completed_steps, bool) and completed_steps >= 0:
            safe_checkpoint["completed_steps"] = completed_steps
        device = checkpoint.get("device")
        if isinstance(device, str) and re.fullmatch(r"(?:cpu|mps|cuda)(?::[0-9]{1,2})?", device):
            safe_checkpoint["device"] = device
        continued = checkpoint.get("continued_from_existing")
        if isinstance(continued, bool):
            safe_checkpoint["continued_from_existing"] = continued
        digest = checkpoint.get("state_sha256")
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
            safe_checkpoint["state_sha256"] = digest
        if safe_checkpoint:
            result["checkpoint"] = safe_checkpoint
    admission = _safe_compute_admission(value.get("compute_admission"))
    if admission.get("stages"):
        result["compute_admission"] = admission["stages"]
    return result or None


def _safe_resource_budget(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    allowed = {
        "time_budget_seconds",
        "elapsed_seconds",
        "measured_training_seconds",
        "search_and_evaluation_overhead_seconds",
        "memory_budget_bytes",
    }
    result: dict[str, Any] = {}
    for key in sorted(allowed):
        number = _safe_number(value.get(key))
        if number is not None and number >= 0:
            result[key] = number
    estimate = value.get("estimated_memory")
    if isinstance(estimate, dict):
        safe_estimate: dict[str, Any] = {}
        for key in (
            "estimated_peak_bytes",
            "model_weight_bytes",
            "activation_bytes",
            "conservative_upper_bound_bytes",
            "calibration_sample_count",
        ):
            number = _safe_number(estimate.get(key))
            if number is not None and number >= 0:
                safe_estimate[key] = number
        calibration = estimate.get("calibration_status")
        if isinstance(calibration, str):
            if calibration.startswith("calibrated_exact_hardware_config"):
                safe_estimate["calibration_status"] = "calibrated_exact_hardware_config"
            elif calibration.startswith("out_of_distribution"):
                safe_estimate["calibration_status"] = "out_of_distribution"
            elif calibration.startswith("unavailable"):
                safe_estimate["calibration_status"] = "uncalibrated_or_unavailable"
        kind = estimate.get("kind")
        if kind in {"uncalibrated_estimate", "calibrated_estimate", "unavailable"}:
            safe_estimate["kind"] = kind
        if safe_estimate:
            result["memory_estimate"] = safe_estimate
    return result


def _safe_compute_admission(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, Any] = {}
    mode = value.get("mode")
    if mode in {"durable_local_lease", "not_admitted_unknown_capacity"}:
        result["mode"] = mode
    admitted = value.get("admitted")
    if isinstance(admitted, bool):
        result["admitted"] = admitted
    backend = value.get("trainer_backend")
    if backend in {"cpu", "cuda", "mps", "unavailable"}:
        result["trainer_backend"] = backend
    device_id = value.get("device_id")
    if isinstance(device_id, str) and re.fullmatch(r"(?:cpu|mps|cuda:[0-9]{1,2})", device_id):
        result["device_id"] = device_id
    scope = value.get("measurement_scope")
    if scope in {"device-wide", "system-wide", "capacity-only", "process-only", "unknown"}:
        result["measurement_scope"] = scope
    source = value.get("measurement_source")
    if source in {"psutil.virtual_memory", "os.sysconf", "torch.cuda.device_properties+mem_get_info"}:
        result["measurement_source"] = source
    for key in ("capacity_bytes", "free_bytes_at_preflight", "reservation_bytes", "lease_ttl_seconds", "reconciled_stale_leases"):
        number = value.get(key)
        if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
            result[key] = number
    unified = value.get("shared_unified_memory")
    if isinstance(unified, bool):
        result["shared_unified_memory"] = unified
    stages: dict[str, Any] = {}
    for name in ("training", "validation", "finalization", "final_validation", "adapter_reload", "held_out_test"):
        stage = value.get(name)
        if not isinstance(stage, dict):
            continue
        safe_stage: dict[str, Any] = {}
        stage_admitted = stage.get("admitted")
        if isinstance(stage_admitted, bool):
            safe_stage["admitted"] = stage_admitted
        stage_device = stage.get("device_id")
        if isinstance(stage_device, str) and re.fullmatch(r"(?:cpu|mps|cuda:[0-9]{1,2})", stage_device):
            safe_stage["device_id"] = stage_device
        for key in ("reservation_bytes", "free_bytes_at_admission", "queue_position", "waited_ms"):
            number = stage.get(key)
            if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
                safe_stage[key] = number
        if safe_stage:
            stages[name] = safe_stage
    if stages:
        result["stages"] = stages
    return result


def _safe_search_decision(value: Any, *, include_trial_id: bool = True) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    method = value.get("method")
    objective = value.get("objective")
    count = value.get("observation_count")
    if method not in {"grid_seed", "max_distance", "objective_ucb"}:
        return None
    if objective not in {"accuracy", "quality", "speed", "balanced"}:
        return None
    if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= 100_000:
        return None
    result: dict[str, Any] = {"method": method, "objective": objective, "observation_count": count}
    trial_id = value.get("trial_id")
    if include_trial_id and isinstance(trial_id, str) and _EXPERIMENT_ID.fullmatch(trial_id):
        result["trial_id"] = trial_id
    for name in ("predicted_utility", "predicted_uncertainty"):
        number = _safe_number(value.get(name))
        if number is not None and abs(number) <= 1_000_000_000:
            result[name] = number
    return result


def _safe_search_decisions(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    result = []
    for item in value[:12]:
        safe = _safe_search_decision(item)
        if safe is not None and "trial_id" in safe:
            result.append(safe)
    return result


def _safe_trial(value: Any, root: Path) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    result: dict[str, Any] = {}
    trial_id = value.get("id")
    if isinstance(trial_id, str) and _EXPERIMENT_ID.fullmatch(trial_id):
        result["id"] = trial_id
    status = value.get("status")
    if isinstance(status, str) and status in {"pending", "running", "promoted", "completed", "failed", "cancelled", "rejected"}:
        result["status"] = status
    for key in ("created_at", "updated_at", "started_at", "finished_at"):
        item = value.get(key)
        if isinstance(item, str) and len(item) <= 64 and not any(ord(ch) < 32 or ord(ch) == 127 for ch in item):
            result[key] = item
    for key in ("fidelity_steps", "completed_steps"):
        number = value.get(key)
        if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
            result[key] = number
    config = _safe_config(value.get("config"))
    if config:
        result["config"] = config
    selection = _safe_search_decision(value.get("selection"), include_trial_id=False)
    if selection:
        result["search_selection"] = selection
    metrics = _safe_metrics(value.get("metrics"))
    if metrics:
        result["metrics"] = metrics
    if "status" in result:
        result["decision"] = result["status"]
    for field in ("promotion_reason", "rejection_reason", "selection_reason"):
        reason = value.get(field)
        if isinstance(reason, str) and reason in {
            "top measured validation quality/speed under stage-one fidelity",
            "selected fidelity already reached",
            "not promoted by measured validation frontier",
            "measured Pareto candidate ranked within promotion slots and projected cost fits budget",
            "not promoted because measured stage resource cost is incomplete",
            "not promoted because measured projected fidelity cost exceeds remaining budget",
            "not promoted because objective rank is below the measured Pareto promotion slots",
            "rejected because measured validation and resource metrics place it below the Pareto frontier",
            "Measured validation Pareto/objective ranking selected another candidate.",
        }:
            result["decision_reason"] = reason
            break
    selection_status = value.get("selection_status")
    if selection_status in {"selected", "not_selected"}:
        result["selection_status"] = selection_status
    training_result = value.get("training_result")
    if isinstance(training_result, dict):
        measurements = training_result.get("training_measurements")
        if isinstance(measurements, dict):
            memory = _safe_memory_measurement(measurements.get("memory"))
            if memory:
                result["memory_measurement"] = memory
    raw_stages = value.get("stage_records")
    if isinstance(raw_stages, list):
        stages = [_safe_stage(item) for item in raw_stages[:4]]
        result["stages"] = [item for item in stages if item is not None]
    artifact = _safe_relative_path(value.get("adapter_path") or value.get("artifact_path"), root)
    if artifact:
        result["artifact_path"] = artifact
    return result or None


def safe_experiment_summary(record: Any, workspace_root: Path) -> dict[str, Any] | None:
    """Return a bounded workspace-relative summary with no raw reports or error text."""
    if not isinstance(record, dict):
        return None
    root = Path(workspace_root).resolve(strict=True)
    experiment = record.get("experiment") if isinstance(record.get("experiment"), dict) else record
    report = record.get("report") if isinstance(record.get("report"), dict) else {}
    if not report and isinstance(experiment.get("report"), dict):
        report = experiment["report"]
    if not report and isinstance(record.get("safe_report"), dict):
        report = record["safe_report"]
    request = record.get("request") if isinstance(record.get("request"), dict) else experiment
    result: dict[str, Any] = {}

    experiment_id = experiment.get("id") or experiment.get("experiment_id") or record.get("experiment_id")
    if isinstance(experiment_id, str) and _EXPERIMENT_ID.fullmatch(experiment_id):
        result["id"] = experiment_id
    status = experiment.get("status") or record.get("status")
    if isinstance(status, str) and status in {"created", "queued", "running", "paused", "completed", "failed", "cancelled"}:
        result["status"] = status
    pause_requested = experiment.get("pause_requested", record.get("pause_requested"))
    if isinstance(pause_requested, bool):
        result["pause_requested"] = pause_requested
    for key in ("created_at", "updated_at", "started_at", "finished_at"):
        item = experiment.get(key)
        if isinstance(item, str) and len(item) <= 64:
            result[key] = item
    version = experiment.get("version")
    if isinstance(version, int) and not isinstance(version, bool) and version > 0:
        result["version"] = version

    safe_request: dict[str, Any] = {}
    objective = request.get("objective")
    if objective in _OBJECTIVES:
        safe_request["objective"] = objective
    for key in _REQUEST_NUMERIC_FIELDS:
        item = request.get(key)
        if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
            safe_request[key] = item
    text_field = request.get("text_field")
    if isinstance(text_field, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", text_field):
        safe_request["text_field"] = text_field
    for key in ("model_path", "dataset_path", "output_dir"):
        path = _safe_relative_path(request.get(key), root)
        if path:
            safe_request[key] = path
    if safe_request:
        result["request"] = safe_request
        result.setdefault("objective", safe_request.get("objective"))

    selected_trial_id = report.get("selected_trial_id") or experiment.get("selected_trial_id")
    if isinstance(selected_trial_id, str) and _EXPERIMENT_ID.fullmatch(selected_trial_id):
        result["selected_trial_id"] = selected_trial_id
    config = _safe_config(report.get("selected_config") or experiment.get("selected_config"))
    if config:
        result["selected_config"] = config
    for source, target in (
        ("selected_validation_metrics", "selected_validation_metrics"),
        ("held_out_test_metrics", "held_out_test_metrics"),
    ):
        metrics = _safe_metrics(report.get(source) or experiment.get(source))
        if metrics:
            result[target] = metrics
    candidate_count = report.get("candidate_count", experiment.get("candidate_count"))
    if isinstance(candidate_count, int) and not isinstance(candidate_count, bool) and candidate_count >= 0:
        result["candidate_count"] = candidate_count
    pareto_ids = report.get("pareto_trial_ids") or experiment.get("pareto_trial_ids")
    if isinstance(pareto_ids, list):
        result["pareto_trial_ids"] = [item for item in pareto_ids if isinstance(item, str) and _EXPERIMENT_ID.fullmatch(item)][:12]
    search_decisions = _safe_search_decisions(report.get("search_decisions"))
    if search_decisions:
        result["search_decisions"] = search_decisions
    resource_budget = _safe_resource_budget(report.get("resource_budget") or experiment.get("resource_budget"))
    if resource_budget:
        result["resource_budget"] = resource_budget
    compute_admission = _safe_compute_admission(report.get("compute_admission") or experiment.get("compute_admission"))
    if compute_admission:
        result["compute_admission"] = compute_admission
    artifact = report.get("adapter") if isinstance(report.get("adapter"), dict) else {}
    artifact_path = _safe_relative_path(
        artifact.get("path") or experiment.get("output_dir") or experiment.get("adapter_path"), root
    )
    if artifact_path:
        result["artifact_path"] = artifact_path
    raw_hashes = artifact.get("sha256")
    if isinstance(raw_hashes, dict):
        hashes = {
            name: digest
            for name, digest in raw_hashes.items()
            if isinstance(name, str)
            and re.fullmatch(r"[A-Za-z0-9._-]{1,128}", name)
            and isinstance(digest, str)
            and re.fullmatch(r"[0-9a-f]{64}", digest)
        }
        if hashes:
            result["artifact_sha256"] = dict(sorted(hashes.items()))

    raw_trials = (
        record.get("trials")
        or record.get("trial_records")
        or experiment.get("trials")
        or experiment.get("trial_records")
        or report.get("trials")
        or report.get("trial_records")
    )
    if isinstance(raw_trials, list):
        trials = [_safe_trial(item, root) for item in raw_trials[:12]]
        safe_trials = [item for item in trials if item is not None]
        pareto_set = set(result.get("pareto_trial_ids", []))
        for trial in safe_trials:
            trial["is_pareto"] = trial.get("id") in pareto_set
        result["trials"] = safe_trials
    return result


def _core_request(request: AutonomousExperimentCreateRequest, root: Path) -> AutonomousTrainingRequest:
    validate_request_paths(request, root)
    return request.to_core_request()


@router.post("", status_code=202)
def start_autonomous_experiment(request: AutonomousExperimentCreateRequest) -> dict[str, Any]:
    root = _workspace_root()
    core_request = _core_request(request, root)
    try:
        record = autonomous_core.start_autonomous_experiment(core_request, workspace_root=root)
    except ValueError:
        raise HTTPException(status_code=422, detail="The autonomous experiment request is invalid for this workspace.") from None
    except autonomous_core.AutonomousTrainingError:
        raise HTTPException(status_code=409, detail="The autonomous experiment could not be started in its current state.") from None
    except (OSError, RuntimeError):
        raise HTTPException(status_code=503, detail="The local autonomous training service is unavailable.") from None
    summary = safe_experiment_summary(record, root)
    if summary is None:
        raise HTTPException(status_code=503, detail="The local autonomous training service returned an invalid record.")
    return {"experiment": summary}


def _experiment_operation(operation: str, experiment_id: str) -> tuple[dict[str, Any], Path]:
    if not isinstance(experiment_id, str) or not _EXPERIMENT_ID.fullmatch(experiment_id):
        raise HTTPException(status_code=422, detail="Experiment ID is invalid.")
    root = _workspace_root()
    helper_name = {
        "status": "get_autonomous_experiment",
        "cancel": "cancel_autonomous_experiment",
        "resume": "resume_autonomous_experiment",
    }[operation]
    helper = getattr(autonomous_core, helper_name)
    try:
        record = helper(experiment_id, workspace_root=root)
    except KeyError:
        raise HTTPException(status_code=404, detail="Autonomous experiment was not found in this workspace.") from None
    except ValueError:
        raise HTTPException(status_code=422, detail="The autonomous experiment request is invalid.") from None
    except autonomous_core.AutonomousTrainingError:
        operation_label = {"status": "read", "cancel": "cancelled", "resume": "resumed"}[operation]
        raise HTTPException(status_code=409, detail=f"The autonomous experiment could not be {operation_label} in its current state.") from None
    except (OSError, RuntimeError):
        raise HTTPException(status_code=503, detail="The local autonomous training service is unavailable.") from None
    if record is None:
        raise HTTPException(status_code=404, detail="Autonomous experiment was not found in this workspace.")
    summary = safe_experiment_summary(record, root)
    if summary is None:
        raise HTTPException(status_code=503, detail="The local autonomous training service returned an invalid record.")
    return {"experiment": summary}, root


@router.get("/{experiment_id}")
def autonomous_experiment_status(experiment_id: str) -> dict[str, Any]:
    body, _root = _experiment_operation("status", experiment_id)
    return body


@router.post("/{experiment_id}/cancel")
def cancel_autonomous_experiment(experiment_id: str) -> dict[str, Any]:
    body, _root = _experiment_operation("cancel", experiment_id)
    return body


@router.post("/{experiment_id}/resume", status_code=202)
def resume_autonomous_experiment(experiment_id: str) -> dict[str, Any]:
    body, _root = _experiment_operation("resume", experiment_id)
    return body


__all__ = [
    "AutonomousExperimentCreateRequest",
    "router",
    "safe_experiment_summary",
    "validate_request_paths",
]
