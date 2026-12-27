"""One local, measured path from model and dataset to a reloadable adapter.

The engine is deliberately local-only. Search candidates run through the same
Transformers + PEFT trainer as ordinary Kriya fine-tuning jobs, and every
decision is written to a SQLite experiment store before the next stage starts.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import queue
import shutil
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace as dataclass_replace
from pathlib import Path
from typing import Any, Iterator, Literal

from kriya.core.fine_tuning_checkpoints import model_tree_fingerprint
from kriya.core.hardware import detect_hardware
from kriya.models.inspector import inspect_model

MAX_AUTONOMOUS_TRIALS = 12
MIN_TIME_BUDGET_SECONDS = 15
MAX_TIME_BUDGET_SECONDS = 7 * 24 * 60 * 60
MIN_MEMORY_BUDGET_BYTES = 256 * 1024 * 1024
MAX_MEMORY_BUDGET_BYTES = 2**63 - 1

_BACKGROUND_RUNS: dict[str, threading.Thread] = {}
_BACKGROUND_RUNS_LOCK = threading.RLock()


class AutonomousTrainingError(RuntimeError):
    """A validated autonomous run could not safely continue."""


@dataclass(frozen=True)
class AutonomousTrainingRequest:
    """Bounded user input for the local autonomous training workflow."""

    model_path: str
    dataset_path: str
    output_dir: str | None = None
    objective: Literal["accuracy", "quality", "speed", "balanced"] = "accuracy"
    time_budget_seconds: int = 3600
    memory_budget_bytes: int | None = None
    max_steps: int = 12
    max_trials: int = 6
    sequence_length: int = 128
    text_field: str = "text"
    seed: int = 1729
    experiment_id: str | None = None


@dataclass(frozen=True)
class _ComputeAdmission:
    cancel_event: Any
    metadata: dict[str, Any]


class _CombinedCancelSignal:
    """Expose the event contract expected by workers for multiple stop causes."""

    def __init__(self, *signals: Any) -> None:
        self._signals = tuple(signal for signal in signals if signal is not None)

    def is_set(self) -> bool:
        return any(bool(signal.is_set()) for signal in self._signals)


@contextmanager
def _compute_admission(
    scheduler: Any | None,
    *,
    device_id: str | None,
    reservation: Any | None,
    profile: dict[str, Any],
    pause_event: Any,
    deadline: float,
) -> Iterator[_ComputeAdmission]:
    """Hold a durable local reservation and forward lease loss to active work."""
    if scheduler is None or device_id is None or reservation is None:
        yield _ComputeAdmission(pause_event, dict(profile))
        return

    from kriya.core.compute_scheduler import discover_device_capacities

    current_observation = next(
        (item for item in discover_device_capacities() if item.device_id == device_id),
        None,
    )
    if (
        current_observation is None
        or not isinstance(current_observation.capacity_bytes, int)
        or isinstance(current_observation.capacity_bytes, bool)
        or not isinstance(current_observation.free_bytes, int)
        or isinstance(current_observation.free_bytes, bool)
        or current_observation.capacity_bytes != profile.get("capacity_bytes")
    ):
        raise AutonomousTrainingError(
            "The selected device no longer has a verified capacity observation; the stage was not started."
        )
    if reservation.total_bytes > current_observation.free_bytes:
        raise AutonomousTrainingError(
            "The memory reservation exceeds currently available device memory; the stage was not started."
        )

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Experiment time budget expired before compute admission.")
    with scheduler.hold(
        device_id,
        reservation,
        timeout_seconds=min(900.0, remaining),
        cancel_event=pause_event,
    ) as lease:
        signal = _CombinedCancelSignal(pause_event, lease.lost_event)
        admitted = _ComputeAdmission(
            signal,
            {
                **profile,
                "admitted": True,
                "device_id": lease.device_id,
                "reservation_bytes": lease.reservation.total_bytes,
                "free_bytes_at_admission": current_observation.free_bytes,
                "queue_position": lease.queue_position,
                "waited_ms": lease.waited_ms,
            },
        )
        try:
            yield admitted
        finally:
            if lease.lost_event.is_set():
                raise InterruptedError(
                    "The durable compute lease was lost; the active stage was stopped for safe resumption."
                )


def _validate_request(request: AutonomousTrainingRequest) -> None:
    if not isinstance(request, AutonomousTrainingRequest):
        raise ValueError("An AutonomousTrainingRequest is required.")
    if request.objective not in {"accuracy", "quality", "speed", "balanced"}:
        raise ValueError("Objective must be accuracy, quality, speed, or balanced.")
    if type(request.time_budget_seconds) is not int or not MIN_TIME_BUDGET_SECONDS <= request.time_budget_seconds <= MAX_TIME_BUDGET_SECONDS:
        raise ValueError(f"Time budget must be between {MIN_TIME_BUDGET_SECONDS} seconds and 7 days.")
    if request.memory_budget_bytes is not None and (
        type(request.memory_budget_bytes) is not int
        or not MIN_MEMORY_BUDGET_BYTES <= request.memory_budget_bytes <= MAX_MEMORY_BUDGET_BYTES
    ):
        raise ValueError("Memory budget must be at least 256 MiB and within signed 64-bit bytes.")
    if type(request.max_steps) is not int or not 1 <= request.max_steps <= 1000:
        raise ValueError("Maximum steps must be an integer from 1 through 1000.")
    if type(request.max_trials) is not int or not 2 <= request.max_trials <= MAX_AUTONOMOUS_TRIALS:
        raise ValueError(f"Maximum trials must be from 2 through {MAX_AUTONOMOUS_TRIALS}.")
    if type(request.sequence_length) is not int or not 32 <= request.sequence_length <= 2048:
        raise ValueError("Sequence length must be an integer from 32 through 2048.")
    if type(request.seed) is not int or not 0 <= request.seed <= 2**31 - 1:
        raise ValueError("Seed must be a non-negative 32-bit integer.")
    for name, value in (("model_path", request.model_path), ("dataset_path", request.dataset_path)):
        if not isinstance(value, str) or not value.strip() or len(value) > 4096:
            raise ValueError(f"{name} must be a non-empty local workspace path.")
    if request.output_dir is not None and (
        not isinstance(request.output_dir, str) or not request.output_dir.strip() or len(request.output_dir) > 4096
    ):
        raise ValueError("Output directory must be a non-empty local workspace path.")


def _relative_path(raw: str, root: Path, label: str) -> str:
    """Normalize an in-workspace path for the existing symlink-safe resolver."""
    if "\\" in raw or "\x00" in raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError(f"{label} must be a safe local workspace path.")
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        try:
            candidate = candidate.relative_to(root)
        except ValueError:
            raise ValueError(f"{label} must stay inside the workspace.") from None
    parts = list(candidate.parts)
    while parts and parts[0] == ".":
        parts.pop(0)
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"{label} must be a safe workspace-relative path.")
    return "/".join(parts)


def _resolve_input(raw: str, root: Path, label: str) -> Path:
    from kriya.core.training_preflight import resolve_workspace_input

    return resolve_workspace_input(_relative_path(raw, root, label), root, label)


def _safe_create_directory(root: Path, relative: str) -> Path:
    current = root
    for part in relative.split("/"):
        if part in {"", ".", ".."}:
            raise ValueError("Output directory path is invalid.")
        current = current / part
        if current.is_symlink() or getattr(current, "is_junction", lambda: False)():
            raise ValueError("Output paths cannot contain symbolic links or junctions.")
        if current.exists() and not current.is_dir():
            raise ValueError("Output path parents must be directories.")
        current.mkdir(mode=0o700, exist_ok=True)
    resolved = current.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError("Output directory escaped the workspace.")
    return resolved


def _ensure_metadata_root(root: Path) -> Path:
    metadata = root / ".kriya"
    if metadata.is_symlink() or getattr(metadata, "is_junction", lambda: False)():
        raise ValueError("Workspace metadata directory cannot be a link.")
    metadata.mkdir(mode=0o700, exist_ok=True)
    if not metadata.is_dir():
        raise ValueError("Workspace metadata path is not a directory.")
    return metadata.resolve(strict=True)


def _candidate_grid(architecture: str | None) -> list[dict[str, Any]]:
    """Generate the deterministic architecture-compatible LoRA search space."""
    model_type = (architecture or "").lower()
    ranks = [2, 4, 8, 16]
    if model_type in {"gpt2", "gpt_neo", "gpt_neox"}:
        ranks = [2, 4, 8]
    rates = [0.0001, 0.0003, 0.0006]
    result: list[dict[str, Any]] = []
    for rank in ranks:
        for rate in rates:
            result.append({"lora_rank": rank, "learning_rate": rate})
    return result


def _candidate_configs(limit: int, architecture: str | None) -> list[dict[str, Any]]:
    """Return the first ``limit`` grid points for callers needing a fixed cap."""
    return _candidate_grid(architecture)[:max(0, limit)]


def _config_key(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _config_distance(left: dict[str, Any], right: dict[str, Any]) -> float:
    rank = abs(math.log2(left["lora_rank"]) - math.log2(right["lora_rank"]))
    rate = abs(math.log10(left["learning_rate"]) - math.log10(right["learning_rate"])) / 3
    return math.sqrt(rank * rank + rate * rate)


def _observation_utility(observation: dict[str, Any], objective: str) -> float | None:
    metrics = observation.get("metrics") if isinstance(observation.get("metrics"), dict) else observation
    quality = metrics.get("quality_score")
    if not isinstance(quality, (int, float)) or isinstance(quality, bool) or not math.isfinite(float(quality)):
        return None
    uncertainty = metrics.get("quality_standard_error")
    error = float(uncertainty) if isinstance(uncertainty, (int, float)) and not isinstance(uncertainty, bool) and math.isfinite(float(uncertainty)) and uncertainty >= 0 else 0.0
    lower_quality = float(quality) - 1.96 * error
    speed = metrics.get("tokens_per_second")
    valid_speed = isinstance(speed, (int, float)) and not isinstance(speed, bool) and math.isfinite(float(speed)) and float(speed) > 0
    memory = metrics.get("peak_memory_gb")
    valid_memory = isinstance(memory, (int, float)) and not isinstance(memory, bool) and math.isfinite(float(memory)) and float(memory) > 0
    if objective == "speed" and valid_speed:
        return math.log1p(float(speed))
    if objective == "balanced":
        speed_term = 0.02 * math.log1p(float(speed)) if valid_speed else 0.0
        memory_term = 0.002 * float(memory) if valid_memory else 0.0
        return lower_quality + speed_term - memory_term
    return lower_quality


def _surrogate_prediction(
    candidate: dict[str, Any],
    observations: list[dict[str, Any]],
    objective: str = "accuracy",
) -> tuple[float, float] | None:
    """Predict measured objective utility with inverse-distance weighting."""
    usable = [
        row for row in observations
        if isinstance(row.get("config"), dict) and _observation_utility(row, objective) is not None
    ]
    if len(usable) < 3:
        return None
    usable.sort(key=lambda row: (_config_key(row["config"]), str(row.get("id", ""))))
    weights = [1.0 / max(0.05, _config_distance(candidate, row["config"])) ** 2 for row in usable]
    total = sum(weights)
    utilities = [float(_observation_utility(row, objective)) for row in usable]
    mean = sum(weight * value for weight, value in zip(weights, utilities)) / total
    variance = sum(weight * (value - mean) ** 2 for weight, value in zip(weights, utilities)) / total
    measurement_noise = 0.0
    if objective in {"accuracy", "quality", "balanced"}:
        measurement_noise = sum(
            weight * (1.96 * float((row.get("metrics") if isinstance(row.get("metrics"), dict) else row).get("quality_standard_error") or 0.0)) ** 2
            for weight, row in zip(weights, usable)
        ) / total
    uncertainty = math.sqrt(max(0.0, variance + measurement_noise) + 1.0 / max(1.0, total))
    return mean, uncertainty


def _choose_next_candidate(
    candidates: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    objective: str = "accuracy",
) -> dict[str, Any]:
    if not candidates:
        raise ValueError("At least one unplanned candidate is required.")
    candidates = sorted(candidates, key=lambda item: (int(item["lora_rank"]), float(item["learning_rate"])))
    usable = [row for row in observations if isinstance(row.get("config"), dict)]
    if not usable:
        return candidates[0]
    # Early trials maximize coverage. Once enough measurements exist, use an
    # objective-aware upper-confidence score over validation and resource data.
    prediction = []
    for candidate in candidates:
        surrogate = _surrogate_prediction(candidate, usable, objective)
        if surrogate is None:
            distance = min(_config_distance(candidate, row["config"]) for row in usable)
            prediction.append((distance, candidate))
        else:
            mean, uncertainty = surrogate
            prediction.append((mean + 1.5 * uncertainty, candidate))
    return max(prediction, key=lambda item: (item[0], -item[1]["lora_rank"], -item[1]["learning_rate"]))[1]


def _append_candidate_plan_entry(
    candidate_plan: list[dict[str, Any]],
    candidate_space: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    *,
    experiment_id: str,
    objective: str,
    warm_start_experiment_ids: list[str],
) -> dict[str, Any] | None:
    """Choose and identify the next candidate without changing prior plan order."""
    planned_keys = {_config_key(item["config"]) for item in candidate_plan}
    available = [item for item in candidate_space if _config_key(item) not in planned_keys]
    if not available:
        return None
    stable_observations = sorted(
        observations,
        key=lambda row: (_config_key(row["config"]) if isinstance(row.get("config"), dict) else "", str(row.get("id", ""))),
    )
    selected = _choose_next_candidate(available, stable_observations, objective)
    prediction = _surrogate_prediction(selected, stable_observations, objective)
    selection_index = len(candidate_plan)
    stable_id = hashlib.sha256(
        f"{experiment_id}\0{selection_index}\0{_config_key(selected)}".encode("utf-8")
    ).hexdigest()[:32]
    return {
        "id": stable_id,
        "config": dict(selected),
        "selection": {
            "method": "objective_ucb" if prediction is not None else ("max_distance" if stable_observations else "grid_seed"),
            "objective": objective,
            "observation_count": len(stable_observations),
            "observation_trial_ids": sorted(str(row["id"]) for row in stable_observations if row.get("id") is not None),
            "warm_start_experiment_ids": sorted(set(warm_start_experiment_ids)),
            "predicted_utility": None if prediction is None else prediction[0],
            "predicted_uncertainty": None if prediction is None else prediction[1],
        },
    }


def _safe_search_decisions(candidate_plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expose concise search evidence without warm-start IDs or observations."""
    result: list[dict[str, Any]] = []
    for item in candidate_plan:
        selection = item.get("selection") if isinstance(item.get("selection"), dict) else None
        if selection is None:
            continue
        row: dict[str, Any] = {
            "trial_id": str(item.get("id")),
            "method": selection.get("method"),
            "objective": selection.get("objective"),
            "observation_count": selection.get("observation_count", 0),
        }
        for name in ("predicted_utility", "predicted_uncertainty"):
            value = selection.get(name)
            row[name] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) else None
        result.append(row)
    return result


def _dominates(left: dict[str, float], right: dict[str, float]) -> bool:
    def numeric(values: dict[str, Any], name: str, fallback: float) -> float:
        value = values.get(name)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) else fallback

    l_quality = numeric(left, "quality_score", -math.inf)
    r_quality = numeric(right, "quality_score", -math.inf)
    l_speed = numeric(left, "tokens_per_second", -math.inf)
    r_speed = numeric(right, "tokens_per_second", -math.inf)
    l_memory = numeric(left, "peak_memory_gb", math.inf)
    r_memory = numeric(right, "peak_memory_gb", math.inf)
    l_time = numeric(left, "training_seconds", math.inf)
    r_time = numeric(right, "training_seconds", math.inf)
    no_worse = l_quality >= r_quality and l_speed >= r_speed and l_memory <= r_memory and l_time <= r_time
    strictly_better = (
        l_quality > r_quality or l_speed > r_speed or l_memory < r_memory or l_time < r_time
    )
    return no_worse and strictly_better


def pareto_frontier(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    feasible = [row for row in rows if row.get("status") in {"completed", "running", "promoted"} and isinstance(row.get("metrics"), dict)]
    return [row for row in feasible if not any(_dominates(other["metrics"], row["metrics"]) for other in feasible if other is not row)]


def _rank_trials(rows: list[dict[str, Any]], objective: str) -> list[dict[str, Any]]:
    feasible = [row for row in rows if row.get("status") in {"running", "promoted", "completed"} and isinstance(row.get("metrics"), dict)]
    def key(row: dict[str, Any]) -> tuple[float, float, float]:
        metrics = row["metrics"]
        quality = float(metrics.get("quality_score", -1))
        uncertainty = float(metrics.get("quality_standard_error", 0))
        lower_quality = quality - 1.96 * uncertainty
        raw_speed = metrics.get("tokens_per_second")
        speed = float(raw_speed) if isinstance(raw_speed, (int, float)) and math.isfinite(float(raw_speed)) else 0.0
        raw_memory = metrics.get("peak_memory_gb")
        memory = float(raw_memory) if isinstance(raw_memory, (int, float)) and math.isfinite(float(raw_memory)) else math.inf
        raw_cost = metrics.get("training_seconds")
        cost = float(raw_cost) if isinstance(raw_cost, (int, float)) and math.isfinite(float(raw_cost)) and raw_cost > 0 else math.inf
        efficiency = quality / cost if math.isfinite(cost) else 0.0
        if objective == "speed":
            return speed, lower_quality, efficiency
        if objective == "balanced":
            return lower_quality + min(speed, 1000) / 10000, efficiency, -memory
        return lower_quality, efficiency, -memory
    return sorted(feasible, key=key, reverse=True)


def _promotion_decision(
    rows: list[dict[str, Any]],
    objective: str,
    *,
    remaining_budget_seconds: float,
    max_steps: int,
    initial_steps: int,
) -> dict[str, Any]:
    """Select measured Pareto candidates that fit the remaining fidelity budget."""
    frontier = pareto_frontier(rows)
    ranked_frontier = _rank_trials(frontier, objective)
    promotion_slots = max(1, math.ceil(len(frontier) / 2)) if frontier else 0
    remaining = max(0.0, float(remaining_budget_seconds))
    projected_costs: dict[str, float | None] = {}
    reasons: dict[str, str] = {}
    for row in ranked_frontier:
        trial_id = str(row.get("id"))
        metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
        train_seconds = metrics.get("training_seconds")
        validation_seconds = metrics.get("validation_seconds")
        valid_train = isinstance(train_seconds, (int, float)) and not isinstance(train_seconds, bool) and math.isfinite(float(train_seconds)) and float(train_seconds) >= 0
        valid_validation = isinstance(validation_seconds, (int, float)) and not isinstance(validation_seconds, bool) and math.isfinite(float(validation_seconds)) and float(validation_seconds) >= 0
        if max_steps <= initial_steps:
            projected = 0.0
        elif valid_train and valid_validation:
            additional_steps = max_steps - initial_steps
            projected = float(train_seconds) * additional_steps / max(1, initial_steps) + float(validation_seconds)
        else:
            projected = None
        projected_costs[trial_id] = projected

    promoted: list[str] = []
    for row in ranked_frontier:
        trial_id = str(row.get("id"))
        projected = projected_costs[trial_id]
        if len(promoted) < promotion_slots and projected is not None and projected <= remaining:
            promoted.append(trial_id)
            remaining -= projected
            reasons[trial_id] = "measured Pareto candidate ranked within promotion slots and projected cost fits budget"
        elif projected is None:
            reasons[trial_id] = "not promoted because measured stage resource cost is incomplete"
        elif projected > remaining:
            reasons[trial_id] = "not promoted because measured projected fidelity cost exceeds remaining budget"
        else:
            reasons[trial_id] = "not promoted because objective rank is below the measured Pareto promotion slots"
    frontier_ids = {str(row.get("id")) for row in frontier}
    for row in rows:
        trial_id = str(row.get("id"))
        if trial_id not in frontier_ids:
            reasons[trial_id] = "rejected because measured validation and resource metrics place it below the Pareto frontier"
    return {
        "objective": objective,
        "measured": True,
        "pareto_trial_ids": sorted(frontier_ids),
        "ranked_pareto_trial_ids": [str(row.get("id")) for row in ranked_frontier],
        "promoted_trial_ids": promoted,
        "projected_costs_seconds": projected_costs,
        "remaining_budget_seconds_before": max(0.0, float(remaining_budget_seconds)),
        "remaining_budget_seconds_after": remaining,
        "reasons": reasons,
    }


def _worker_run(config: dict[str, Any], job_home: str, output_queue: Any, stop_event: Any) -> None:
    """Spawn target. One process per trial gives per-run memory telemetry."""
    os.environ["KRIYA_FINETUNE_HOME"] = job_home
    try:
        from kriya.core.fine_tuning import cancel_finetuning_job, run_finetuning_inline

        def progress(job: dict[str, Any]) -> None:
            output_queue.put({
                "kind": "progress",
                "step": int(job.get("completed_steps") or 0),
                "loss": job.get("loss"),
            })
            if stop_event.is_set():
                cancel_finetuning_job(str(job.get("id", "")))

        result = run_finetuning_inline(config, on_progress=progress)
        if result.get("status") != "completed":
            output_queue.put({"kind": "failed", "error": str(result.get("error") or result.get("status") or "training failed")[:500]})
            return
        output_queue.put({"kind": "result", "result": result.get("result")})
    except BaseException as exc:  # child process reports a bounded diagnostic
        output_queue.put({"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})


def _run_worker_process(
    config: dict[str, Any],
    *,
    job_home: Path,
    trial_id: str,
    store: Any,
    experiment_id: str,
    deadline: float,
    cancel_event: Any | None,
) -> dict[str, Any]:
    from kriya.core.fine_tuning import _process_start_identity

    context = multiprocessing.get_context("spawn")
    events = context.Queue(maxsize=64)
    stop = context.Event()
    process = context.Process(
        target=_worker_run,
        args=(config, str(job_home), events, stop),
        name=f"kriya-auto-{trial_id[:10]}",
        daemon=False,
    )
    store.update_trial(experiment_id, trial_id, {
        "worker_pid": None,
        "process_identity": None,
        "worker_launch_state": "launching",
        "worker_launch_started_unix": time.time(),
    })
    try:
        process.start()
    except BaseException:
        store.update_trial(experiment_id, trial_id, {
            "worker_launch_state": "not_started",
            "worker_launch_failure": "process_start_failed",
        })
        raise
    store.update_trial(experiment_id, trial_id, {
        "worker_pid": process.pid,
        "process_identity": {
            "pid": process.pid,
            "start_identity": _process_start_identity(process.pid),
            "host_id": socket.gethostname(),
        },
        "worker_launch_state": "active",
        "worker_started_monotonic": time.monotonic(),
    })
    result: dict[str, Any] | None = None
    failure: str | None = None
    timed_out = False
    last_update = 0.0
    while True:
        if cancel_event is not None and cancel_event.is_set():
            stop.set()
            failure = "Cancellation requested by caller."
            process.join(timeout=1.0)
            if process.is_alive():
                process.terminate()
            break
        if time.monotonic() >= deadline:
            timed_out = True
            failure = "Experiment time budget expired during a training step."
            stop.set()
            process.terminate()
            break
        try:
            event = events.get(timeout=0.15)
        except queue.Empty:
            if not process.is_alive():
                break
            continue
        if not isinstance(event, dict):
            continue
        if event.get("kind") == "progress":
            now = time.monotonic()
            if now - last_update >= 0.1:
                store.update_trial(experiment_id, trial_id, {
                    "completed_steps": event.get("step", 0),
                    "last_training_loss": event.get("loss"),
                    "worker_heartbeat_at": time.time(),
                })
                last_update = now
        elif event.get("kind") == "result":
            result = event.get("result") if isinstance(event.get("result"), dict) else None
        elif event.get("kind") == "failed":
            failure = str(event.get("error") or "training worker failed")[:500]
        if (result is not None or failure is not None) and not process.is_alive():
            break
    process.join(timeout=1.0)
    if process.is_alive():
        process.kill()
        process.join(timeout=1.0)
    if not process.is_alive() and process.exitcode is not None:
        store.update_trial(experiment_id, trial_id, {
            "worker_pid": None,
            "process_identity": None,
            "worker_launch_state": "exited",
            "worker_exit_code": process.exitcode,
            "worker_exited_unix": time.time(),
        })
    events.close()
    events.join_thread()
    if timed_out:
        raise TimeoutError(failure or "Experiment time budget expired.")
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Experiment cancellation was requested.")
    if failure:
        raise AutonomousTrainingError(failure)
    if result is None:
        raise AutonomousTrainingError(f"Training worker exited without a result (exit code {process.exitcode}).")
    return result


def evaluate_adapter(
    model_path: Path,
    adapter_path: Path,
    dataset_path: Path,
    *,
    text_field: str,
    sequence_length: int,
    max_rows: int = 512,
    deadline: float | None = None,
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    """Run a real next-token validation pass through a local PEFT adapter."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except (ImportError, OSError):
        raise AutonomousTrainingError("Evaluation requires the local training dependencies.") from None
    from kriya.core.fine_tuning import iter_training_texts

    texts: list[str] = []
    for text in iter_training_texts(dataset_path, text_field):
        texts.append(text)
        if len(texts) >= max_rows:
            break
    if not texts:
        raise AutonomousTrainingError("Validation split has no usable text rows.")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise AutonomousTrainingError("Validation tokenizer has no safe padding token.")
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    model = PeftModel.from_pretrained(model, str(adapter_path), local_files_only=True)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(getattr(torch.backends, "mps", None), "is_available", lambda: False)():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model.to(device)
    model.eval()
    total_loss_weighted = 0.0
    total_tokens = 0
    correct_tokens = 0
    valid_examples = 0
    with torch.inference_mode():
        for text in texts:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Experiment cancellation was requested during validation.")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Experiment time budget expired during validation.")
            encoded = tokenizer(text, truncation=True, max_length=sequence_length, return_tensors="pt")
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids)).to(device)
            if input_ids.shape[-1] < 2:
                continue
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            token_count = int((attention_mask[:, 1:] != 0).sum().item())
            if token_count <= 0 or not math.isfinite(float(output.loss.detach().item())):
                continue
            predicted = output.logits[:, :-1, :].argmax(dim=-1)
            targets = input_ids[:, 1:]
            mask = attention_mask[:, 1:] != 0
            correct_tokens += int(((predicted == targets) & mask).sum().item())
            total_tokens += token_count
            total_loss_weighted += float(output.loss.detach().item()) * token_count
            valid_examples += 1
    if total_tokens == 0:
        raise AutonomousTrainingError("Validation produced no scored next-token positions.")
    quality = correct_tokens / total_tokens
    standard_error = math.sqrt(max(0.0, quality * (1.0 - quality) / total_tokens))
    return {
        "quality_score": quality,
        "quality_standard_error": standard_error,
        "mean_token_loss": total_loss_weighted / total_tokens,
        "evaluation_examples": valid_examples,
        "scored_tokens": total_tokens,
        "evaluation_device": str(device),
        "measurement_source": "local PEFT adapter next-token validation pass",
    }


def _copy_and_hash_adapter(source: Path, output: Path) -> dict[str, str]:
    if output.is_symlink() or getattr(output, "is_junction", lambda: False)():
        raise ValueError("Adapter output cannot be a link.")
    if output.exists():
        if not output.is_dir() or any(output.iterdir()):
            raise ValueError("Adapter output must be new or empty; no files were overwritten.")
    staging = output.parent / f".{output.name}.kriya-{uuid.uuid4().hex}.tmp"
    if staging.exists() or staging.is_symlink():
        raise ValueError("Could not reserve a private adapter staging path.")
    staging.mkdir(mode=0o700)
    hashes: dict[str, str] = {}
    try:
        for path in sorted(source.iterdir(), key=lambda item: item.name):
            if path.name == ".kriya-checkpoints":
                continue
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                raise AutonomousTrainingError("Selected adapter contains a linked artifact.")
            if not path.is_file():
                continue
            target = staging / path.name
            digest = hashlib.sha256()
            with path.open("rb") as reader, target.open("xb") as writer:
                while True:
                    block = reader.read(1024 * 1024)
                    if not block:
                        break
                    writer.write(block)
                    digest.update(block)
            hashes[path.name] = digest.hexdigest()
        if "adapter_config.json" not in hashes or not ({"adapter_model.safetensors", "adapter_model.bin"} & hashes.keys()):
            raise AutonomousTrainingError("Selected trial did not produce a complete adapter.")
        if output.exists():
            output.rmdir()
        os.replace(staging, output)
        return hashes
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _fingerprint_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _adapter_reload_check(model_path: Path, adapter_path: Path, text: str) -> dict[str, Any]:
    """Reload the exported artifact and perform a finite forward pass."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except (ImportError, OSError):
        raise AutonomousTrainingError("Adapter reload verification requires local training dependencies.") from None
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    model = PeftModel.from_pretrained(model, str(adapter_path), local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if getattr(getattr(torch.backends, "mps", None), "is_available", lambda: False)() else "cpu")
    model.to(device)
    model.eval()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        logits = model(**inputs).logits
    if logits.ndim != 3 or not bool(torch.isfinite(logits).all().item()):
        raise AutonomousTrainingError("Reloaded adapter produced invalid forward-pass logits.")
    return {"status": "passed", "device": str(device), "logits_shape": list(logits.shape)}


def _store_for_workspace(workspace_root: Path, store: Any | None) -> Any:
    if store is not None:
        return store
    from kriya.core.experiment_store import ExperimentStore

    return ExperimentStore(_ensure_metadata_root(workspace_root) / "autonomous-experiments.sqlite3")


def _experiment_id_for(request: AutonomousTrainingRequest) -> str:
    experiment_id = request.experiment_id or uuid.uuid4().hex
    if not isinstance(experiment_id, str) or not experiment_id or len(experiment_id) > 64 or any(
        ch not in "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_" for ch in experiment_id
    ):
        raise ValueError("Experiment ID must contain at most 64 safe identifier characters.")
    return experiment_id


def _request_record(request: AutonomousTrainingRequest, root: Path) -> dict[str, Any]:
    payload = asdict(request)
    payload.pop("experiment_id", None)
    payload["request"] = asdict(request)
    payload["workspace_root"] = str(root)
    return payload


def _request_matches(record: dict[str, Any], request: AutonomousTrainingRequest, root: Path) -> bool:
    stored = record.get("request")
    if isinstance(stored, dict):
        expected = asdict(request)
        if stored != expected:
            return False
    elif not all(record.get(name) == getattr(request, name) for name in (
        "model_path", "dataset_path", "output_dir", "objective", "time_budget_seconds",
        "memory_budget_bytes", "max_steps", "max_trials", "sequence_length", "text_field", "seed",
    )):
        return False
    stored_root = record.get("workspace_root")
    return stored_root is None or stored_root == str(root)


def _runner_identity() -> dict[str, Any]:
    from kriya.core.fine_tuning import _process_start_identity

    return {
        "pid": os.getpid(),
        "start_identity": _process_start_identity(os.getpid()),
        "host_id": socket.gethostname(),
    }


def _process_identity_state(identity: Any) -> str:
    """Return alive, exited, absent, or unknown without guessing on query failure."""
    if identity is None:
        return "absent"
    if not isinstance(identity, dict):
        return "unknown"
    pid = identity.get("pid")
    start_identity = identity.get("start_identity")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 or not isinstance(start_identity, str) or not start_identity:
        return "unknown"
    if identity.get("host_id") not in (None, socket.gethostname()):
        return "unknown"
    from kriya.core.fine_tuning import _process_state

    try:
        return _process_state(pid, start_identity)
    except (OSError, RuntimeError, TypeError, ValueError):
        return "unknown"


def _claim_runner(store: Any, experiment_id: str, *, expected_version: int | None = None) -> str:
    token = uuid.uuid4().hex
    record = store.get_experiment(experiment_id)
    if record is None:
        raise KeyError(f"Experiment was not found: {experiment_id}")
    owner = record.get("runner_process_identity")
    owner_state = _process_identity_state(owner)
    if owner_state == "alive":
        raise AutonomousTrainingError("This experiment already has a live runner process.")
    if owner_state == "unknown":
        raise AutonomousTrainingError("The previous experiment runner cannot be proven inactive; resume was refused.")
    store.update_experiment(
        experiment_id,
        {
            "runner_process_identity": _runner_identity(),
            "runner_token": token,
            "runner_claimed_unix": time.time(),
            "pause_requested": False,
        },
        expected_version=record.get("version") if expected_version is None else expected_version,
    )
    return token


def _release_runner_claim(store: Any, experiment_id: str, token: str | None) -> None:
    if not token:
        return
    try:
        record = store.get_experiment(experiment_id)
        if record is None or record.get("runner_token") != token:
            return
        if record.get("status") not in {"created", "running", "paused"}:
            return
        store.update_experiment(experiment_id, {
            "runner_process_identity": None,
            "runner_token": None,
            "runner_finished_unix": time.time(),
        })
    except Exception:
        # The lifecycle record remains the source of truth if cleanup itself is interrupted.
        return


def _remaining_budget(record: dict[str, Any], *, now: float | None = None) -> float:
    now = time.time() if now is None else now
    deadline = record.get("budget_deadline_unix")
    if isinstance(deadline, (int, float)) and not isinstance(deadline, bool):
        return max(0.0, float(deadline) - now)
    remaining = record.get("remaining_budget_seconds")
    return max(0.0, float(remaining)) if isinstance(remaining, (int, float)) and not isinstance(remaining, bool) else 0.0


def _ensure_trial_workers_idle(store: Any, experiment_id: str) -> None:
    store.reconcile_stale_workers()
    for trial in store.list_trials(experiment_id):
        identity = trial.get("process_identity")
        state = _process_identity_state(identity)
        if state in {"alive", "unknown"}:
            raise AutonomousTrainingError(
                "A trial worker may still be active or its liveness is unknown; resume was refused."
            )
        launch_state = trial.get("worker_launch_state")
        if launch_state in {"launching", "active"} and identity is None and trial.get("resume_required") is not True:
            raise AutonomousTrainingError(
                "A worker launch was interrupted before its identity was persisted; artifacts need manual inspection."
            )
        if identity is not None:
            store.update_trial(experiment_id, trial["id"], {
                "process_identity": None,
                "worker_pid": None,
                "resume_required": trial.get("status") in {"running", "promoted"},
                "worker_launch_state": "exited",
                "worker_reconciliation": {
                    "state": "stale",
                    "reason": "worker_process_proven_exited",
                    "checked_at": time.time(),
                },
            })


def _recover_interrupted_runner(store: Any, record: dict[str, Any]) -> dict[str, Any]:
    """Turn a proven-dead parent run into a paused, resumable experiment."""
    if record.get("status") != "running":
        return record
    owner_state = _process_identity_state(record.get("runner_process_identity"))
    if owner_state == "alive":
        return record
    if owner_state == "unknown":
        raise AutonomousTrainingError("The previous experiment runner may still be active; resume was refused.")
    _ensure_trial_workers_idle(store, str(record["id"]))
    remaining = _remaining_budget(record)
    changes = {
        "remaining_budget_seconds": remaining,
        "budget_deadline_unix": None,
        "pause_requested": False,
        "pause_reason": "runner_process_proven_exited",
        "recovery_state": "paused_after_interruption",
        "runner_process_identity": None,
        "runner_token": None,
    }
    return store.transition_experiment(str(record["id"]), "paused", changes)


class _ExperimentPauseEvent:
    """Combine caller cancellation with durable pause requests in SQLite."""

    def __init__(self, store: Any, experiment_id: str, caller_event: Any | None) -> None:
        self._store = store
        self._experiment_id = experiment_id
        self._caller_event = caller_event

    def is_set(self) -> bool:
        if self._caller_event is not None and self._caller_event.is_set():
            return True
        record = self._store.get_experiment(self._experiment_id)
        return bool(record and (record.get("status") == "paused" or record.get("pause_requested")))


def _hash_adapter_directory(directory: Path) -> dict[str, str]:
    if directory.is_symlink() or getattr(directory, "is_junction", lambda: False)() or not directory.is_dir():
        raise AutonomousTrainingError("Adapter directory is missing or linked.")
    hashes: dict[str, str] = {}
    for path in sorted(directory.iterdir(), key=lambda item: item.name):
        if path.name == ".kriya-checkpoints":
            continue
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise AutonomousTrainingError("Adapter directory contains a linked artifact.")
        if path.is_file():
            hashes[path.name] = _fingerprint_file(path)
        elif path.is_dir():
            raise AutonomousTrainingError("Adapter directory contains an unexpected nested artifact.")
    if "adapter_config.json" not in hashes or not ({"adapter_model.safetensors", "adapter_model.bin"} & hashes.keys()):
        raise AutonomousTrainingError("Selected trial did not produce a complete adapter.")
    return hashes


def _checkpoint_if_available(adapter_dir: Path) -> tuple[Path, dict[str, Any]] | None:
    from kriya.core.fine_tuning_checkpoints import latest_checkpoint

    if not adapter_dir.exists() or adapter_dir.is_symlink() or not adapter_dir.is_dir():
        return None
    try:
        path, state = latest_checkpoint(adapter_dir)
        return path, state
    except ValueError:
        return None


def run_autonomous_experiment(
    request: AutonomousTrainingRequest,
    *,
    workspace_root: Path,
    store: Any | None = None,
    cancel_event: Any | None = None,
    _claim_token: str | None = None,
) -> dict[str, Any]:
    """Prepare, search, promote, train, evaluate, export and reload a local adapter."""
    call_started_unix = time.time()
    _validate_request(request)
    root = Path(workspace_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Workspace root must be an existing directory.")
    model_path = _resolve_input(request.model_path, root, "Model path")
    source_dataset = _resolve_input(request.dataset_path, root, "Dataset path")
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise ValueError("Model path must be a local Transformers model directory with config.json.")
    if not source_dataset.is_file() or source_dataset.suffix.lower() != ".jsonl":
        raise ValueError("Dataset path must be a local JSONL file.")
    experiment_id = _experiment_id_for(request)
    if request.experiment_id is None:
        request = dataclass_replace(request, experiment_id=experiment_id)
    metadata_root = _ensure_metadata_root(root)
    store = _store_for_workspace(root, store)
    store.reconcile_stale_workers()
    inspection = inspect_model(str(model_path))
    if not inspection.has_transformers_weights or "Text generation" not in inspection.capabilities:
        raise ValueError("Autonomous training requires local Transformers causal-language-model weights.")
    model_fingerprint = model_tree_fingerprint(model_path)
    source_fingerprint = _fingerprint_file(source_dataset)
    existing = store.get_experiment(experiment_id)
    claim_token = _claim_token
    if existing is not None:
        if not _request_matches(existing, request, root):
            raise AutonomousTrainingError("This experiment ID already exists with different request inputs.")
        if existing.get("model_fingerprint") not in (None, model_fingerprint):
            raise AutonomousTrainingError("The local base model changed since this experiment was created.")
        if existing.get("dataset_fingerprint") not in (None, source_fingerprint):
            raise AutonomousTrainingError("The source dataset changed since this experiment was created.")
        if existing.get("status") == "completed" and isinstance(existing.get("report"), dict):
            return existing["report"]
        if existing.get("status") in {"failed", "cancelled"}:
            raise AutonomousTrainingError("This experiment is terminal and cannot be resumed.")
        if existing.get("status") == "running" and claim_token != existing.get("runner_token"):
            existing = _recover_interrupted_runner(store, existing)
        if existing.get("status") == "paused":
            _ensure_trial_workers_idle(store, experiment_id)
            if claim_token != existing.get("runner_token"):
                claim_token = _claim_runner(store, experiment_id)
                existing = store.get_experiment(experiment_id)
        elif existing.get("status") == "created" and claim_token != existing.get("runner_token"):
            claim_token = _claim_runner(store, experiment_id)
            existing = store.get_experiment(experiment_id)
        elif existing.get("status") == "running" and claim_token != existing.get("runner_token"):
            raise AutonomousTrainingError("This experiment already has a live runner.")
    else:
        claim_token = claim_token or uuid.uuid4().hex
    experiment_dir = _safe_create_directory(root, f".kriya/autonomous/{experiment_id}")
    data_dir = _safe_create_directory(root, f".kriya/autonomous/{experiment_id}/data")
    trials_dir = _safe_create_directory(root, f".kriya/autonomous/{experiment_id}/trials")
    if request.output_dir is None:
        output_relative = f"outputs/kriya-auto/{experiment_id}"
    else:
        output_relative = _relative_path(request.output_dir, root, "Output directory")
    if output_relative.split("/", 1)[0] == ".kriya":
        raise ValueError("Adapter output cannot be written inside KRIYA's private metadata directory.")
    output_dir = _safe_create_directory(root, output_relative)
    if output_dir == metadata_root or metadata_root in output_dir.parents:
        raise ValueError("Adapter output cannot be written inside Kriya's private metadata directory.")
    if model_path == output_dir or model_path in output_dir.parents or output_dir in model_path.parents:
        raise ValueError("Adapter output and base model directories must not overlap.")
    if source_dataset == output_dir or output_dir in source_dataset.parents or source_dataset in output_dir.parents:
        raise ValueError("Adapter output must not overlap the source dataset.")
    if existing is None and any(output_dir.iterdir()):
        raise ValueError("Adapter output must be new or empty; no files were overwritten.")

    hardware = detect_hardware()
    try:
        import torch

        backend = "cuda" if torch.cuda.is_available() else "mps" if getattr(getattr(torch.backends, "mps", None), "is_available", lambda: False)() else "cpu"
    except (ImportError, OSError):
        backend = "unavailable"
    estimated_model_bytes = max(0, int(inspection.transformers_weight_size_bytes))
    activation_estimate = 0
    config_data: dict[str, Any] = {}
    try:
        config_data = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        if not isinstance(config_data, dict):
            config_data = {}
        hidden = int(config_data.get("hidden_size") or config_data.get("n_embd") or config_data.get("d_model") or 0)
        layers = int(config_data.get("num_hidden_layers") or config_data.get("n_layer") or config_data.get("num_layers") or 0)
        if hidden > 0 and layers > 0:
            activation_estimate = request.sequence_length * hidden * layers * 16
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    legacy_estimated_peak_bytes = int(estimated_model_bytes * 1.5 + activation_estimate + 256 * 1024 * 1024)
    from kriya.core.memory_calibration import estimate_memory

    memory_observations: list[dict[str, Any]] = []
    for prior_experiment in store.list_experiments(limit=1000):
        for prior_trial in store.list_trials(str(prior_experiment.get("id"))):
            stages = prior_trial.get("stage_records")
            if isinstance(stages, list):
                memory_observations.extend(
                    stage["memory_observation"]
                    for stage in stages
                    if isinstance(stage, dict) and isinstance(stage.get("memory_observation"), dict)
                )
    rank_values = [candidate["lora_rank"] for candidate in _candidate_grid(inspection.model_type)]
    memory_training_config = {
        "lora_rank": max(rank_values, default=8),
        "sequence_length": request.sequence_length,
        "batch_size": 1,
        "backend": backend,
        "device": "cuda:0" if backend == "cuda" else backend,
        "checkpoint_interval": 1,
        "adaptive_recovery": True,
        "rank_pattern": None,
    }
    memory_estimate = estimate_memory(
        config_data,
        training_config=memory_training_config,
        hardware=asdict(hardware),
        observations=memory_observations,
    ).to_dict()
    memory_estimate = json.loads(json.dumps(memory_estimate, allow_nan=False))
    estimate_upper = memory_estimate.get("conservative_upper_bound_bytes")
    if not isinstance(estimate_upper, int) or isinstance(estimate_upper, bool) or estimate_upper <= 0:
        estimate_upper = legacy_estimated_peak_bytes
        memory_estimate["fallback_kind"] = "uncalibrated serialized-weight reserve"
        memory_estimate["fallback_estimate_bytes"] = legacy_estimated_peak_bytes
    memory_estimate["admission_upper_bound_bytes"] = estimate_upper
    if request.memory_budget_bytes is not None and estimate_upper > request.memory_budget_bytes:
        raise AutonomousTrainingError(
            "Conservative architecture-aware memory estimate exceeds the requested budget; no worker was started."
        )

    from kriya.core.compute_scheduler import (
        ComputeScheduler,
        MemoryReservation,
        discover_device_capacities,
    )

    device_observations = {item.device_id: item for item in discover_device_capacities()}
    scheduled_device_id: str | None = None
    if backend == "cuda":
        scheduled_device_id = "cuda:0"
    elif backend == "mps" and str(getattr(hardware, "architecture", "")).casefold() in {"arm64", "aarch64"}:
        # Apple Silicon MPS uses unified system memory. Reserve against the
        # system-wide CPU memory observation instead of claiming an MPS VRAM
        # value that the backend does not expose.
        scheduled_device_id = "cpu"
    elif backend == "cpu":
        scheduled_device_id = "cpu"

    capacity_observation = device_observations.get(scheduled_device_id or "")
    compute_scheduler: Any | None = None
    compute_reservation: Any | None = None
    compute_admission_profile: dict[str, Any]
    if (
        capacity_observation is not None
        and isinstance(capacity_observation.capacity_bytes, int)
        and not isinstance(capacity_observation.capacity_bytes, bool)
        and capacity_observation.capacity_bytes > 0
        and isinstance(capacity_observation.free_bytes, int)
        and not isinstance(capacity_observation.free_bytes, bool)
        and capacity_observation.free_bytes > 0
    ):
        components = memory_estimate.get("components_bytes")
        components = components if isinstance(components, dict) else {}
        model_component = sum(
            int(components.get(name, 0))
            for name in ("base_weights", "adapter_weights")
            if isinstance(components.get(name, 0), int) and not isinstance(components.get(name, 0), bool)
        )
        batch_component = sum(
            int(components.get(name, 0))
            for name in ("activations", "attention_workspace")
            if isinstance(components.get(name, 0), int) and not isinstance(components.get(name, 0), bool)
        )
        if model_component + batch_component > estimate_upper:
            model_component = estimate_upper
            batch_component = 0
        workspace_component = estimate_upper - model_component - batch_component
        if model_component + batch_component + workspace_component <= 0:
            model_component = estimate_upper
            batch_component = workspace_component = 0
        compute_reservation = MemoryReservation(
            model_bytes=model_component,
            kv_cache_bytes=0,
            batch_bytes=batch_component,
            workspace_bytes=workspace_component,
        )
        if compute_reservation.total_bytes > capacity_observation.free_bytes:
            raise AutonomousTrainingError(
                "The conservative memory reservation exceeds currently available device memory; no worker was started."
            )
        compute_scheduler = ComputeScheduler(
            {capacity_observation.device_id: capacity_observation.capacity_bytes},
            max_active_per_device=1,
            lease_store_path=metadata_root / "compute-leases.sqlite3",
            lease_ttl_seconds=60,
        )
        reconciled = compute_scheduler.reconcile_stale_leases()
        compute_admission_profile = {
            "mode": "durable_local_lease",
            "admitted": True,
            "trainer_backend": backend,
            "device_id": capacity_observation.device_id,
            "measurement_source": capacity_observation.source,
            "measurement_scope": capacity_observation.measurement_scope,
            "capacity_bytes": capacity_observation.capacity_bytes,
            "free_bytes_at_preflight": capacity_observation.free_bytes,
            "reservation_bytes": compute_reservation.total_bytes,
            "lease_ttl_seconds": 60,
            "reconciled_stale_leases": reconciled,
            "shared_unified_memory": backend == "mps" and capacity_observation.device_id == "cpu",
        }
    else:
        raise AutonomousTrainingError(
            "The selected local backend has no verified total and free capacity observation; no worker was started."
        )

    # Dataset persistence API is owned by the dataset workstream. Split rows
    # are generated once and the train/validation/test paths are fed directly
    # to real workers/evaluators below.
    from kriya.datasets.preparation import load_dataset_artifacts, materialize_jsonl_splits, verify_dataset_artifacts
    from kriya.path_safety import open_regular_file

    split_paths = {name: f".kriya/autonomous/{experiment_id}/data/{name}.jsonl" for name in ("train", "validation", "test")}
    manifest_path = f".kriya/autonomous/{experiment_id}/data/splits.manifest.json"
    persisted_manifest = root / manifest_path
    if persisted_manifest.exists() or persisted_manifest.is_symlink():
        try:
            artifacts = load_dataset_artifacts(
                workspace_root=root,
                manifest_path=manifest_path,
                source_path=source_dataset.relative_to(root).as_posix(),
            )
        except (OSError, ValueError) as exc:
            raise AutonomousTrainingError("Persisted dataset manifest or split files could not be verified safely.") from exc
        if existing and existing.get("split_manifest_sha256") not in (None, artifacts.manifest_sha256):
            raise AutonomousTrainingError("Persisted dataset manifest digest does not match the experiment record.")
    elif existing and existing.get("split_manifest_sha256") is not None:
        raise AutonomousTrainingError("The experiment's verified dataset manifest is missing; resume was refused.")
    else:
        with open_regular_file(source_dataset) as source_stream:
            artifacts = materialize_jsonl_splits(
                source_stream,
                workspace_root=root,
                output_paths=split_paths,
                manifest_path=manifest_path,
                seed=request.seed,
                ratios={"train": 0.8, "validation": 0.1, "test": 0.1},
                label_field=None,
                group_field=None,
                text_field=request.text_field,
            )
    if not verify_dataset_artifacts(
        artifacts,
        workspace_root=root,
        source_path=source_dataset.relative_to(root).as_posix(),
    ):
        raise AutonomousTrainingError("Prepared dataset artifacts do not match their persisted fingerprints.")
    train_dataset = artifacts.split_paths["train"]
    validation_dataset = artifacts.split_paths["validation"]
    test_dataset = artifacts.split_paths["test"]
    if any(artifacts.counts.get(name, 0) < 1 for name in ("train", "validation", "test")):
        raise AutonomousTrainingError(
            "Leakage-aware splitting needs at least one independent group in each train, validation, and test split."
        )
    from kriya.core.fine_tuning import TRAINING_MAX_DATASET_BYTES

    if any(path.stat().st_size > TRAINING_MAX_DATASET_BYTES for path in (train_dataset, validation_dataset, test_dataset)):
        raise AutonomousTrainingError(
            "A materialized split exceeds the local trainer's bounded 50 MiB JSONL limit."
        )
    split_manifest_sha256 = artifacts.manifest_sha256
    if artifacts.source_fingerprint != source_fingerprint:
        raise AutonomousTrainingError("Dataset source changed while split artifacts were being created.")

    now = time.time()
    request_payload = _request_record(request, root)
    request_payload.update({
        "workspace_root": str(root),
        "model_fingerprint": model_fingerprint,
        "dataset_fingerprint": source_fingerprint,
        "split_manifest_path": manifest_path,
        "split_manifest_sha256": split_manifest_sha256,
        "split_counts": artifacts.counts,
        "hardware": asdict(hardware),
        "training_backend": backend,
        "compute_admission": compute_admission_profile,
        "model_architecture": inspection.architecture,
        "model_type": inspection.model_type,
        "estimated_memory": memory_estimate,
        "output_dir": str(output_dir),
        "created_unix": now,
    })
    current = store.get_experiment(experiment_id)
    if current is None:
        budget_deadline_unix = call_started_unix + request.time_budget_seconds
        remaining_budget = max(0.0, budget_deadline_unix - now)
        if remaining_budget <= 0:
            raise TimeoutError("Experiment time budget expired during preparation before compute admission.")
        request_payload.update({
            "runner_process_identity": _runner_identity(),
            "runner_token": claim_token,
            "runner_claimed_unix": now,
            "remaining_budget_seconds": remaining_budget,
            "pause_requested": False,
        })
        store.create_experiment(experiment_id, request_payload)
        store.transition_experiment(experiment_id, "running", {
            "started_unix": now,
            "remaining_budget_seconds": remaining_budget,
            "budget_deadline_unix": budget_deadline_unix,
        })
    else:
        if current.get("status") == "paused":
            remaining_budget = _remaining_budget(current)
            if remaining_budget <= 0:
                raise TimeoutError("The persisted experiment has no remaining time budget.")
            store.update_experiment(experiment_id, request_payload)
            budget_deadline_unix = time.time() + remaining_budget
            store.transition_experiment(experiment_id, "running", {
                "remaining_budget_seconds": remaining_budget,
                "budget_deadline_unix": budget_deadline_unix,
                "pause_requested": False,
                "resumed_unix": time.time(),
            })
        elif current.get("status") == "created":
            store.update_experiment(experiment_id, request_payload)
            budget_deadline_unix = time.time() + request.time_budget_seconds
            store.transition_experiment(experiment_id, "running", {
                "started_unix": now,
                "remaining_budget_seconds": request.time_budget_seconds,
                "budget_deadline_unix": budget_deadline_unix,
            })
        elif current.get("status") == "running":
            store.update_experiment(experiment_id, request_payload)
            budget_deadline_unix = current.get("budget_deadline_unix")
            if not isinstance(budget_deadline_unix, (int, float)):
                remaining_budget = _remaining_budget(current) or request.time_budget_seconds
                budget_deadline_unix = time.time() + remaining_budget
                store.update_experiment(experiment_id, {
                    "remaining_budget_seconds": remaining_budget,
                    "budget_deadline_unix": budget_deadline_unix,
                })
        else:
            raise AutonomousTrainingError("The persisted experiment cannot enter the running state.")
    deadline = time.monotonic() + max(0.0, float(budget_deadline_unix) - time.time())
    candidate_pool = _candidate_grid(inspection.model_type)
    candidate_limit = min(request.max_trials, len(candidate_pool))
    current = store.get_experiment(experiment_id) or {}
    candidate_plan = current.get("candidate_plan")
    plan_version = current.get("search_plan_version")
    if candidate_plan is None:
        if store.list_trials(experiment_id):
            raise AutonomousTrainingError("Persisted trials have no candidate plan; safe recovery cannot be proven.")
        candidate_plan = []
        plan_version = 2
        store.update_experiment(experiment_id, {
            "candidate_plan": candidate_plan,
            "candidate_space": candidate_pool,
            "search_plan_version": plan_version,
        })
    if not isinstance(candidate_plan, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("id"), str) or not isinstance(item.get("config"), dict)
        for item in candidate_plan
    ):
        raise AutonomousTrainingError("Persisted candidate plan is malformed; safe recovery cannot be proven.")
    if plan_version == 2:
        if len(candidate_plan) > candidate_limit or current.get("candidate_space") not in (None, candidate_pool):
            raise AutonomousTrainingError("Persisted adaptive search plan is incompatible with the current candidate space.")
    elif plan_version is None:
        # Plans from the earlier fixed-grid runner already contain their full
        # deterministic order. Keep them intact while new experiments use the
        # adaptive version-two plan.
        if len(candidate_plan) != candidate_limit:
            raise AutonomousTrainingError("Legacy candidate plan is incomplete; safe recovery cannot be proven.")
    else:
        raise AutonomousTrainingError("Persisted search plan version is unsupported.")
    if len({_config_key(item["config"]) for item in candidate_plan}) != len(candidate_plan):
        raise AutonomousTrainingError("Persisted candidate plan contains duplicate configurations.")
    if len({str(item["id"]) for item in candidate_plan}) != len(candidate_plan):
        raise AutonomousTrainingError("Persisted candidate plan contains duplicate IDs.")
    if any(_config_key(item["config"]) not in {_config_key(candidate) for candidate in candidate_pool} for item in candidate_plan):
        raise AutonomousTrainingError("Persisted candidate plan contains a configuration outside the compatible search space.")

    warm_start_experiment_ids = current.get("warm_start_experiment_ids")
    warm_start_observations = current.get("warm_start_observations")
    if not isinstance(warm_start_experiment_ids, list) or not isinstance(warm_start_observations, list):
        warm_start_experiment_ids = []
        warm_start_observations = []
        compatible_config_keys = {_config_key(candidate) for candidate in candidate_pool}
        for previous in sorted(store.list_experiments(limit=1000), key=lambda row: str(row.get("id", ""))):
            previous_id = previous.get("id")
            if (
                previous_id == experiment_id
                or previous.get("status") != "completed"
                or previous.get("model_fingerprint") != model_fingerprint
                or previous.get("dataset_fingerprint") != source_fingerprint
                or previous.get("seed") != request.seed
                or previous.get("text_field") != request.text_field
                or previous.get("sequence_length") != request.sequence_length
            ):
                continue
            prior_observations: list[dict[str, Any]] = []
            for previous_trial in sorted(store.list_trials(previous_id), key=lambda row: str(row.get("id", ""))):
                config = previous_trial.get("config")
                metrics = previous_trial.get("metrics")
                if (
                    previous_trial.get("status") in {"completed", "rejected"}
                    and isinstance(config, dict)
                    and isinstance(metrics, dict)
                    and isinstance(metrics.get("quality_score"), (int, float))
                    and not isinstance(metrics.get("quality_score"), bool)
                    and math.isfinite(float(metrics["quality_score"]))
                    and _config_key(config) in compatible_config_keys
                ):
                    clean_metrics = {
                        name: float(metrics[name])
                        for name in (
                            "quality_score", "quality_standard_error", "tokens_per_second",
                            "training_seconds", "validation_seconds", "peak_memory_gb",
                        )
                        if isinstance(metrics.get(name), (int, float))
                        and not isinstance(metrics.get(name), bool)
                        and math.isfinite(float(metrics[name]))
                    }
                    prior_observations.append({
                        "id": f"{previous_id}:{previous_trial.get('id')}",
                        "config": config,
                        "metrics": clean_metrics,
                    })
            if prior_observations:
                warm_start_experiment_ids.append(str(previous_id))
                warm_start_observations.extend(prior_observations)
        store.update_experiment(experiment_id, {
            "warm_start_experiment_ids": sorted(set(warm_start_experiment_ids)),
            "warm_start_observations": warm_start_observations,
        })
    if any(not isinstance(item, dict) or not isinstance(item.get("config"), dict) for item in warm_start_observations):
        raise AutonomousTrainingError("Persisted warm-start observations are malformed; safe recovery cannot be proven.")
    trial_rows: list[dict[str, Any]] = []
    pause_event = _ExperimentPauseEvent(store, experiment_id, cancel_event)

    def run_stage(trial_id: str, candidate: dict[str, Any], fidelity: int, stage_key: str) -> dict[str, Any]:
        trial_dir = _safe_create_directory(root, f".kriya/autonomous/{experiment_id}/trials/{trial_id}")
        adapter_dir = trial_dir / "adapter"
        checkpoint = _checkpoint_if_available(adapter_dir)
        resume = checkpoint is not None
        if adapter_dir.exists() and not resume and any(adapter_dir.iterdir()):
            raise AutonomousTrainingError("Trial artifacts exist without a verified checkpoint; resume was refused.")
        if checkpoint is not None and int(checkpoint[1].get("completed_steps") or 0) > fidelity:
            raise AutonomousTrainingError("Verified checkpoint exceeds the persisted stage fidelity.")
        trial_before = next((item for item in store.list_trials(experiment_id) if item.get("id") == trial_id), {})
        attempt_rows = trial_before.get("stage_attempts") if isinstance(trial_before.get("stage_attempts"), list) else []
        attempt_rows = [*attempt_rows, {
            "stage_key": stage_key,
            "fidelity_steps": fidelity,
            "resumed_from_step": int(checkpoint[1].get("completed_steps") or 0) if checkpoint else 0,
            "started_unix": time.time(),
            "status": "running",
        }]
        store.update_trial(experiment_id, trial_id, {"stage_attempts": attempt_rows})
        store.transition_trial(experiment_id, trial_id, "running", {
            "fidelity_steps": fidelity,
            "last_transition": f"{stage_key}_{'resume' if resume else 'start'}",
            "budget_remaining_seconds": max(0.0, deadline - time.monotonic()),
            "resume_required": False,
        })
        config = {
            "model_path": str(model_path),
            "dataset_path": str(train_dataset),
            "output_dir": str(adapter_dir),
            "text_field": request.text_field,
            "max_steps": fidelity,
            "sequence_length": request.sequence_length,
            "learning_rate": candidate["learning_rate"],
            "learning_rate_policy": "loss_plateau",
            "learning_rate_factor": 0.5,
            "learning_rate_patience": 2,
            "minimum_learning_rate": min(candidate["learning_rate"], 0.000001),
            "learning_rate_improvement_threshold": 0.001,
            "lora_rank": candidate["lora_rank"],
            "checkpoint_interval": 1,
            "defer_adapter_export": True,
            "adaptive_recovery": True,
            "rank_pattern": None,
            "output_policy": "resume" if resume else "empty",
        }
        try:
            with _compute_admission(
                compute_scheduler,
                device_id=scheduled_device_id,
                reservation=compute_reservation,
                profile=compute_admission_profile,
                pause_event=pause_event,
                deadline=deadline,
            ) as training_admission:
                training = _run_worker_process(
                    config,
                    job_home=trial_dir / "job-history",
                    trial_id=trial_id,
                    store=store,
                    experiment_id=experiment_id,
                    deadline=deadline,
                    cancel_event=training_admission.cancel_event,
                )
        except BaseException as exc:
            trial = next((item for item in store.list_trials(experiment_id) if item.get("id") == trial_id), None)
            if trial and trial.get("status") in {"running", "promoted"}:
                paused = isinstance(exc, (InterruptedError, KeyboardInterrupt)) or pause_event.is_set()
                latest_checkpoint_record = _checkpoint_if_available(adapter_dir)
                store.update_trial(experiment_id, trial_id, {
                    "stage_attempts": [
                        *attempt_rows[:-1],
                        {
                            **attempt_rows[-1],
                            "status": "paused" if paused else "failed",
                            "finished_unix": time.time(),
                        },
                    ],
                    "resume_required": latest_checkpoint_record is not None,
                    "resume_checkpoint": None if latest_checkpoint_record is None else {
                        "path": str(latest_checkpoint_record[0]),
                        "completed_steps": latest_checkpoint_record[1].get("completed_steps"),
                    },
                    "failure": {"type": type(exc).__name__, "message": str(exc)[:500]},
                    "last_attempt_state": "paused" if paused else "failed",
                })
                if not paused:
                    store.transition_trial(experiment_id, trial_id, "failed", {
                        "failure": {"type": type(exc).__name__, "message": str(exc)[:500]},
                    })
            raise
        from kriya.core.fine_tuning_checkpoints import file_sha256, latest_checkpoint

        try:
            checkpoint_path, _checkpoint_state = latest_checkpoint(adapter_dir)
        except ValueError as exc:
            raise AutonomousTrainingError("Trial ended without a verified adapter checkpoint.") from exc
        evaluation_started = time.monotonic()
        try:
            with _compute_admission(
                compute_scheduler,
                device_id=scheduled_device_id,
                reservation=compute_reservation,
                profile=compute_admission_profile,
                pause_event=pause_event,
                deadline=deadline,
            ) as validation_admission:
                eval_result = evaluate_adapter(
                    model_path,
                    checkpoint_path,
                    validation_dataset,
                    text_field=request.text_field,
                    sequence_length=request.sequence_length,
                    deadline=deadline,
                    cancel_event=validation_admission.cancel_event,
                )
        except BaseException as exc:
            trial = next((item for item in store.list_trials(experiment_id) if item.get("id") == trial_id), None)
            if trial and trial.get("status") in {"running", "promoted"}:
                paused = isinstance(exc, (InterruptedError, KeyboardInterrupt)) or pause_event.is_set()
                store.update_trial(experiment_id, trial_id, {
                    "stage_attempts": [
                        *attempt_rows[:-1],
                        {
                            **attempt_rows[-1],
                            "status": "paused_validation" if paused else "failed_validation",
                            "finished_unix": time.time(),
                        },
                    ],
                    "resume_required": True,
                    "resume_checkpoint": {"path": str(checkpoint_path), "completed_steps": _checkpoint_state.get("completed_steps")},
                    "failure": {"type": type(exc).__name__, "message": str(exc)[:500]},
                    "last_attempt_state": "paused_validation" if paused else "failed_validation",
                })
                if not paused:
                    store.transition_trial(experiment_id, trial_id, "failed", {
                        "failure": {"type": type(exc).__name__, "message": str(exc)[:500]},
                    })
            raise
        training_measurements = training.get("training_measurements") if isinstance(training.get("training_measurements"), dict) else {}
        memory = training_measurements.get("memory") if isinstance(training_measurements.get("memory"), dict) else {}
        peak_bytes = memory.get("peak_allocated_bytes")
        if not isinstance(peak_bytes, int) or isinstance(peak_bytes, bool) or peak_bytes <= 0:
            peak_bytes = memory.get("process_peak_rss_bytes")
        metrics = {
            **eval_result,
            "tokens_per_second": training_measurements.get("tokens_per_second"),
            "training_seconds": training_measurements.get("elapsed_seconds"),
            "validation_seconds": max(0.0, time.monotonic() - evaluation_started),
            "peak_memory_gb": (float(peak_bytes) / (1024**3) if isinstance(peak_bytes, int) and not isinstance(peak_bytes, bool) and peak_bytes > 0 else None),
            "memory_measurement": memory,
            "training_tokens": training_measurements.get("tokens_processed"),
        }
        checkpoint_lineage = {
            "path": str(checkpoint_path),
            "completed_steps": _checkpoint_state.get("completed_steps"),
            "device": (_checkpoint_state.get("training") or {}).get("device"),
            "state_sha256": file_sha256(checkpoint_path / "state.json"),
            "files": _checkpoint_state.get("files"),
            "continued_from_existing": resume,
        }
        memory_observation = None
        try:
            from kriya.core.memory_calibration import estimate_memory, make_memory_observation

            candidate_memory_estimate = estimate_memory(
                config_data,
                training_config={
                    "lora_rank": candidate["lora_rank"],
                    "sequence_length": request.sequence_length,
                    "batch_size": 1,
                    "backend": backend,
                    "device": "cuda:0" if backend == "cuda" else backend,
                    "checkpoint_interval": 1,
                    "adaptive_recovery": True,
                    "rank_pattern": None,
                },
                hardware=asdict(hardware),
                observations=memory_observations,
            ).estimated_peak_bytes
            memory_observation = make_memory_observation(
                model_config=config_data,
                training_config={
                    "lora_rank": candidate["lora_rank"],
                    "sequence_length": request.sequence_length,
                    "batch_size": 1,
                    "backend": backend,
                    "device": "cuda:0" if backend == "cuda" else backend,
                    "checkpoint_interval": 1,
                    "adaptive_recovery": True,
                    "rank_pattern": None,
                },
                hardware=asdict(hardware),
                memory_measurement=memory,
                estimated_peak_bytes=candidate_memory_estimate,
            )
        except (TypeError, ValueError):
            memory_observation = None
        current_trial = next((item for item in store.list_trials(experiment_id) if item.get("id") == trial_id), {})
        stage_records = current_trial.get("stage_records") if isinstance(current_trial.get("stage_records"), list) else []
        if any(isinstance(item, dict) and item.get("stage_key") == stage_key for item in stage_records):
            return current_trial
        stage_records = [*stage_records, {
            "stage_key": stage_key,
            "fidelity_steps": fidelity,
            "resumed": resume,
            "training_measurements": training_measurements,
            "validation_metrics": eval_result,
            "compute_admission": {
                "training": training_admission.metadata,
                "validation": validation_admission.metadata,
            },
            "checkpoint": checkpoint_lineage,
            "memory_observation": memory_observation,
        }]
        latest_attempts = current_trial.get("stage_attempts") if isinstance(current_trial.get("stage_attempts"), list) else attempt_rows
        if latest_attempts:
            latest_attempts = [
                *latest_attempts[:-1],
                {**latest_attempts[-1], "status": "completed", "finished_unix": time.time()},
            ]
        store.update_trial(experiment_id, trial_id, {
            "metrics": metrics,
            "training_result": training,
            "stage_records": stage_records,
            "stage_attempts": latest_attempts,
            "validation_metrics": eval_result,
            "checkpoint_lineage": checkpoint_lineage,
            "last_training_loss": training.get("last_loss"),
            "completed_steps": _checkpoint_state.get("completed_steps"),
            "resume_required": False,
            "resume_checkpoint": None,
            "budget_remaining_seconds": max(0.0, deadline - time.monotonic()),
        })
        return {"id": trial_id, "config": candidate, "status": "running", "metrics": metrics, "adapter_path": str(adapter_dir)}

    try:
        fidelity_one = max(1, min(request.max_steps, max(1, math.ceil(request.max_steps / 4))))
        def trial_for(trial_id: str) -> dict[str, Any] | None:
            return next((trial for trial in store.list_trials(experiment_id) if trial.get("id") == trial_id), None)

        def has_stage(trial: dict[str, Any] | None, key: str) -> bool:
            stage_records = trial.get("stage_records") if isinstance(trial, dict) else None
            return isinstance(stage_records, list) and any(
                isinstance(item, dict) and item.get("stage_key") == key for item in stage_records
            )

        def measured_initial_observations() -> list[dict[str, Any]]:
            measured = list(warm_start_observations)
            for trial in store.list_trials(experiment_id):
                if not has_stage(trial, "initial") or not isinstance(trial.get("metrics"), dict):
                    continue
                config = trial.get("config")
                metrics = trial.get("metrics")
                if isinstance(config, dict) and isinstance(metrics.get("quality_score"), (int, float)):
                    measured.append({
                        "id": str(trial.get("id")),
                        "config": config,
                        "metrics": {
                            name: metrics[name]
                            for name in (
                                "quality_score", "quality_standard_error", "tokens_per_second",
                                "training_seconds", "validation_seconds", "peak_memory_gb",
                            )
                            if isinstance(metrics.get(name), (int, float))
                            and not isinstance(metrics.get(name), bool)
                            and math.isfinite(float(metrics[name]))
                        },
                    })
            return measured

        def run_unfinished_initial_candidates() -> None:
            for planned in list(candidate_plan):
                if pause_event.is_set():
                    raise InterruptedError("Experiment cancellation was requested.")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Experiment time budget expired before configuration search completed.")
                trial_id = str(planned["id"])
                trial = trial_for(trial_id)
                if trial is None:
                    trial = store.create_trial(experiment_id, trial_id, {
                        "config": planned["config"],
                        "selection": planned.get("selection"),
                        "fidelity_steps": fidelity_one,
                        "worker_pid": None,
                        "metrics": None,
                        "adapter_path": str(trials_dir / trial_id / "adapter"),
                        "model_fingerprint": model_fingerprint,
                        "dataset_fingerprint": source_fingerprint,
                        "stage_records": [],
                    })
                elif isinstance(planned.get("selection"), dict) and not isinstance(trial.get("selection"), dict):
                    store.update_trial(experiment_id, trial_id, {"selection": planned["selection"]})
                    trial = trial_for(trial_id) or trial
                if has_stage(trial, "initial"):
                    continue
                if trial.get("status") in {"completed", "rejected", "failed", "cancelled"}:
                    continue
                run_stage(trial_id, planned["config"], fidelity_one, "initial")

        if plan_version == 2:
            while len(candidate_plan) < candidate_limit:
                run_unfinished_initial_candidates()
                next_entry = _append_candidate_plan_entry(
                    candidate_plan,
                    candidate_pool,
                    measured_initial_observations(),
                    experiment_id=experiment_id,
                    objective=request.objective,
                    warm_start_experiment_ids=warm_start_experiment_ids,
                )
                if next_entry is None:
                    break
                candidate_plan.append(next_entry)
                store.update_experiment(experiment_id, {"candidate_plan": candidate_plan})
            run_unfinished_initial_candidates()
        else:
            run_unfinished_initial_candidates()
        candidate_by_id = {str(item["id"]): item["config"] for item in candidate_plan}
        if len(candidate_by_id) != len(candidate_plan):
            raise AutonomousTrainingError("Persisted candidate plan contains duplicate IDs.")
        initial_rows = [row for row in store.list_trials(experiment_id) if has_stage(row, "initial")]
        ranked_initial = _rank_trials(initial_rows, request.objective)
        if not ranked_initial:
            raise AutonomousTrainingError("No trial produced usable measured validation results.")
        current = store.get_experiment(experiment_id) or {}
        promotion_plan = current.get("promotion_plan")
        if promotion_plan is None:
            promotion_decision = _promotion_decision(
                initial_rows,
                request.objective,
                remaining_budget_seconds=max(0.0, deadline - time.monotonic()),
                max_steps=request.max_steps,
                initial_steps=fidelity_one,
            )
            promoted_ids = promotion_decision["promoted_trial_ids"]
            if not promoted_ids:
                raise TimeoutError("Remaining time budget is too small to promote a measured candidate.")
            promotion_plan = promoted_ids
            store.update_experiment(experiment_id, {
                "promotion_plan": promotion_plan,
                "promotion_decision": promotion_decision,
            })
        if not isinstance(promotion_plan, list) or any(trial_id not in candidate_by_id for trial_id in promotion_plan):
            raise AutonomousTrainingError("Persisted promotion plan is malformed; safe recovery cannot be proven.")
        promoted_set = set(promotion_plan)
        persisted_decision = (store.get_experiment(experiment_id) or {}).get("promotion_decision")
        promotion_reasons = persisted_decision.get("reasons") if isinstance(persisted_decision, dict) else {}
        for row in initial_rows:
            trial_id = str(row["id"])
            status = row.get("status")
            if trial_id in promoted_set:
                if status == "running":
                    store.transition_trial(experiment_id, trial_id, "promoted", {
                        "promotion_reason": promotion_reasons.get(trial_id, "persisted measured objective/Pareto promotion decision"),
                    })
                if request.max_steps > fidelity_one and not has_stage(trial_for(trial_id), "promotion"):
                    if pause_event.is_set():
                        raise InterruptedError("Experiment cancellation was requested.")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Experiment time budget expired before candidate promotion.")
                    run_stage(trial_id, candidate_by_id[trial_id], request.max_steps, "promotion")
                elif request.max_steps <= fidelity_one:
                    store.update_trial(experiment_id, trial_id, {"promotion_reason": "selected fidelity already reached"})
            else:
                if status in {"running", "promoted"}:
                    store.transition_trial(experiment_id, trial_id, "rejected", {
                        "rejection_reason": promotion_reasons.get(trial_id, "not selected by persisted measured objective/Pareto promotion decision"),
                    })

        persisted = store.list_trials(experiment_id)
        complete_rows: list[dict[str, Any]] = []
        for row in persisted:
            if row.get("status") in {"running", "promoted"} and row.get("metrics"):
                # A candidate that was not promoted keeps its stage-one metrics
                # in persistence but its state was marked rejected above.
                complete_rows.append(row)
        frontier = pareto_frontier([row for row in persisted if row.get("status") in {"completed", "running", "promoted"}])
        ranked = _rank_trials(complete_rows, request.objective)
        if not ranked:
            raise AutonomousTrainingError("No trial produced usable measured validation results.")
        selected = next((row for row in ranked if row.get("id") == (store.get_experiment(experiment_id) or {}).get("selected_trial_id")), ranked[0])
        selected_id = selected["id"]
        selected_config = candidate_by_id[selected_id]
        selected_adapter_work = Path(selected["adapter_path"])
        finalization_admission: _ComputeAdmission | None = None
        store.update_experiment(experiment_id, {
            "selected_trial_id": selected_id,
            "selection_decision": {"objective": request.objective, "pareto_trial_ids": [row.get("id") for row in frontier]},
        })
        if int(selected.get("fidelity_steps") or 0) >= request.max_steps:
            selected = next((row for row in store.list_trials(experiment_id) if row.get("id") == selected_id), selected)
            finalized = selected.get("finalization_result") if isinstance(selected.get("finalization_result"), dict) else None
            work_hashes: dict[str, str] | None = None
            if selected.get("adapter_finalized") is not True:
                try:
                    work_hashes = _hash_adapter_directory(selected_adapter_work)
                except AutonomousTrainingError:
                    if selected_adapter_work.exists():
                        entries = list(selected_adapter_work.iterdir()) if selected_adapter_work.is_dir() and not selected_adapter_work.is_symlink() else [selected_adapter_work]
                        if any(item.name != ".kriya-checkpoints" for item in entries):
                            raise AutonomousTrainingError("Finalization artifacts are partial or unverifiable; recovery was refused.")
            if selected.get("adapter_finalized") is not True and work_hashes is None:
                final_config = {
                    "model_path": str(model_path),
                    "dataset_path": str(train_dataset),
                    "output_dir": str(selected_adapter_work),
                    "text_field": request.text_field,
                    "max_steps": request.max_steps,
                    "sequence_length": request.sequence_length,
                    "learning_rate": selected_config["learning_rate"],
                    "learning_rate_policy": "loss_plateau",
                    "learning_rate_factor": 0.5,
                    "learning_rate_patience": 2,
                    "minimum_learning_rate": min(selected_config["learning_rate"], 0.000001),
                    "learning_rate_improvement_threshold": 0.001,
                    "lora_rank": selected_config["lora_rank"],
                    "checkpoint_interval": 1,
                    "defer_adapter_export": False,
                    "adaptive_recovery": True,
                    "rank_pattern": None,
                    "output_policy": "resume",
                }
                # Resume only to finalize the already-trained checkpoint; total step
                # count is unchanged, so optimizer/RNG state is preserved.
                with _compute_admission(
                    compute_scheduler,
                    device_id=scheduled_device_id,
                    reservation=compute_reservation,
                    profile=compute_admission_profile,
                    pause_event=pause_event,
                    deadline=deadline,
                ) as finalization_admission:
                    finalized = _run_worker_process(
                        final_config,
                        job_home=Path(selected_adapter_work).parent / "job-history-finalize",
                        trial_id=selected_id,
                        store=store,
                        experiment_id=experiment_id,
                        deadline=deadline,
                        cancel_event=finalization_admission.cancel_event,
                    )
                if finalized.get("adapter_finalized") is not True:
                    raise AutonomousTrainingError("Selected checkpoint did not finalize its adapter files.")
                work_hashes = _hash_adapter_directory(selected_adapter_work)
            if selected.get("adapter_finalized") is not True:
                if finalized is None:
                    finalized = {"adapter_finalized": True, "recovered_artifacts": work_hashes}
                store.update_trial(experiment_id, selected_id, {
                    "finalization_result": finalized,
                    "adapter_finalized": True,
                    "finalized_adapter_sha256": work_hashes,
                    "finalization_recovered": bool(finalized and "recovered_artifacts" in finalized),
                })
            elif selected.get("adapter_finalized") is True:
                work_hashes = _hash_adapter_directory(selected_adapter_work)
                if finalized is None:
                    finalized = {"adapter_finalized": True, "recovered_artifacts": work_hashes}
        else:
            raise AutonomousTrainingError("Selected trial has no promotable checkpoint.")
        with _compute_admission(
            compute_scheduler,
            device_id=scheduled_device_id,
            reservation=compute_reservation,
            profile=compute_admission_profile,
            pause_event=pause_event,
            deadline=deadline,
        ) as final_validation_admission:
            final_validation = evaluate_adapter(
                model_path,
                selected_adapter_work,
                validation_dataset,
                text_field=request.text_field,
                sequence_length=request.sequence_length,
                deadline=deadline,
                cancel_event=final_validation_admission.cancel_event,
            )
        expected_export_hashes = _hash_adapter_directory(selected_adapter_work)
        if any(output_dir.iterdir()):
            artifact_hashes = _hash_adapter_directory(output_dir)
            if artifact_hashes != expected_export_hashes:
                raise AutonomousTrainingError("Existing export files do not match the verified selected trial; recovery was refused.")
        else:
            artifact_hashes = _copy_and_hash_adapter(selected_adapter_work, output_dir)
        if time.monotonic() >= deadline:
            raise TimeoutError("Experiment time budget expired before adapter reload verification.")
        store.update_trial(experiment_id, selected_id, {
            "export_artifacts": artifact_hashes,
            "final_validation_metrics": final_validation,
        })
        with _compute_admission(
            compute_scheduler,
            device_id=scheduled_device_id,
            reservation=compute_reservation,
            profile=compute_admission_profile,
            pause_event=pause_event,
            deadline=deadline,
        ) as reload_admission:
            reload_check = _adapter_reload_check(model_path, output_dir, "Kriya local adapter reload check.")
        with _compute_admission(
            compute_scheduler,
            device_id=scheduled_device_id,
            reservation=compute_reservation,
            profile=compute_admission_profile,
            pause_event=pause_event,
            deadline=deadline,
        ) as test_admission:
            test_evaluation = evaluate_adapter(
                model_path,
                output_dir,
                test_dataset,
                text_field=request.text_field,
                sequence_length=request.sequence_length,
                deadline=deadline,
                cancel_event=test_admission.cancel_event,
            )
        for row in persisted:
            if row.get("id") != selected_id and row.get("status") in {"running", "promoted"}:
                store.transition_trial(experiment_id, row["id"], "completed", {
                    "selection_status": "not_selected",
                    "selection_reason": "Measured validation Pareto/objective ranking selected another candidate.",
                })
        report_trial_records = store.list_trials(experiment_id)
        total_elapsed_seconds = request.time_budget_seconds - max(0.0, deadline - time.monotonic())
        measured_training_seconds = 0.0
        for row in report_trial_records:
            for stage in row.get("stage_records", []):
                measurement = stage.get("training_measurements", {}) if isinstance(stage, dict) else {}
                elapsed = measurement.get("elapsed_seconds") if isinstance(measurement, dict) else None
                if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
                    measured_training_seconds += max(0.0, float(elapsed))
        measured_training_seconds += max(
            0.0,
            float(((finalized.get("training_measurements") or {}).get("elapsed_seconds") or 0.0))
            if isinstance(finalized.get("training_measurements"), dict) else 0.0,
        )
        report = {
            "experiment_id": experiment_id,
            "status": "completed",
            "objective": request.objective,
            "search_decisions": _safe_search_decisions(candidate_plan),
            "promotion_decision": (store.get_experiment(experiment_id) or {}).get("promotion_decision"),
            "selected_trial_id": selected_id,
            "selected_config": selected_config,
            "selected_validation_metrics": final_validation,
            "held_out_test_metrics": test_evaluation,
            "pareto_trial_ids": [row.get("id") for row in frontier],
            "candidate_count": len(candidate_by_id),
            "warm_start_experiment_count": len(warm_start_experiment_ids),
            "warm_start_observation_count": len(warm_start_observations),
            "resource_budget": {
                "time_budget_seconds": request.time_budget_seconds,
                "elapsed_seconds": total_elapsed_seconds,
                "measured_training_seconds": measured_training_seconds,
                "search_and_evaluation_overhead_seconds": max(0.0, total_elapsed_seconds - measured_training_seconds),
                "memory_budget_bytes": request.memory_budget_bytes,
                "estimated_memory": request_payload["estimated_memory"],
            },
            "dataset": {
                "source_fingerprint": source_fingerprint,
                "split_manifest_sha256": split_manifest_sha256,
                "train_path": str(train_dataset),
                "validation_path": str(validation_dataset),
                "test_path": str(test_dataset),
                "test_used_for_selection": False,
            },
            "model": {"path": str(model_path), "fingerprint": model_fingerprint, "architecture": inspection.architecture, "model_type": inspection.model_type},
            "hardware": asdict(hardware),
            "backend": backend,
            "compute_admission": {
                **compute_admission_profile,
                "finalization": finalization_admission.metadata if finalization_admission is not None else None,
                "final_validation": final_validation_admission.metadata,
                "adapter_reload": reload_admission.metadata,
                "held_out_test": test_admission.metadata,
            },
            "adapter": {"path": str(output_dir), "sha256": artifact_hashes, "reload_check": reload_check},
            "trial_records": [
                {**row, "selection": next((decision for decision in _safe_search_decisions(candidate_plan) if decision["trial_id"] == row.get("id")), None)}
                for row in store.list_trials(experiment_id)
            ],
            "limitations": [
                "MPS and CPU allocator peak counters may be unavailable or process-scoped.",
                "Validation next-token accuracy is a proxy and does not establish downstream task quality.",
                "Gradient probe based nonuniform rank allocation remains inactive until a bounded model probe is added to the engine.",
            ],
        }
        selected_record = next((row for row in store.list_trials(experiment_id) if row.get("id") == selected_id), None)
        if selected_record and selected_record.get("status") != "completed":
            store.transition_trial(experiment_id, selected_id, "completed", {"adapter_artifacts": artifact_hashes, "reload_check": reload_check, "final_validation_metrics": final_validation})
        safe_decisions_by_trial = {decision["trial_id"]: decision for decision in _safe_search_decisions(candidate_plan)}
        report["trial_records"] = [
            {**row, "selection": safe_decisions_by_trial.get(str(row.get("id")))}
            for row in store.list_trials(experiment_id)
        ]
        remaining_seconds = max(0.0, deadline - time.monotonic())
        report["resource_budget"]["elapsed_seconds"] = request.time_budget_seconds - remaining_seconds
        store.transition_experiment(experiment_id, "completed", {
            "selected_trial_id": selected_id,
            "report": report,
            "remaining_budget_seconds": remaining_seconds,
            "budget_deadline_unix": None,
            "pause_requested": False,
        })
        _release_runner_claim(store, experiment_id, claim_token)
        return report
    except BaseException as exc:
        try:
            current = store.get_experiment(experiment_id)
            if current and current.get("status") == "running":
                should_pause = isinstance(exc, (InterruptedError, KeyboardInterrupt)) or pause_event.is_set()
                target = "paused" if should_pause else "failed"
                store.transition_experiment(experiment_id, target, {
                    "failure": {"type": type(exc).__name__, "message": str(exc)[:500]},
                    "remaining_budget_seconds": max(0.0, deadline - time.monotonic()),
                    "budget_deadline_unix": None,
                    "pause_requested": False,
                    "pause_reason": "cooperative_cancellation_or_interruption" if should_pause else None,
                })
            elif current and current.get("status") == "paused":
                store.update_experiment(experiment_id, {
                    "remaining_budget_seconds": max(0.0, deadline - time.monotonic()),
                    "budget_deadline_unix": None,
                    "pause_requested": False,
                })
        except Exception:
            pass
        _release_runner_claim(store, experiment_id, claim_token)
        raise


def _background_runner(request: AutonomousTrainingRequest, *, workspace_root: Path, store: Any, claim_token: str) -> None:
    experiment_id = _experiment_id_for(request)
    thread = threading.current_thread()
    try:
        run_autonomous_experiment(
            request,
            workspace_root=workspace_root,
            store=store,
            _claim_token=claim_token,
        )
    except BaseException as exc:
        try:
            record = store.get_experiment(experiment_id)
            if record and record.get("status") == "created":
                store.transition_experiment(experiment_id, "running", {
                    "started_unix": time.time(),
                    "remaining_budget_seconds": _remaining_budget(record) or request.time_budget_seconds,
                })
                record = store.get_experiment(experiment_id)
            if record and record.get("status") == "running":
                pause_requested = bool(record.get("pause_requested")) or isinstance(exc, (InterruptedError, KeyboardInterrupt))
                store.transition_experiment(experiment_id, "paused" if pause_requested else "failed", {
                    "failure": {"type": type(exc).__name__, "message": str(exc)[:500]},
                    "remaining_budget_seconds": _remaining_budget(record),
                    "budget_deadline_unix": None,
                    "pause_requested": False,
                    "pause_reason": "cooperative_cancellation_or_interruption" if pause_requested else None,
                })
        except Exception:
            pass
    finally:
        _release_runner_claim(store, experiment_id, claim_token)
        with _BACKGROUND_RUNS_LOCK:
            if _BACKGROUND_RUNS.get(experiment_id) is thread:
                _BACKGROUND_RUNS.pop(experiment_id, None)


def _launch_background_runner(request: AutonomousTrainingRequest, *, workspace_root: Path, store: Any, claim_token: str) -> dict[str, Any]:
    experiment_id = _experiment_id_for(request)
    with _BACKGROUND_RUNS_LOCK:
        current_thread = _BACKGROUND_RUNS.get(experiment_id)
        if current_thread is not None and current_thread.is_alive():
            record = store.get_experiment(experiment_id)
            if record is None:
                raise AutonomousTrainingError("The persisted experiment record disappeared.")
            return record
        worker = threading.Thread(
            target=_background_runner,
            kwargs={"request": request, "workspace_root": workspace_root, "store": store, "claim_token": claim_token},
            name=f"kriya-auto-{experiment_id[:10]}",
            daemon=True,
        )
        _BACKGROUND_RUNS[experiment_id] = worker
        try:
            worker.start()
        except RuntimeError:
            _BACKGROUND_RUNS.pop(experiment_id, None)
            record = store.get_experiment(experiment_id)
            if record and record.get("status") == "created":
                store.transition_experiment(experiment_id, "running", {
                    "started_unix": time.time(), "remaining_budget_seconds": request.time_budget_seconds,
                })
                store.transition_experiment(experiment_id, "failed", {
                    "failure": {"type": "ThreadStartError", "message": "Could not start the local autonomous runner."},
                    "remaining_budget_seconds": request.time_budget_seconds,
                })
            raise AutonomousTrainingError("Could not start the local autonomous runner.") from None
    record = store.get_experiment(experiment_id)
    if record is None:
        raise AutonomousTrainingError("The persisted experiment record disappeared after start.")
    return record


def start_autonomous_experiment(
    request: AutonomousTrainingRequest,
    *,
    workspace_root: Path,
    store: Any | None = None,
) -> dict[str, Any]:
    """Persist and start one autonomous run in a background local thread.

    This background helper is for long-running service processes. Command-line
    callers should use :func:`run_autonomous_experiment` and stay attached
    until completion; an interrupted service thread leaves a durable experiment
    that can be inspected and resumed later.
    """
    _validate_request(request)
    root = Path(workspace_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Workspace root must be an existing directory.")
    experiment_id = _experiment_id_for(request)
    if request.experiment_id is None:
        request = dataclass_replace(request, experiment_id=experiment_id)
    resolved_store = _store_for_workspace(root, store)
    existing = resolved_store.get_experiment(experiment_id)
    if existing is not None:
        if not _request_matches(existing, request, root):
            raise AutonomousTrainingError("This experiment ID already exists with different request inputs.")
        if existing.get("status") == "completed":
            return existing
        if existing.get("status") == "paused":
            return existing
        owner_state = _process_identity_state(existing.get("runner_process_identity"))
        if owner_state == "alive":
            return existing
        if owner_state == "unknown":
            raise AutonomousTrainingError("The existing autonomous runner cannot be proven inactive.")
        return resume_autonomous_experiment(experiment_id, workspace_root=root, store=resolved_store)
    claim_token = uuid.uuid4().hex
    payload = _request_record(request, root)
    payload.update({
        "runner_process_identity": _runner_identity(),
        "runner_token": claim_token,
        "runner_claimed_unix": time.time(),
        "remaining_budget_seconds": request.time_budget_seconds,
        "pause_requested": False,
    })
    resolved_store.create_experiment(experiment_id, payload)
    return _launch_background_runner(
        request,
        workspace_root=root,
        store=resolved_store,
        claim_token=claim_token,
    )


def get_autonomous_experiment(
    experiment_id: str,
    *,
    workspace_root: Path,
    store: Any | None = None,
) -> dict[str, Any] | None:
    """Read one durable autonomous experiment and reconcile proven-dead workers."""
    if not isinstance(experiment_id, str) or not experiment_id or len(experiment_id) > 64 or any(
        ch not in "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_" for ch in experiment_id
    ):
        raise ValueError("Experiment ID must contain at most 64 safe identifier characters.")
    root = Path(workspace_root).resolve(strict=True)
    resolved_store = _store_for_workspace(root, store)
    record = resolved_store.get_experiment(experiment_id)
    if record is None:
        return None
    resolved_store.reconcile_stale_workers()
    try:
        _recover_interrupted_runner(resolved_store, record)
    except AutonomousTrainingError:
        pass
    return resolved_store.get_experiment(experiment_id)


def cancel_autonomous_experiment(
    experiment_id: str,
    *,
    workspace_root: Path,
    store: Any | None = None,
) -> dict[str, Any] | None:
    """Request a safe pause; a later resume continues only from verified state."""
    record = get_autonomous_experiment(experiment_id, workspace_root=workspace_root, store=store)
    if record is None or record.get("status") in {"completed", "failed", "cancelled", "paused"}:
        return record
    resolved_store = _store_for_workspace(Path(workspace_root).resolve(strict=True), store)
    if record.get("status") in {"created", "running"}:
        resolved_store.update_experiment(experiment_id, {
            "pause_requested": True,
            "cancel_requested_unix": time.time(),
        })
    return resolved_store.get_experiment(experiment_id)


def resume_autonomous_experiment(
    experiment_id: str,
    *,
    workspace_root: Path,
    store: Any | None = None,
) -> dict[str, Any]:
    """Resume a paused or interrupted run from verified persisted state."""
    if not isinstance(experiment_id, str) or not experiment_id or len(experiment_id) > 64 or any(
        ch not in "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_" for ch in experiment_id
    ):
        raise ValueError("Experiment ID must contain at most 64 safe identifier characters.")
    root = Path(workspace_root).resolve(strict=True)
    resolved_store = _store_for_workspace(root, store)
    record = resolved_store.get_experiment(experiment_id)
    if record is None:
        raise KeyError(f"Experiment was not found: {experiment_id}")
    if record.get("status") == "completed":
        return record
    if record.get("status") in {"failed", "cancelled"}:
        raise AutonomousTrainingError("This experiment is terminal and cannot be resumed.")
    if record.get("status") == "running":
        owner_state = _process_identity_state(record.get("runner_process_identity"))
        if owner_state == "alive":
            return record
        if owner_state == "unknown":
            raise AutonomousTrainingError("The previous experiment runner may still be active; resume was refused.")
        record = _recover_interrupted_runner(resolved_store, record)
    elif record.get("status") == "created":
        owner_state = _process_identity_state(record.get("runner_process_identity"))
        if owner_state == "alive":
            return record
        if owner_state == "unknown":
            raise AutonomousTrainingError("The previous experiment runner cannot be proven inactive; resume was refused.")
    elif record.get("status") == "paused":
        owner_state = _process_identity_state(record.get("runner_process_identity"))
        if owner_state == "alive":
            return record
        if owner_state == "unknown":
            raise AutonomousTrainingError("The paused experiment still has an unknown runner owner; resume was refused.")
    if record.get("status") not in {"paused", "created"}:
        raise AutonomousTrainingError("The persisted experiment is not resumable.")
    _ensure_trial_workers_idle(resolved_store, experiment_id)
    raw_request = record.get("request")
    if not isinstance(raw_request, dict):
        raw_request = {
            name: record.get(name)
            for name in (
                "model_path", "dataset_path", "output_dir", "objective", "time_budget_seconds",
                "memory_budget_bytes", "max_steps", "max_trials", "sequence_length", "text_field", "seed", "experiment_id",
            )
        }
    raw_request["experiment_id"] = experiment_id
    try:
        request = AutonomousTrainingRequest(**raw_request)
    except (TypeError, ValueError) as exc:
        raise AutonomousTrainingError("The persisted experiment request is invalid; resume was refused.") from exc
    _validate_request(request)
    claim_token = _claim_runner(resolved_store, experiment_id)
    try:
        return _launch_background_runner(
            request,
            workspace_root=root,
            store=resolved_store,
            claim_token=claim_token,
        )
    except BaseException:
        _release_runner_claim(resolved_store, experiment_id, claim_token)
        raise
