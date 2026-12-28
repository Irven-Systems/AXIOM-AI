from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

from .hardware import HardwareProfile


@dataclass(frozen=True)
class OptimizationPlan:
    quantization: str
    context_length: int
    target_tps: float | None
    benchmark_required: bool = True


MAX_CONFIGURATION_SEARCH_SPACE = 256
MAX_CONFIGURATION_EVALUATIONS = 64
MAX_CONFIGURATION_PARAMETERS = 32
MIN_CONFIGURATION_INTEGER = -(2**63)
MAX_CONFIGURATION_INTEGER = 2**63 - 1


class SearchCancelled(Exception):
    """Raised by a cooperative evaluator when a sweep is cancelled."""


@dataclass(frozen=True)
class SearchBudget:
    """Cooperative budget that an evaluator can poll while doing one trial."""

    deadline: float | None
    cancellation_requested: Callable[[], bool]

    @property
    def remaining_seconds(self) -> float | None:
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - time.monotonic())

    @property
    def is_cancelled(self) -> bool:
        return self.cancellation_requested() or (
            self.deadline is not None and time.monotonic() >= self.deadline
        )

    def check(self) -> None:
        if self.is_cancelled:
            raise SearchCancelled("configuration search cancelled or out of time")


@dataclass(frozen=True)
class ConfigurationEvaluation:
    config: dict[str, str | int | float | bool]
    metrics: dict[str, float]
    feasible: bool
    constraint_failures: tuple[str, ...]
    error: str | None
    elapsed_seconds: float
    objective_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConfigurationSearchResult:
    objective: str
    status: str
    selected: ConfigurationEvaluation | None
    evaluations: tuple[ConfigurationEvaluation, ...]
    candidate_count: int
    evaluation_budget: int
    elapsed_seconds: float
    cancellation_scope: str = (
        "cooperative cancellation between evaluations; "
        "long-running evaluators may poll SearchBudget"
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finite_limit(
    name: str, value: float | None, *, allow_zero: bool = False
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number.") from None
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "greater than zero"
        raise ValueError(f"{name} must be finite and {qualifier}.")
    return number


def _candidate(
    value: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | float | bool]]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError("Each search candidate must be a non-empty mapping.")
    if len(value) > MAX_CONFIGURATION_PARAMETERS:
        raise ValueError(
            f"Each search candidate may contain at most {MAX_CONFIGURATION_PARAMETERS} parameters."
        )
    result: dict[str, str | int | float | bool] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key or len(key) > 100:
            raise ValueError(
                "Candidate keys must be non-empty strings of 100 characters or fewer."
            )
        if isinstance(item, bool):
            result[key] = item
        elif isinstance(item, int) and MIN_CONFIGURATION_INTEGER <= item <= MAX_CONFIGURATION_INTEGER:
            result[key] = item
        elif isinstance(item, float) and math.isfinite(item):
            result[key] = item
        elif isinstance(item, str) and len(item) <= 256:
            result[key] = item
        else:
            raise ValueError("Candidate values must be finite JSON scalars within supported bounds.")
    result = {key: result[key] for key in sorted(result)}
    return json.dumps(result, sort_keys=True, separators=(",", ":")), result


def _metrics(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError("evaluator must return a mapping of measured metrics")
    result: dict[str, float] = {}
    for name in ("tokens_per_second", "peak_memory_gb", "quality_score"):
        raw = value.get(name)
        if raw is None:
            continue
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{name} must be numeric")
        try:
            number = float(raw)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(f"{name} must be finite and within its supported range") from None
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{name} must be finite and non-negative")
        if name == "peak_memory_gb" and number == 0:
            raise ValueError("peak_memory_gb must be greater than zero")
        if name == "quality_score" and number > 1:
            raise ValueError("quality_score must be between zero and one")
        result[name] = number
    if not result:
        raise ValueError("evaluator returned no supported measured metrics")
    return result


def _rank(
    evaluations: list[ConfigurationEvaluation], priority: str
) -> list[ConfigurationEvaluation]:
    rows = [row for row in evaluations if row.feasible and row.error is None]
    canonical = lambda row: json.dumps(
        row.config, sort_keys=True, separators=(",", ":")
    )
    if not rows:
        return []
    if priority == "speed":
        return sorted(
            rows,
            key=lambda row: (
                -row.metrics.get("tokens_per_second", -1.0),
                -row.metrics.get("quality_score", -1.0),
                row.metrics.get("peak_memory_gb", math.inf),
                canonical(row),
            ),
        )
    if priority == "quality":
        return sorted(
            rows,
            key=lambda row: (
                -row.metrics.get("quality_score", -1.0),
                -row.metrics.get("tokens_per_second", -1.0),
                row.metrics.get("peak_memory_gb", math.inf),
                canonical(row),
            ),
        )
    if priority == "memory":
        return sorted(
            rows,
            key=lambda row: (
                row.metrics.get("peak_memory_gb", math.inf),
                -row.metrics.get("tokens_per_second", -1.0),
                -row.metrics.get("quality_score", -1.0),
                canonical(row),
            ),
        )

    metrics = [
        name
        for name in ("quality_score", "tokens_per_second", "peak_memory_gb")
        if any(name in row.metrics for row in rows)
    ]
    scores = {canonical(row): 0.0 for row in rows}
    for name in metrics:
        observed = [row for row in rows if name in row.metrics]
        observed.sort(
            key=lambda row: (
                row.metrics[name] if name == "peak_memory_gb" else -row.metrics[name],
                canonical(row),
            )
        )
        start = 0
        while start < len(observed):
            end = start + 1
            while (
                end < len(observed)
                and observed[end].metrics[name] == observed[start].metrics[name]
            ):
                end += 1
            midrank = (start + end - 1) / 2
            score = 1.0 if len(observed) == 1 else 1.0 - midrank / (len(observed) - 1)
            for row in observed[start:end]:
                scores[canonical(row)] += score / len(metrics)
            start = end
    ranked = [replace(row, objective_score=scores[canonical(row)]) for row in rows]
    return sorted(
        ranked,
        key=lambda row: (
            -(row.objective_score or 0.0),
            -row.metrics.get("quality_score", -1.0),
            -row.metrics.get("tokens_per_second", -1.0),
            row.metrics.get("peak_memory_gb", math.inf),
            canonical(row),
        ),
    )


def search_configurations(
    candidates: Sequence[Mapping[str, Any]],
    evaluator: Callable[
        [Mapping[str, str | int | float | bool], SearchBudget], Mapping[str, Any]
    ],
    *,
    priority: str = "balanced",
    target_tps: float | None = None,
    max_memory_gb: float | None = None,
    min_quality_score: float | None = None,
    max_evaluations: int = 24,
    max_elapsed_seconds: float | None = None,
    cancellation_requested: Callable[[], bool] | None = None,
) -> ConfigurationSearchResult:
    """Run a bounded, caller-evaluated search and compare measured results.

    This helper does not start training or benchmark processes. The caller owns
    evaluation and can poll ``SearchBudget`` inside long trials. Search spaces
    are capped at 256 candidates and evaluation budgets at 64 trials.
    """
    if priority not in {"balanced", "speed", "quality", "memory"}:
        raise ValueError("priority must be balanced, speed, quality, or memory")
    if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int):
        raise ValueError("max_evaluations must be an integer")
    if not 1 <= max_evaluations <= MAX_CONFIGURATION_EVALUATIONS:
        raise ValueError(
            f"max_evaluations must be between 1 and {MAX_CONFIGURATION_EVALUATIONS}"
        )
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise ValueError("candidates must be a finite sequence")
    if not candidates:
        raise ValueError("at least one search candidate is required")
    if len(candidates) > MAX_CONFIGURATION_SEARCH_SPACE:
        raise ValueError(
            f"search space cannot exceed {MAX_CONFIGURATION_SEARCH_SPACE} candidates"
        )
    if not callable(evaluator):
        raise ValueError("evaluator must be callable")
    if cancellation_requested is not None and not callable(cancellation_requested):
        raise ValueError("cancellation_requested must be callable")

    target = _finite_limit("target_tps", target_tps, allow_zero=True)
    memory_limit = _finite_limit("max_memory_gb", max_memory_gb)
    quality_floor = _finite_limit(
        "min_quality_score", min_quality_score, allow_zero=True
    )
    time_limit = _finite_limit("max_elapsed_seconds", max_elapsed_seconds)
    if quality_floor is not None and quality_floor > 1:
        raise ValueError("min_quality_score must be between zero and one")
    cancel = (
        cancellation_requested
        if cancellation_requested is not None
        else (lambda: False)
    )

    unique: dict[str, dict[str, str | int | float | bool]] = {}
    for item in candidates:
        key, config = _candidate(item)
        unique.setdefault(key, config)
    ordered = [(key, unique[key]) for key in sorted(unique)]
    started = time.monotonic()
    deadline = started + time_limit if time_limit is not None else None
    budget = SearchBudget(deadline, cancel)
    expected_metric = {
        "speed": "tokens_per_second",
        "quality": "quality_score",
        "memory": "peak_memory_gb",
    }.get(priority)
    evaluations: list[ConfigurationEvaluation] = []
    status = "complete"

    for _, config in ordered[:max_evaluations]:
        if budget.is_cancelled:
            status = (
                "time_budget_exhausted"
                if deadline is not None and time.monotonic() >= deadline
                else "cancelled"
            )
            break
        trial_started = time.monotonic()
        try:
            budget.check()
            measured = _metrics(evaluator(dict(config), budget))
            failures = []
            if target is not None and measured.get("tokens_per_second", -1.0) < target:
                failures.append("target_tps")
            if (
                memory_limit is not None
                and measured.get("peak_memory_gb", math.inf) > memory_limit
            ):
                failures.append("max_memory_gb")
            if (
                quality_floor is not None
                and measured.get("quality_score", -1.0) < quality_floor
            ):
                failures.append("min_quality_score")
            if expected_metric is not None and expected_metric not in measured:
                failures.append("objective_metric_missing")
            evaluations.append(
                ConfigurationEvaluation(
                    config=dict(config),
                    metrics=measured,
                    feasible=not failures,
                    constraint_failures=tuple(failures),
                    error=None,
                    elapsed_seconds=max(0.0, time.monotonic() - trial_started),
                )
            )
        except SearchCancelled:
            status = (
                "time_budget_exhausted"
                if deadline is not None and time.monotonic() >= deadline
                else "cancelled"
            )
            break
        except Exception as exc:  # noqa: BLE001 - isolate a failed candidate
            evaluations.append(
                ConfigurationEvaluation(
                    config=dict(config),
                    metrics={},
                    feasible=False,
                    constraint_failures=(),
                    error=type(exc).__name__,
                    elapsed_seconds=max(0.0, time.monotonic() - trial_started),
                )
            )
        if budget.is_cancelled:
            status = (
                "time_budget_exhausted"
                if deadline is not None and time.monotonic() >= deadline
                else "cancelled"
            )
            break

    if status == "complete" and len(ordered) > max_evaluations:
        status = "evaluation_budget_exhausted"
    ranked = _rank(evaluations, priority)
    if status == "complete" and not ranked:
        status = (
            "all_evaluations_failed"
            if evaluations and all(row.error for row in evaluations)
            else "no_feasible_candidate"
        )
    ranked_by_config = {
        json.dumps(row.config, sort_keys=True, separators=(",", ":")): row
        for row in ranked
    }
    final_evaluations = tuple(
        ranked_by_config.get(
            json.dumps(row.config, sort_keys=True, separators=(",", ":")), row
        )
        for row in evaluations
    )
    selected = ranked[0] if ranked else None
    return ConfigurationSearchResult(
        objective=priority,
        status=status,
        selected=selected,
        evaluations=final_evaluations,
        candidate_count=len(ordered),
        evaluation_budget=max_evaluations,
        elapsed_seconds=max(0.0, time.monotonic() - started),
    )


def recommend_plan(
    *,
    parameter_count_b: float,
    hardware: HardwareProfile,
    priority: str = "balanced",
    target_tps: float | None = None,
    context_length: int = 8192,
) -> OptimizationPlan:
    # Conservative memory planning. Actual throughput requires a benchmark.
    if parameter_count_b >= 20 or parameter_count_b >= 8:
        quant = "Q4_K_M"
    elif parameter_count_b >= 3:
        quant = "Q5_K_M" if priority == "quality" else "Q4_K_M"
    else:
        quant = "Q8_0" if priority == "quality" else "Q4_K_M"
    if priority == "speed":
        quant = "Q4_K_M"
        context_length = min(context_length, 8192)
    elif priority == "quality":
        context_length = min(context_length, 16384)
    return OptimizationPlan(quant, max(512, context_length), target_tps, True)
