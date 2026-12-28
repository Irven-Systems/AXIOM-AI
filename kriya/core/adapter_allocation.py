"""Plan a conservative LoRA adapter training-state budget.

The estimates in this module cover adapter parameters, gradients, and Adam
optimizer state only. They do not estimate base-model weights, activations,
temporary kernels, or device allocator fragmentation and cannot prove that a
training run will fit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

_MAX_TARGETS = 256
_MAX_RANK = 64
_MAX_DIMENSION = 1_000_000
_MAX_COPIES = 100_000
_MAX_BUDGET_BYTES = 2**63 - 1
_DEFAULT_SAFETY_FACTOR = 1.25


@dataclass(frozen=True)
class AdapterTargetShape:
    """A supported dense projection shape and its number of layer copies."""

    name: str
    in_features: int
    out_features: int
    copies: int = 1


@dataclass(frozen=True)
class AdapterRankEstimate:
    """Estimated trainable adapter state for one uniform LoRA rank."""

    rank: int
    trainable_parameters: int
    estimated_training_state_bytes: int
    fits_budget: bool | None


@dataclass(frozen=True)
class AdapterAllocationPlan:
    """Bounded rank recommendation based only on the supplied adapter budget."""

    status: Literal["ready", "unknown_budget", "insufficient_budget"]
    selected_rank: int | None
    minimum_rank: int
    preferred_rank: int
    remaining_memory_bytes: int | None
    target_names: tuple[str, ...]
    rank_estimates: tuple[AdapterRankEstimate, ...]
    assumptions: tuple[str, ...]


def _bounded_positive_int(name: str, value: object, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= maximum
    ):
        raise ValueError(f"{name} must be an integer between 1 and {maximum}.")
    return value


def _validate_targets(targets: object) -> tuple[AdapterTargetShape, ...]:
    if not isinstance(targets, (list, tuple)) or not targets:
        raise ValueError("targets must be a non-empty list or tuple of adapter shapes.")
    if len(targets) > _MAX_TARGETS:
        raise ValueError(f"targets cannot contain more than {_MAX_TARGETS} entries.")

    validated: list[AdapterTargetShape] = []
    seen: set[str] = set()
    for target in targets:
        if not isinstance(target, AdapterTargetShape):
            raise ValueError("each target must be an AdapterTargetShape.")
        if (
            not isinstance(target.name, str)
            or not target.name.strip()
            or len(target.name) > 128
        ):
            raise ValueError(
                "target names must be non-empty strings of at most 128 characters."
            )
        name = target.name.strip()
        if name in seen:
            raise ValueError(
                "target names must be unique; combine repeated layers with copies."
            )
        seen.add(name)
        in_features = _bounded_positive_int(
            "in_features", target.in_features, _MAX_DIMENSION
        )
        out_features = _bounded_positive_int(
            "out_features", target.out_features, _MAX_DIMENSION
        )
        copies = _bounded_positive_int("copies", target.copies, _MAX_COPIES)
        validated.append(
            AdapterTargetShape(
                name=name,
                in_features=in_features,
                out_features=out_features,
                copies=copies,
            )
        )
    return tuple(sorted(validated, key=lambda item: item.name))


def plan_adapter_allocation(
    targets: list[AdapterTargetShape] | tuple[AdapterTargetShape, ...],
    remaining_memory_bytes: int | None,
    *,
    minimum_rank: int = 1,
    preferred_rank: int = 16,
    parameter_bytes: int = 4,
    gradient_bytes: int = 4,
    optimizer_state_bytes: int = 8,
    safety_factor: float = _DEFAULT_SAFETY_FACTOR,
) -> AdapterAllocationPlan:
    """Choose the highest bounded uniform LoRA rank that fits the given budget.

    ``remaining_memory_bytes`` is an explicitly supplied budget for adapter
    training state only. Pass ``None`` when it is unknown; in that case the
    function reports per-rank estimates but selects no rank.

    The state estimate is ``parameters * (parameter_bytes + gradient_bytes +
    optimizer_state_bytes) * safety_factor`` rounded up. The caller must reserve
    memory for the base model, activations, temporary tensors, and runtime use
    separately. A recommendation does not imply that a rank will improve model
    quality.
    """
    normalized_targets = _validate_targets(targets)
    minimum = _bounded_positive_int("minimum_rank", minimum_rank, _MAX_RANK)
    preferred = _bounded_positive_int("preferred_rank", preferred_rank, _MAX_RANK)
    if minimum > preferred:
        raise ValueError("minimum_rank cannot exceed preferred_rank.")

    for name, value in (
        ("parameter_bytes", parameter_bytes),
        ("gradient_bytes", gradient_bytes),
        ("optimizer_state_bytes", optimizer_state_bytes),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= 64
        ):
            raise ValueError(f"{name} must be an integer between 1 and 64.")

    if remaining_memory_bytes is not None and (
        isinstance(remaining_memory_bytes, bool)
        or not isinstance(remaining_memory_bytes, int)
        or not 0 <= remaining_memory_bytes <= _MAX_BUDGET_BYTES
    ):
        raise ValueError(
            f"remaining_memory_bytes must be an integer from 0 through {_MAX_BUDGET_BYTES}, or None."
        )
    if isinstance(safety_factor, bool) or not isinstance(safety_factor, (int, float)):
        raise ValueError("safety_factor must be finite and between 1.0 and 4.0.")
    try:
        safety = float(safety_factor)
    except (OverflowError, TypeError, ValueError):
        raise ValueError("safety_factor must be finite and between 1.0 and 4.0.") from None
    if not math.isfinite(safety) or not 1.0 <= safety <= 4.0:
        raise ValueError("safety_factor must be finite and between 1.0 and 4.0.")

    projection_parameters_per_rank = sum(
        (target.in_features + target.out_features) * target.copies
        for target in normalized_targets
    )
    bytes_per_parameter = parameter_bytes + gradient_bytes + optimizer_state_bytes
    rank_estimates: list[AdapterRankEstimate] = []
    selected_rank: int | None = None
    for rank in range(minimum, preferred + 1):
        parameters = projection_parameters_per_rank * rank
        estimated_bytes = math.ceil(parameters * bytes_per_parameter * safety)
        fits = (
            None
            if remaining_memory_bytes is None
            else estimated_bytes <= remaining_memory_bytes
        )
        rank_estimates.append(
            AdapterRankEstimate(
                rank=rank,
                trainable_parameters=parameters,
                estimated_training_state_bytes=estimated_bytes,
                fits_budget=fits,
            )
        )
        if fits is True:
            selected_rank = rank

    if remaining_memory_bytes is None:
        status: Literal["ready", "unknown_budget", "insufficient_budget"] = (
            "unknown_budget"
        )
    elif selected_rank is None:
        status = "insufficient_budget"
    else:
        status = "ready"

    return AdapterAllocationPlan(
        status=status,
        selected_rank=selected_rank,
        minimum_rank=minimum,
        preferred_rank=preferred,
        remaining_memory_bytes=remaining_memory_bytes,
        target_names=tuple(target.name for target in normalized_targets),
        rank_estimates=tuple(rank_estimates),
        assumptions=(
            "All supplied target projections receive the same LoRA rank.",
            "Parameter counts use r * (in_features + out_features) per projection "
            "copy.",
            "Training-state bytes include adapter parameters, gradients, and "
            "optimizer state only.",
            "Base-model weights, activations, temporary kernels, and allocator "
            "fragmentation are excluded.",
            "The estimated budget fit does not establish model fit or predict "
            "quality improvement.",
        ),
    )
