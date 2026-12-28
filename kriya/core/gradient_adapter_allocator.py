"""Bounded gradient-sensitivity probes and budgeted nonuniform LoRA ranks.

The probe performs one evaluation-mode forward pass and one gradient query for
caller-selected ``torch.nn.Linear`` modules. It does not update parameters or
write parameter gradients. Rank allocation is an advisory plan over explicitly
supplied target shapes and an adapter-training-state byte budget.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from kriya.core.adapter_allocation import AdapterTargetShape, plan_adapter_allocation

_MAX_TARGET_MODULES = 128
_MAX_MODULE_NAME_LENGTH = 256
_DEFAULT_MAX_BATCH_ELEMENTS = 1_000_000
_MAX_BATCH_ELEMENTS = 10_000_000
_MAX_CONTAINER_ITEMS = 256
_MAX_CONTAINER_DEPTH = 8


@dataclass(frozen=True)
class GradientSensitivity:
    """A first-order activation/gradient score for one named linear module.

    ``score`` is the mean, over module invocations, of input RMS multiplied by
    output-gradient RMS. ``invocations`` is zero when the selected module did
    not run during the supplied batch.
    """

    name: str
    score: float
    input_rms: float
    output_gradient_rms: float
    invocations: int


@dataclass(frozen=True)
class AdapterRankAssignment:
    """One target's selected rank and estimated training-state cost."""

    name: str
    rank: int
    normalized_sensitivity: float | None
    trainable_parameters: int
    estimated_training_state_bytes: int


@dataclass(frozen=True)
class SensitivityAllocationPlan:
    """A deterministic rank pattern that fits the supplied adapter budget."""

    status: Literal["ready", "unknown_budget", "insufficient_budget"]
    assignments: tuple[AdapterRankAssignment, ...]
    remaining_memory_bytes: int | None
    estimated_training_state_bytes: int | None
    fallback_used: bool
    fallback_reason: str | None
    assumptions: tuple[str, ...]

    @property
    def rank_pattern(self) -> dict[str, int]:
        """Return the selected per-module ranks in PEFT rank-pattern form."""
        return {assignment.name: assignment.rank for assignment in self.assignments}


def _load_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on optional install.
        raise RuntimeError(
            "Gradient sensitivity probing requires the optional PyTorch package."
        ) from exc
    return torch


def _validate_module_names(target_modules: object) -> tuple[str, ...]:
    if not isinstance(target_modules, (list, tuple)) or not target_modules:
        raise ValueError("target_modules must be a non-empty list or tuple of names.")
    if len(target_modules) > _MAX_TARGET_MODULES:
        raise ValueError(
            f"target_modules cannot contain more than {_MAX_TARGET_MODULES} names."
        )

    names: list[str] = []
    seen: set[str] = set()
    for name in target_modules:
        if (
            not isinstance(name, str)
            or not name.strip()
            or name != name.strip()
            or len(name) > _MAX_MODULE_NAME_LENGTH
        ):
            raise ValueError(
                "target module names must be non-empty, trimmed strings of at most "
                f"{_MAX_MODULE_NAME_LENGTH} characters."
            )
        if name in seen:
            raise ValueError("target module names must be unique.")
        seen.add(name)
        names.append(name)
    return tuple(sorted(names))


def _count_batch_tensor_elements(torch: Any, batch: object, maximum: int) -> int:
    """Bound nested tensor input size without copying or moving caller tensors."""
    total = 0

    def visit(value: object, depth: int) -> None:
        nonlocal total
        if depth > _MAX_CONTAINER_DEPTH:
            raise ValueError("batch nesting is too deep for a bounded sensitivity probe.")
        if torch.is_tensor(value):
            total += int(value.numel())
            if total > maximum:
                raise ValueError(
                    f"batch tensors cannot contain more than {maximum} elements."
                )
            return
        if isinstance(value, Mapping):
            if len(value) > _MAX_CONTAINER_ITEMS:
                raise ValueError("batch mappings cannot contain more than 256 entries.")
            for item in value.values():
                visit(item, depth + 1)
            return
        if isinstance(value, (tuple, list)):
            if len(value) > _MAX_CONTAINER_ITEMS:
                raise ValueError("batch sequences cannot contain more than 256 entries.")
            for item in value:
                visit(item, depth + 1)

    visit(batch, 0)
    return total


def _tensor_rms(torch: Any, tensor: Any) -> float:
    if tensor.numel() == 0:
        return 0.0
    value = tensor.detach().float()
    rms = torch.linalg.vector_norm(value) / math.sqrt(int(value.numel()))
    result = float(rms.item())
    if not math.isfinite(result):
        raise ValueError("The sensitivity probe produced a non-finite activation norm.")
    return result


def probe_gradient_sensitivities(
    model: Any,
    batch: object,
    loss_fn: Callable[[Any, object], Any],
    target_modules: list[str] | tuple[str, ...],
    *,
    max_batch_elements: int = _DEFAULT_MAX_BATCH_ELEMENTS,
) -> tuple[GradientSensitivity, ...]:
    """Measure named linear-module sensitivity on one caller-provided batch.

    Mapping batches are passed as keyword arguments, tuple batches as
    positional arguments, and other values as one positional argument. The
    caller's ``loss_fn`` receives ``(model_output, batch)`` and must return a
    scalar tensor. Sensitivity is estimated from per-invocation input and
    output-gradient RMS values; it is a probe score, not a quality guarantee.

    The model runs in evaluation mode under enabled autograd. All module
    training flags and parameter gradient references are restored on success or
    error. The probe performs no optimizer step and has hard caps on target
    count and nested tensor input elements.
    """
    if not callable(loss_fn):
        raise ValueError("loss_fn must be callable.")
    if (
        isinstance(max_batch_elements, bool)
        or not isinstance(max_batch_elements, int)
        or not 1 <= max_batch_elements <= _MAX_BATCH_ELEMENTS
    ):
        raise ValueError(
            f"max_batch_elements must be an integer from 1 through {_MAX_BATCH_ELEMENTS}."
        )

    torch = _load_torch()
    names = _validate_module_names(target_modules)
    modules_by_name = dict(model.named_modules())
    selected: dict[str, Any] = {}
    for name in names:
        module = modules_by_name.get(name)
        if module is None:
            raise ValueError(f"No model module is named {name!r}.")
        if not isinstance(module, torch.nn.Linear):
            raise ValueError(f"Target module {name!r} must be a torch.nn.Linear.")
        selected[name] = module

    _count_batch_tensor_elements(torch, batch, max_batch_elements)

    module_states = tuple((module, bool(module.training)) for module in model.modules())
    parameters = tuple(model.parameters())
    grad_references = tuple(parameter.grad for parameter in parameters)
    calls: dict[str, list[tuple[Any, float]]] = {name: [] for name in names}
    handles: list[Any] = []

    def make_hook(name: str) -> Callable[[Any, tuple[Any, ...], Any], None]:
        def capture(_module: Any, inputs: tuple[Any, ...], output: Any) -> None:
            if not isinstance(output, torch.Tensor):
                raise ValueError(f"Target module {name!r} did not return a tensor.")
            if not inputs or not torch.is_tensor(inputs[0]):
                raise ValueError(f"Target module {name!r} did not receive a tensor input.")
            calls[name].append((output, _tensor_rms(torch, inputs[0])))

        return capture

    try:
        for name, module in selected.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        model.eval()
        with torch.enable_grad():
            if isinstance(batch, Mapping):
                model_output = model(**batch)
            elif isinstance(batch, tuple):
                model_output = model(*batch)
            else:
                model_output = model(batch)
            loss = loss_fn(model_output, batch)
            if not torch.is_tensor(loss) or int(loss.numel()) != 1:
                raise ValueError("loss_fn must return a scalar PyTorch tensor.")

            active_pairs: list[tuple[str, float, Any]] = []
            for name in names:
                for output, input_rms in calls[name]:
                    if output.requires_grad and loss.requires_grad:
                        active_pairs.append((name, input_rms, output))

            gradient_values: tuple[Any, ...] = ()
            if active_pairs:
                gradient_values = torch.autograd.grad(
                    loss,
                    tuple(item[2] for item in active_pairs),
                    allow_unused=True,
                    create_graph=False,
                    retain_graph=False,
                )

            summaries: dict[str, list[tuple[float, float]]] = {
                name: [] for name in names
            }
            for pair, gradient in zip(active_pairs, gradient_values):
                name, input_rms, _output = pair
                grad_rms = 0.0 if gradient is None else _tensor_rms(torch, gradient)
                summaries[name].append((input_rms, grad_rms))

            result: list[GradientSensitivity] = []
            for name in names:
                values = summaries[name]
                invocation_count = len(calls[name])
                if values:
                    input_rms = sum(value[0] for value in values) / len(values)
                    grad_rms = sum(value[1] for value in values) / len(values)
                    score = sum(left * right for left, right in values) / len(values)
                else:
                    input_rms = 0.0
                    grad_rms = 0.0
                    score = 0.0
                if not all(math.isfinite(value) for value in (input_rms, grad_rms, score)):
                    raise ValueError(
                        f"The sensitivity probe produced a non-finite score for {name!r}."
                    )
                result.append(
                    GradientSensitivity(
                        name=name,
                        score=score,
                        input_rms=input_rms,
                        output_gradient_rms=grad_rms,
                        invocations=invocation_count,
                    )
                )
            sensitivities = tuple(result)
    finally:
        for handle in handles:
            handle.remove()
        for parameter, gradient in zip(parameters, grad_references):
            parameter.grad = gradient
        for module, was_training in module_states:
            module.training = was_training
        calls.clear()

    return sensitivities


def _normalize_sensitivity_inputs(
    targets: tuple[AdapterTargetShape, ...],
    sensitivities: object,
) -> tuple[dict[str, float] | None, str | None]:
    if sensitivities is None:
        return None, "probe_unavailable"
    if not isinstance(sensitivities, (list, tuple)):
        raise ValueError(
            "sensitivities must be a list or tuple of GradientSensitivity values, or None."
        )
    if not sensitivities:
        return None, "probe_underpowered_empty_results"

    raw_scores: dict[str, float] = {}
    calls_by_name: dict[str, int] = {}
    for sensitivity in sensitivities:
        if not isinstance(sensitivity, GradientSensitivity):
            raise ValueError("each sensitivity must be a GradientSensitivity.")
        if (
            not isinstance(sensitivity.name, str)
            or not sensitivity.name
            or sensitivity.name in raw_scores
        ):
            raise ValueError("sensitivity names must be non-empty and unique.")
        if (
            isinstance(sensitivity.score, bool)
            or not isinstance(sensitivity.score, (int, float))
            or sensitivity.score < 0
        ):
            raise ValueError("sensitivity scores must be finite and non-negative.")
        try:
            score = float(sensitivity.score)
        except (OverflowError, TypeError, ValueError):
            raise ValueError("sensitivity scores must be finite and non-negative.") from None
        if not math.isfinite(score):
            raise ValueError("sensitivity scores must be finite and non-negative.")
        if (
            isinstance(sensitivity.invocations, bool)
            or not isinstance(sensitivity.invocations, int)
            or sensitivity.invocations < 0
        ):
            raise ValueError("sensitivity invocation counts must be non-negative integers.")
        raw_scores[sensitivity.name] = score
        calls_by_name[sensitivity.name] = sensitivity.invocations

    expected_names = {target.name for target in targets}
    if set(raw_scores) != expected_names:
        return None, "probe_underpowered_target_mismatch"
    if any(calls_by_name[name] == 0 for name in expected_names):
        return None, "probe_underpowered_uninvoked_target"
    maximum_score = max(raw_scores.values(), default=0.0)
    if maximum_score <= 0.0:
        return None, "probe_underpowered_zero_sensitivity"
    return (
        {name: score / maximum_score for name, score in raw_scores.items()},
        None,
    )


def _make_assignments(
    targets: tuple[AdapterTargetShape, ...],
    ranks: Mapping[str, int],
    normalized_scores: Mapping[str, float] | None,
    bytes_per_parameter: int,
    safety_factor: float,
) -> tuple[AdapterRankAssignment, ...]:
    assignments: list[AdapterRankAssignment] = []
    for target in targets:
        rank = ranks[target.name]
        parameters = rank * (target.in_features + target.out_features) * target.copies
        assignments.append(
            AdapterRankAssignment(
                name=target.name,
                rank=rank,
                normalized_sensitivity=(
                    None
                    if normalized_scores is None
                    else normalized_scores.get(target.name)
                ),
                trainable_parameters=parameters,
                estimated_training_state_bytes=math.ceil(
                    parameters * bytes_per_parameter * safety_factor
                ),
            )
        )
    return tuple(assignments)


def plan_gradient_sensitive_allocation(
    target_shapes: list[AdapterTargetShape] | tuple[AdapterTargetShape, ...],
    sensitivities: list[GradientSensitivity] | tuple[GradientSensitivity, ...] | None,
    remaining_memory_bytes: int | None,
    *,
    minimum_rank: int = 1,
    preferred_rank: int = 16,
    parameter_bytes: int = 4,
    gradient_bytes: int = 4,
    optimizer_state_bytes: int = 8,
    safety_factor: float = 1.25,
) -> SensitivityAllocationPlan:
    """Plan deterministic per-target LoRA ranks within an explicit byte budget.

    Probe scores are normalized by their maximum. Each additional rank is
    selected by normalized sensitivity times a diminishing ``log(1 + 1/r)``
    utility, divided by its estimated training-state byte cost. Ties resolve by
    ascending module name. Missing, empty, zero, or incomplete probe results
    fall back to the highest fitting uniform rank from
    :func:`plan_adapter_allocation` and expose ``fallback_reason``.
    """
    uniform = plan_adapter_allocation(
        target_shapes,
        remaining_memory_bytes,
        minimum_rank=minimum_rank,
        preferred_rank=preferred_rank,
        parameter_bytes=parameter_bytes,
        gradient_bytes=gradient_bytes,
        optimizer_state_bytes=optimizer_state_bytes,
        safety_factor=safety_factor,
    )
    targets_by_name = {
        target.name.strip(): AdapterTargetShape(
            name=target.name.strip(),
            in_features=target.in_features,
            out_features=target.out_features,
            copies=target.copies,
        )
        for target in target_shapes
    }
    targets = tuple(targets_by_name[name] for name in uniform.target_names)
    normalized_scores, fallback_reason = _normalize_sensitivity_inputs(
        targets, sensitivities
    )

    bytes_per_parameter = parameter_bytes + gradient_bytes + optimizer_state_bytes
    if not isinstance(safety_factor, (int, float)) or isinstance(safety_factor, bool):
        # The existing uniform planner raises this earlier; keep local typing
        # explicit for calculations below.
        raise ValueError("safety_factor must be finite and between 1.0 and 4.0.")
    safety = float(safety_factor)

    if fallback_reason is not None:
        if uniform.selected_rank is None:
            return SensitivityAllocationPlan(
                status=uniform.status,
                assignments=(),
                remaining_memory_bytes=remaining_memory_bytes,
                estimated_training_state_bytes=None,
                fallback_used=True,
                fallback_reason=fallback_reason,
                assumptions=(
                    "The sensitivity probe did not provide usable scores; a uniform "
                    "rank was requested.",
                    "No rank pattern is returned when the budget is unknown or "
                    "cannot fit the minimum rank.",
                    "Training-state estimates cover adapter parameters, gradients, "
                    "and optimizer state only.",
                ),
            )
        ranks = {target.name: uniform.selected_rank for target in targets}
        assignments = _make_assignments(
            targets, ranks, None, bytes_per_parameter, safety
        )
        estimated_bytes = math.ceil(
            sum(item.trainable_parameters for item in assignments)
            * bytes_per_parameter
            * safety
        )
        return SensitivityAllocationPlan(
            status="ready",
            assignments=assignments,
            remaining_memory_bytes=remaining_memory_bytes,
            estimated_training_state_bytes=estimated_bytes,
            fallback_used=True,
            fallback_reason=fallback_reason,
            assumptions=(
                "The sensitivity probe did not provide usable scores; all targets "
                "use the highest fitting uniform rank.",
                "Training-state estimates cover adapter parameters, gradients, and "
                "optimizer state only.",
                "Base-model weights, activations, temporary tensors, and allocator "
                "fragmentation are excluded.",
            ),
        )

    if remaining_memory_bytes is None:
        return SensitivityAllocationPlan(
            status="unknown_budget",
            assignments=(),
            remaining_memory_bytes=None,
            estimated_training_state_bytes=None,
            fallback_used=False,
            fallback_reason=None,
            assumptions=(
                "A per-module rank pattern is not selected without an explicit "
                "adapter-state byte budget.",
                "Training-state estimates cover adapter parameters, gradients, and "
                "optimizer state only.",
            ),
        )
    if uniform.status == "insufficient_budget":
        return SensitivityAllocationPlan(
            status="insufficient_budget",
            assignments=(),
            remaining_memory_bytes=remaining_memory_bytes,
            estimated_training_state_bytes=None,
            fallback_used=False,
            fallback_reason=None,
            assumptions=(
                "The supplied budget cannot fit the minimum rank across all targets.",
                "Training-state estimates cover adapter parameters, gradients, and "
                "optimizer state only.",
            ),
        )

    assert normalized_scores is not None
    ranks = {target.name: minimum_rank for target in targets}
    parameters_by_rank = {
        target.name: (target.in_features + target.out_features) * target.copies
        for target in targets
    }
    total_parameters = sum(parameters_by_rank.values()) * minimum_rank
    estimated_bytes = math.ceil(total_parameters * bytes_per_parameter * safety)

    while True:
        best_name: str | None = None
        best_ratio = -1.0
        best_estimated_bytes = estimated_bytes
        for target in targets:
            current_rank = ranks[target.name]
            if current_rank >= preferred_rank:
                continue
            candidate_parameters = total_parameters + parameters_by_rank[target.name]
            candidate_bytes = math.ceil(
                candidate_parameters * bytes_per_parameter * safety
            )
            if candidate_bytes > remaining_memory_bytes:
                continue
            marginal_cost = candidate_bytes - estimated_bytes
            utility = normalized_scores[target.name] * math.log1p(1.0 / current_rank)
            if utility <= 0.0:
                continue
            ratio = utility / marginal_cost
            if ratio > best_ratio or (
                ratio == best_ratio and (best_name is None or target.name < best_name)
            ):
                best_name = target.name
                best_ratio = ratio
                best_estimated_bytes = candidate_bytes
        if best_name is None:
            break
        ranks[best_name] += 1
        total_parameters += parameters_by_rank[best_name]
        estimated_bytes = best_estimated_bytes

    assignments = _make_assignments(
        targets, ranks, normalized_scores, bytes_per_parameter, safety
    )
    estimated_bytes = math.ceil(
        sum(item.trainable_parameters for item in assignments)
        * bytes_per_parameter
        * safety
    )
    return SensitivityAllocationPlan(
        status="ready",
        assignments=assignments,
        remaining_memory_bytes=remaining_memory_bytes,
        estimated_training_state_bytes=estimated_bytes,
        fallback_used=False,
        fallback_reason=None,
        assumptions=(
            "Ranks are increased in normalized-sensitivity order with diminishing "
            "log utility per estimated byte.",
            "Equal marginal values resolve by ascending target module name.",
            "Training-state estimates cover adapter parameters, gradients, and "
            "optimizer state only.",
            "Base-model weights, activations, temporary tensors, and allocator "
            "fragmentation are excluded.",
            "Gradient sensitivity is a one-batch allocation signal, not evidence "
            "of quality improvement.",
        ),
    )
