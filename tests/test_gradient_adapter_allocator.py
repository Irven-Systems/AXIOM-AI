from __future__ import annotations

import pytest

from kriya.core.adapter_allocation import AdapterTargetShape
from kriya.core.gradient_adapter_allocator import (
    GradientSensitivity,
    plan_gradient_sensitive_allocation,
    probe_gradient_sensitivities,
)


def _equal_targets() -> list[AdapterTargetShape]:
    return [
        AdapterTargetShape("a_proj", 16, 16),
        AdapterTargetShape("b_proj", 16, 16),
    ]


def test_gradient_allocator_spends_more_rank_on_higher_normalized_sensitivity() -> None:
    plan = plan_gradient_sensitive_allocation(
        _equal_targets(),
        [
            GradientSensitivity("a_proj", 10.0, 1.0, 10.0, 1),
            GradientSensitivity("b_proj", 1.0, 1.0, 1.0, 1),
        ],
        remaining_memory_bytes=3_200,
        preferred_rank=4,
    )

    assert plan.status == "ready"
    assert plan.fallback_used is False
    assert plan.fallback_reason is None
    assert plan.rank_pattern == {"a_proj": 4, "b_proj": 1}
    assert plan.assignments[0].normalized_sensitivity == 1.0
    assert plan.assignments[1].normalized_sensitivity == 0.1
    assert plan.estimated_training_state_bytes == 3_200


def test_gradient_allocator_resolves_equal_marginal_values_by_name() -> None:
    sensitivities = [
        GradientSensitivity("b_proj", 2.0, 1.0, 2.0, 1),
        GradientSensitivity("a_proj", 2.0, 1.0, 2.0, 1),
    ]

    forward = plan_gradient_sensitive_allocation(
        _equal_targets(), sensitivities, remaining_memory_bytes=2_560, preferred_rank=4
    )
    reverse = plan_gradient_sensitive_allocation(
        list(reversed(_equal_targets())),
        list(reversed(sensitivities)),
        remaining_memory_bytes=2_560,
        preferred_rank=4,
    )

    assert forward == reverse
    assert forward.rank_pattern == {"a_proj": 2, "b_proj": 2}


@pytest.mark.parametrize(
    ("sensitivities", "reason"),
    [
        (None, "probe_unavailable"),
        ([], "probe_underpowered_empty_results"),
        (
            [
                GradientSensitivity("a_proj", 0.0, 0.0, 0.0, 1),
                GradientSensitivity("b_proj", 0.0, 0.0, 0.0, 1),
            ],
            "probe_underpowered_zero_sensitivity",
        ),
        (
            [
                GradientSensitivity("a_proj", 3.0, 1.0, 3.0, 1),
                GradientSensitivity("b_proj", 2.0, 1.0, 2.0, 0),
            ],
            "probe_underpowered_uninvoked_target",
        ),
    ],
)
def test_gradient_allocator_falls_back_to_uniform_rank_when_probe_is_unusable(
    sensitivities: list[GradientSensitivity] | None,
    reason: str,
) -> None:
    plan = plan_gradient_sensitive_allocation(
        _equal_targets(), sensitivities, remaining_memory_bytes=2_560, preferred_rank=4
    )

    assert plan.status == "ready"
    assert plan.fallback_used is True
    assert plan.fallback_reason == reason
    assert plan.rank_pattern == {"a_proj": 2, "b_proj": 2}


def test_gradient_allocator_keeps_unknown_and_insufficient_budgets_explicit() -> None:
    unknown = plan_gradient_sensitive_allocation(
        _equal_targets(),
        [
            GradientSensitivity("a_proj", 2.0, 1.0, 2.0, 1),
            GradientSensitivity("b_proj", 1.0, 1.0, 1.0, 1),
        ],
        remaining_memory_bytes=None,
    )
    insufficient = plan_gradient_sensitive_allocation(
        _equal_targets(),
        [
            GradientSensitivity("a_proj", 2.0, 1.0, 2.0, 1),
            GradientSensitivity("b_proj", 1.0, 1.0, 1.0, 1),
        ],
        remaining_memory_bytes=1_000,
    )

    assert unknown.status == "unknown_budget"
    assert unknown.rank_pattern == {}
    assert unknown.fallback_reason is None
    assert insufficient.status == "insufficient_budget"
    assert insufficient.rank_pattern == {}
    assert insufficient.fallback_reason is None


def test_probe_restores_modes_and_existing_gradient_references() -> None:
    torch = pytest.importorskip("torch")

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.left = torch.nn.Linear(3, 4)
            self.right = torch.nn.Linear(4, 2)

        def forward(self, x: object, labels: object | None = None) -> object:
            hidden = torch.tanh(self.left(x))
            return self.right(hidden)

    model = TinyModel()
    model.train()
    model.right.eval()
    for index, parameter in enumerate(model.parameters()):
        parameter.grad = torch.full_like(parameter, float(index + 1))
    modes = tuple(module.training for module in model.modules())
    gradients = tuple(parameter.grad for parameter in model.parameters())
    gradient_values = tuple(gradient.clone() for gradient in gradients if gradient is not None)
    batch = {
        "x": torch.tensor([[1.0, 0.5, -0.25], [0.25, -1.0, 0.75]]),
        "labels": torch.zeros((2, 2)),
    }

    scores = probe_gradient_sensitivities(
        model,
        batch,
        lambda output, items: torch.nn.functional.mse_loss(output, items["labels"]),
        ["left", "right"],
    )

    assert [score.name for score in scores] == ["left", "right"]
    assert all(score.score > 0 for score in scores)
    assert all(score.invocations == 1 for score in scores)
    assert tuple(module.training for module in model.modules()) == modes
    assert all(
        parameter.grad is gradient
        for parameter, gradient in zip(model.parameters(), gradients)
    )
    assert all(
        torch.equal(gradient, before)
        for gradient, before in zip(gradients, gradient_values)
    )
    assert all(not module._forward_hooks for module in model.modules())


def test_probe_bounds_targets_and_requires_named_linear_modules() -> None:
    torch = pytest.importorskip("torch")

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(2, 2)
            self.activation = torch.nn.ReLU()

        def forward(self, x: object) -> object:
            return self.proj(x)

    model = TinyModel()
    batch = torch.ones((1, 2))
    loss = lambda output, _batch: output.square().mean()

    with pytest.raises(ValueError, match="more than 128"):
        probe_gradient_sensitivities(
            model, batch, loss, [f"target_{index}" for index in range(129)]
        )
    with pytest.raises(ValueError, match="must be a torch.nn.Linear"):
        probe_gradient_sensitivities(model, batch, loss, ["activation"])
    with pytest.raises(ValueError, match="cannot contain more than 1 elements"):
        probe_gradient_sensitivities(
            model, batch, loss, ["proj"], max_batch_elements=1
        )
