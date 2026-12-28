from __future__ import annotations

import pytest

from kriya.core.adapter_allocation import AdapterTargetShape, plan_adapter_allocation


def test_plan_adapter_allocation_selects_highest_rank_within_budget() -> None:
    plan = plan_adapter_allocation(
        [AdapterTargetShape("q_proj", 64, 64, copies=4)],
        remaining_memory_bytes=50_000,
        preferred_rank=8,
    )

    assert plan.status == "ready"
    assert plan.selected_rank == 4
    assert [row.rank for row in plan.rank_estimates] == list(range(1, 9))
    assert plan.rank_estimates[3].trainable_parameters == 2_048
    assert plan.rank_estimates[3].estimated_training_state_bytes == 40_960
    assert plan.rank_estimates[3].fits_budget is True
    assert plan.rank_estimates[4].estimated_training_state_bytes == 51_200
    assert plan.rank_estimates[4].fits_budget is False


def test_plan_adapter_allocation_is_order_independent_and_exposes_scope() -> None:
    forward = [
        AdapterTargetShape("v_proj", 64, 32, copies=8),
        AdapterTargetShape("q_proj", 64, 64, copies=8),
    ]
    reverse = list(reversed(forward))

    first = plan_adapter_allocation(forward, remaining_memory_bytes=500_000)
    second = plan_adapter_allocation(reverse, remaining_memory_bytes=500_000)

    assert first == second
    assert first.target_names == ("q_proj", "v_proj")
    assert any("Base-model weights" in assumption for assumption in first.assumptions)
    assert any(
        "does not establish model fit" in assumption
        for assumption in first.assumptions
    )


def test_plan_adapter_allocation_keeps_unknown_budget_unknown() -> None:
    plan = plan_adapter_allocation(
        [AdapterTargetShape("q_proj", 32, 32)], remaining_memory_bytes=None
    )

    assert plan.status == "unknown_budget"
    assert plan.selected_rank is None
    assert all(row.fits_budget is None for row in plan.rank_estimates)
    assert [row.estimated_training_state_bytes for row in plan.rank_estimates[:2]] == [
        1_280,
        2_560,
    ]


def test_plan_adapter_allocation_reports_when_minimum_rank_does_not_fit() -> None:
    plan = plan_adapter_allocation(
        [AdapterTargetShape("q_proj", 128, 128)], remaining_memory_bytes=1_000
    )

    assert plan.status == "insufficient_budget"
    assert plan.selected_rank is None
    assert all(row.fits_budget is False for row in plan.rank_estimates)


@pytest.mark.parametrize(
    ("targets", "budget", "options", "message"),
    [
        ([], 100_000, {}, "non-empty"),
        (
            [{"name": "q_proj", "in_features": 8, "out_features": 8}],
            100_000,
            {},
            "AdapterTargetShape",
        ),
        (
            [AdapterTargetShape("q_proj", 8, 8), AdapterTargetShape("q_proj", 8, 8)],
            100_000,
            {},
            "unique",
        ),
        ([AdapterTargetShape("q_proj", True, 8)], 100_000, {}, "in_features"),
        ([AdapterTargetShape("q_proj", 8, 8, copies=0)], 100_000, {}, "copies"),
        ([AdapterTargetShape("q_proj", 8, 8)], -1, {}, "integer from 0 through"),
        ([AdapterTargetShape("q_proj", 8, 8)], True, {}, "integer from 0 through"),
        ([AdapterTargetShape("q_proj", 8, 8)], 10**400, {}, "integer from 0 through"),
        (
            [AdapterTargetShape("q_proj", 8, 8)],
            100_000,
            {"minimum_rank": 0},
            "minimum_rank",
        ),
        (
            [AdapterTargetShape("q_proj", 8, 8)],
            100_000,
            {"minimum_rank": 8, "preferred_rank": 7},
            "cannot exceed",
        ),
        (
            [AdapterTargetShape("q_proj", 8, 8)],
            100_000,
            {"preferred_rank": 65},
            "preferred_rank",
        ),
        (
            [AdapterTargetShape("q_proj", 8, 8)],
            100_000,
            {"parameter_bytes": 0},
            "parameter_bytes",
        ),
        (
            [AdapterTargetShape("q_proj", 8, 8)],
            100_000,
            {"safety_factor": float("nan")},
            "safety_factor",
        ),
        (
            [AdapterTargetShape("q_proj", 8, 8)],
            100_000,
            {"safety_factor": 10**400},
            "safety_factor",
        ),
    ],
)
def test_plan_adapter_allocation_rejects_invalid_inputs(
    targets: object,
    budget: object,
    options: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        plan_adapter_allocation(targets, budget, **options)  # type: ignore[arg-type]


def test_plan_adapter_allocation_caps_target_and_rank_work() -> None:
    with pytest.raises(ValueError, match="more than 256"):
        plan_adapter_allocation(
            [AdapterTargetShape(f"target_{index}", 1, 1) for index in range(257)],
            remaining_memory_bytes=100_000,
        )

    plan = plan_adapter_allocation(
        [AdapterTargetShape("q_proj", 1, 1)],
        remaining_memory_bytes=1_000_000,
        preferred_rank=64,
    )
    assert len(plan.rank_estimates) == 64
    assert plan.selected_rank == 64
