from __future__ import annotations

from threading import Event
from typing import Any

import pytest

from kriya.optimizer import planner
from kriya.optimizer import SearchBudget, search_configurations


def test_search_deduplicates_and_selects_speed_priority() -> None:
    candidates = [
        {"batch_size": 2, "precision": "int4"},
        {"precision": "int8", "batch_size": 1},
        {"batch_size": 2, "precision": "int4"},
    ]
    visited: list[dict[str, Any]] = []

    def evaluate(config: dict[str, Any], budget: SearchBudget) -> dict[str, float]:
        budget.check()
        visited.append(config)
        return {
            "tokens_per_second": 8.0 if config["precision"] == "int4" else 12.0,
            "peak_memory_gb": 6.0 if config["precision"] == "int4" else 9.0,
            "quality_score": 0.82 if config["precision"] == "int4" else 0.91,
        }

    result = search_configurations(candidates, evaluate, priority="speed")

    assert result.status == "complete"
    assert result.candidate_count == 2
    assert len(result.evaluations) == 2
    assert [item["batch_size"] for item in visited] == [1, 2]
    assert result.selected is not None
    assert result.selected.config == {"batch_size": 1, "precision": "int8"}
    assert result.selected.metrics["tokens_per_second"] == 12.0
    assert result.to_dict()["selected"]["metrics"]["quality_score"] == 0.91


def test_search_applies_resource_and_quality_constraints_before_ranking() -> None:
    candidates = [{"rank": 8}, {"rank": 16}, {"rank": 32}]

    def evaluate(config: dict[str, Any], _budget: SearchBudget) -> dict[str, float]:
        return {
            "tokens_per_second": float(config["rank"]),
            "peak_memory_gb": float(config["rank"] / 4),
            "quality_score": float(config["rank"] / 40),
        }

    result = search_configurations(
        candidates,
        evaluate,
        priority="speed",
        target_tps=8,
        max_memory_gb=6,
        min_quality_score=0.3,
    )

    assert result.selected is not None
    assert result.selected.config == {"rank": 16}
    by_rank = {item.config["rank"]: item for item in result.evaluations}
    assert by_rank[8].constraint_failures == ("min_quality_score",)
    assert by_rank[32].constraint_failures == ("max_memory_gb",)


def test_search_stops_at_evaluation_budget_and_uses_canonical_order() -> None:
    visited: list[int] = []

    def evaluate(config: dict[str, Any], _budget: SearchBudget) -> dict[str, float]:
        visited.append(config["rank"])
        return {"tokens_per_second": float(config["rank"])}

    result = search_configurations(
        [{"rank": 3}, {"rank": 1}, {"rank": 2}],
        evaluate,
        priority="speed",
        max_evaluations=2,
    )

    assert result.status == "evaluation_budget_exhausted"
    assert result.candidate_count == 3
    assert result.evaluation_budget == 2
    assert visited == [1, 2]
    assert result.selected is not None
    assert result.selected.config == {"rank": 2}


def test_search_honors_cooperative_cancellation_between_candidates() -> None:
    cancelled = Event()
    visited: list[int] = []

    def evaluate(config: dict[str, Any], budget: SearchBudget) -> dict[str, float]:
        budget.check()
        visited.append(config["rank"])
        cancelled.set()
        return {"tokens_per_second": float(config["rank"])}

    result = search_configurations(
        [{"rank": 1}, {"rank": 2}],
        evaluate,
        priority="speed",
        cancellation_requested=cancelled.is_set,
    )

    assert result.status == "cancelled"
    assert visited == [1]
    assert result.selected is not None
    assert result.selected.config == {"rank": 1}
    assert "cooperative" in result.cancellation_scope


def test_search_stops_launching_trials_after_elapsed_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Clock:
        now = 0.0

        def monotonic(self) -> float:
            return self.now

    clock = Clock()
    monkeypatch.setattr(planner, "time", clock)
    visited: list[int] = []

    def evaluate(config: dict[str, Any], budget: SearchBudget) -> dict[str, float]:
        assert budget.remaining_seconds == 1.0
        visited.append(config["rank"])
        clock.now = 2.0
        return {"tokens_per_second": 4.0}

    result = search_configurations(
        [{"rank": 1}, {"rank": 2}],
        evaluate,
        priority="speed",
        max_elapsed_seconds=1.0,
    )

    assert result.status == "time_budget_exhausted"
    assert visited == [1]
    assert len(result.evaluations) == 1


def test_search_handles_bad_trials_without_losing_comparison_records() -> None:
    def evaluate(config: dict[str, Any], _budget: SearchBudget) -> dict[str, float]:
        if config["rank"] == 1:
            raise RuntimeError("private evaluator detail is not returned")
        if config["rank"] == 2:
            return {"tokens_per_second": float("nan")}
        return {"tokens_per_second": 6.0}

    result = search_configurations(
        [{"rank": 1}, {"rank": 2}, {"rank": 3}], evaluate, priority="speed"
    )

    assert result.selected is not None
    assert result.selected.config == {"rank": 3}
    failed = {item.config["rank"]: item for item in result.evaluations}
    assert failed[1].error == "RuntimeError"
    assert failed[2].error == "ValueError"
    assert "private evaluator detail" not in str(result.to_dict())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"priority": "unknown"}, "priority"),
        ({"max_evaluations": 0}, "max_evaluations"),
        ({"max_evaluations": 65}, "max_evaluations"),
        ({"max_memory_gb": float("inf")}, "max_memory_gb"),
        ({"min_quality_score": 1.1}, "min_quality_score"),
    ],
)
def test_search_validates_bounds(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        search_configurations(
            [{"rank": 1}],
            lambda _config, _budget: {"tokens_per_second": 1.0},
            **kwargs,
        )


def test_search_rejects_unbounded_spaces_and_non_scalar_candidates() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        search_configurations(
            [{"rank": index} for index in range(257)],
            lambda _config, _budget: {"tokens_per_second": 1.0},
        )

    with pytest.raises(ValueError, match="finite JSON scalars"):
        search_configurations(
            [{"rank": [1, 2]}],
            lambda _config, _budget: {"tokens_per_second": 1.0},
        )

    with pytest.raises(ValueError, match="at most 32 parameters"):
        search_configurations(
            [{f"parameter_{index}": index for index in range(33)}],
            lambda _config, _budget: {"tokens_per_second": 1.0},
        )

    with pytest.raises(ValueError, match="finite JSON scalars"):
        search_configurations(
            [{"rank": 10**400}],
            lambda _config, _budget: {"tokens_per_second": 1.0},
        )


def test_search_reports_overflowing_metric_limits_as_validation_errors() -> None:
    with pytest.raises(ValueError, match="target_tps must be a finite number"):
        search_configurations(
            [{"rank": 1}],
            lambda _config, _budget: {"tokens_per_second": 1.0},
            target_tps=10**400,
        )


def test_quality_objective_requires_a_measured_quality_score() -> None:
    result = search_configurations(
        [{"rank": 1}],
        lambda _config, _budget: {"tokens_per_second": 1.0},
        priority="quality",
    )

    assert result.status == "no_feasible_candidate"
    assert result.selected is None
    assert result.evaluations[0].constraint_failures == ("objective_metric_missing",)
