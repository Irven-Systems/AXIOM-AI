from __future__ import annotations

from kriya.core.autonomous_training import (
    _append_candidate_plan_entry,
    _candidate_grid,
    _choose_next_candidate,
    _promotion_decision,
    _safe_search_decisions,
)
from kriya.core.experiment_store import ExperimentStore


def test_candidate_ranking_uses_warm_measurements_and_objective():
    candidates = _candidate_grid("gpt2")
    no_history = _choose_next_candidate(candidates, [], "accuracy")
    warm_history = [{
        "id": "warm:trial-1",
        "config": {"lora_rank": 2, "learning_rate": 0.0001},
        "metrics": {"quality_score": 0.71, "tokens_per_second": 12.0},
    }]
    exploratory = _choose_next_candidate(candidates, warm_history, "accuracy")
    assert no_history == {"lora_rank": 2, "learning_rate": 0.0001}
    assert exploratory != no_history
    assert exploratory == {"lora_rank": 8, "learning_rate": 0.0006}

    resource_observations = [
        {
            "id": f"obs-{rank}",
            "config": {"lora_rank": rank, "learning_rate": 0.0001},
            "metrics": {
                "quality_score": quality,
                "quality_standard_error": 0.001,
                "tokens_per_second": speed,
            },
        }
        for rank, quality, speed in ((2, 0.96, 8.0), (4, 0.64, 32.0), (8, 0.28, 160.0))
    ]
    accuracy_pick = _choose_next_candidate(
        [{"lora_rank": 2, "learning_rate": 0.0003}, {"lora_rank": 8, "learning_rate": 0.0003}],
        resource_observations,
        "accuracy",
    )
    speed_pick = _choose_next_candidate(
        [{"lora_rank": 2, "learning_rate": 0.0003}, {"lora_rank": 8, "learning_rate": 0.0003}],
        resource_observations,
        "speed",
    )
    assert accuracy_pick["lora_rank"] == 2
    assert speed_pick["lora_rank"] == 8


def test_adaptive_candidate_plan_keeps_persisted_order_after_store_reopen(tmp_path):
    database = tmp_path / "experiments.sqlite3"
    store = ExperimentStore(database)
    experiment_id = "adaptive-plan"
    space = _candidate_grid("gpt2")
    store.create_experiment(experiment_id, {
        "candidate_plan": [],
        "candidate_space": space,
        "search_plan_version": 2,
    })

    first = _append_candidate_plan_entry(
        [], space, [], experiment_id=experiment_id, objective="accuracy", warm_start_experiment_ids=[]
    )
    assert first is not None
    store.update_experiment(experiment_id, {"candidate_plan": [first]})

    reopened = ExperimentStore(database).get_experiment(experiment_id)
    assert reopened is not None
    persisted_plan = reopened["candidate_plan"]
    second = _append_candidate_plan_entry(
        persisted_plan,
        space,
        [{
            "id": "trial-one",
            "config": persisted_plan[0]["config"],
            "metrics": {"quality_score": 0.87, "tokens_per_second": 23.0},
        }],
        experiment_id=experiment_id,
        objective="accuracy",
        warm_start_experiment_ids=["prior-exp"],
    )
    repeated_second = _append_candidate_plan_entry(
        persisted_plan,
        space,
        [{
            "id": "trial-one",
            "config": persisted_plan[0]["config"],
            "metrics": {"quality_score": 0.87, "tokens_per_second": 23.0},
        }],
        experiment_id=experiment_id,
        objective="accuracy",
        warm_start_experiment_ids=["prior-exp"],
    )
    assert second is not None
    assert second == repeated_second
    store.update_experiment(experiment_id, {"candidate_plan": [*persisted_plan, second]})
    after_restart = ExperimentStore(database).get_experiment(experiment_id)
    assert after_restart is not None
    assert after_restart["candidate_plan"] == [first, second]
    safe = _safe_search_decisions(after_restart["candidate_plan"])
    assert safe[0] == {
        "trial_id": first["id"],
        "method": "grid_seed",
        "objective": "accuracy",
        "observation_count": 0,
        "predicted_utility": None,
        "predicted_uncertainty": None,
    }
    assert "warm_start_experiment_ids" not in safe[1]
    assert "observation_trial_ids" not in safe[1]


def test_measured_pareto_promotion_respects_objective_and_remaining_budget():
    rows = [
        {
            "id": "high-quality-costly",
            "status": "running",
            "metrics": {
                "quality_score": 0.93,
                "quality_standard_error": 0.01,
                "tokens_per_second": 80.0,
                "peak_memory_gb": 5.0,
                "training_seconds": 120.0,
                "validation_seconds": 5.0,
            },
        },
        {
            "id": "faster-affordable",
            "status": "running",
            "metrics": {
                "quality_score": 0.84,
                "quality_standard_error": 0.01,
                "tokens_per_second": 160.0,
                "peak_memory_gb": 6.0,
                "training_seconds": 2.0,
                "validation_seconds": 1.0,
            },
        },
        {
            "id": "dominated",
            "status": "running",
            "metrics": {
                "quality_score": 0.70,
                "quality_standard_error": 0.01,
                "tokens_per_second": 40.0,
                "peak_memory_gb": 8.0,
                "training_seconds": 80.0,
                "validation_seconds": 4.0,
            },
        },
    ]

    decision = _promotion_decision(
        rows,
        "accuracy",
        remaining_budget_seconds=8.0,
        max_steps=4,
        initial_steps=1,
    )

    assert set(decision["pareto_trial_ids"]) == {"high-quality-costly", "faster-affordable"}
    assert decision["ranked_pareto_trial_ids"][0] == "high-quality-costly"
    assert decision["promoted_trial_ids"] == ["faster-affordable"]
    assert "exceeds remaining budget" in decision["reasons"]["high-quality-costly"]
    assert "below the Pareto frontier" in decision["reasons"]["dominated"]
