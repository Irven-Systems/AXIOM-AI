from __future__ import annotations

import math

import pytest

from kriya.evaluation.paired import compare_paired_scores


BASELINE = [("row-a", 0.0), ("row-b", 0.2), ("row-c", 0.4), ("row-d", 0.8)]
CANDIDATE = [("row-a", 0.4), ("row-b", 0.3), ("row-c", 0.4), ("row-d", 1.0)]


def test_paired_bootstrap_reports_effect_and_deterministic_interval() -> None:
    first = compare_paired_scores(
        BASELINE, CANDIDATE, metric="accuracy", seed=23, replicates=500,
    )
    second = compare_paired_scores(
        BASELINE, CANDIDATE, metric="accuracy", seed=23, replicates=500,
    )

    assert first == second
    assert first["comparison_type"] == "paired-bootstrap-prediction-scores"
    assert first["row_count"] == 4
    assert first["baseline_mean"] == pytest.approx(0.35)
    assert first["candidate_mean"] == pytest.approx(0.525)
    assert first["effect"]["kind"] == "mean_paired_difference"
    assert first["effect"]["candidate_minus_baseline"] == pytest.approx(0.175)
    assert first["effect"]["direction"] == "improved"
    assert first["effect"]["status"] == "computed"
    assert first["effect"]["standardized_mean_difference"] == pytest.approx(
        0.175 / math.sqrt(0.0875 / 3)
    )
    interval = first["confidence_interval"]
    assert interval["level"] == 0.95
    assert interval["method"] == "paired percentile bootstrap over row IDs"
    assert interval["low"] <= first["effect"]["candidate_minus_baseline"] <= interval["high"]
    assert -1.0 <= interval["low"] <= interval["high"] <= 1.0
    assert first["bootstrap"]["seed"] == 23
    assert first["bootstrap"]["replicates"] == 500


def test_row_order_does_not_change_pairing_or_bootstrap_result() -> None:
    forward = compare_paired_scores(
        BASELINE, CANDIDATE, metric="token_f1_micro", seed=7, replicates=250,
    )
    reversed_inputs = compare_paired_scores(
        list(reversed(BASELINE)),
        [CANDIDATE[2], CANDIDATE[0], CANDIDATE[3], CANDIDATE[1]],
        metric="token_f1_micro", seed=7, replicates=250,
    )

    assert forward == reversed_inputs


def test_zero_variance_paired_effect_has_no_standardized_value() -> None:
    report = compare_paired_scores(
        [("a", 0.125), ("b", 0.375), ("c", 0.625)],
        [("a", 0.25), ("b", 0.5), ("c", 0.75)],
        metric="exact_match", replicates=100,
    )

    assert report["effect"]["candidate_minus_baseline"] == pytest.approx(0.125)
    assert report["effect"]["status"] == "degenerate_zero_variance"
    assert report["effect"]["standardized_mean_difference"] is None
    assert report["confidence_interval"]["low"] == pytest.approx(0.125)
    assert report["confidence_interval"]["high"] == pytest.approx(0.125)


def test_tiny_nonzero_paired_variance_keeps_standardized_effect() -> None:
    report = compare_paired_scores(
        [("a", 0.0), ("b", 0.0), ("c", 0.0)],
        [("a", 0.0), ("b", 1e-16), ("c", 2e-16)],
        metric="tiny_metric",
        replicates=100,
    )

    assert report["effect"]["status"] == "computed"
    assert report["effect"]["standardized_mean_difference"] == pytest.approx(1.0)


def test_lower_is_better_metrics_interpret_negative_change_as_improved() -> None:
    report = compare_paired_scores(
        [("a", 1.4), ("b", 0.8), ("c", 0.6)],
        [("a", 0.9), ("b", 0.7), ("c", 0.3)],
        metric="log_loss", higher_is_better=False, replicates=100,
    )

    assert report["higher_is_better"] is False
    assert report["effect"]["candidate_minus_baseline"] < 0
    assert report["effect"]["direction"] == "improved"


@pytest.mark.parametrize(
    "baseline,candidate,match",
    [
        ([("a", 0.2), ("a", 0.3)], [("a", 0.3), ("b", 0.4)], "duplicate row IDs"),
        ([("a", 0.2), ("b", 0.3)], [("a", 0.3), ("c", 0.4)], "same row IDs"),
        ([("a", 0.2)], [("a", 0.3)], "at least two matched rows"),
    ],
)
def test_paired_bootstrap_rejects_unaligned_or_too_small_rows(
    baseline: list[tuple[str, float]],
    candidate: list[tuple[str, float]],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        compare_paired_scores(baseline, candidate, metric="accuracy", replicates=100)


@pytest.mark.parametrize(
    "score",
    [True, float("nan"), float("inf"), -1_000_001, 1_000_001, "0.5"],
)
def test_paired_bootstrap_rejects_invalid_scores(score: object) -> None:
    with pytest.raises(ValueError, match="finite and within"):
        compare_paired_scores(
            [("a", 0.2), ("b", 0.3)],
            [("a", 0.4), ("b", score)],  # type: ignore[list-item]
            metric="accuracy",
            replicates=100,
        )


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"metric": ""}, "Metric"),
        ({"metric": "accuracy", "seed": True}, "seed"),
        ({"metric": "accuracy", "seed": -1}, "seed"),
        ({"metric": "accuracy", "replicates": 99}, "replicates"),
        ({"metric": "accuracy", "replicates": 5001}, "replicates"),
        ({"metric": "accuracy", "confidence_level": True}, "Confidence level"),
        ({"metric": "accuracy", "confidence_level": float("nan")}, "Confidence level"),
        ({"metric": "accuracy", "confidence_level": 0.49}, "Confidence level"),
        ({"metric": "accuracy", "higher_is_better": 1}, "Higher-is-better"),
    ],
)
def test_paired_bootstrap_validates_configuration(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        compare_paired_scores(BASELINE, CANDIDATE, **kwargs)  # type: ignore[arg-type]


def test_paired_bootstrap_rejects_work_exceeding_operation_cap() -> None:
    rows = [(str(index), 0.5) for index in range(5_000)]
    with pytest.raises(ValueError, match="operation limit"):
        compare_paired_scores(
            rows, rows, metric="accuracy", replicates=5_000,
        )


def test_paired_bootstrap_does_not_return_row_ids() -> None:
    report = compare_paired_scores(BASELINE, CANDIDATE, metric="accuracy", replicates=100)
    assert "row-a" not in repr(report)
    assert "row-d" not in repr(report)
