"""Paired bootstrap comparisons over precomputed, row-aligned scores."""

from __future__ import annotations

import math
import random
import re
from collections.abc import Iterable
from typing import Any

MAX_PAIRED_ROWS = 10_000
DEFAULT_PAIRED_BOOTSTRAP_REPLICATES = 1_000
MAX_PAIRED_BOOTSTRAP_REPLICATES = 5_000
MAX_PAIRED_BOOTSTRAP_OPERATIONS = 20_000_000
MAX_SCORE_ABSOLUTE_VALUE = 1_000_000
_METRIC_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_MAX_ROW_ID_CHARS = 256


def _validated_score_rows(rows: Iterable[tuple[str, float]], *, label: str) -> dict[str, float]:
    if isinstance(rows, (str, bytes, bytearray)):
        raise ValueError(f"{label} scores must be an iterable of (row_id, score) pairs.")

    result: dict[str, float] = {}
    try:
        iterator = iter(rows)
    except TypeError:
        raise ValueError(f"{label} scores must be an iterable of (row_id, score) pairs.") from None

    for index, item in enumerate(iterator, start=1):
        if index > MAX_PAIRED_ROWS:
            raise ValueError(f"Paired comparison is limited to {MAX_PAIRED_ROWS} rows per artifact.")
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"{label} row {index} must contain exactly an ID and a score.")
        row_id, score = item
        if (
            not isinstance(row_id, str)
            or not row_id.strip()
            or row_id != row_id.strip()
            or len(row_id) > _MAX_ROW_ID_CHARS
            or any(ord(character) < 32 or ord(character) == 127 for character in row_id)
        ):
            raise ValueError(f"{label} row {index} has an invalid row ID.")
        if row_id in result:
            raise ValueError(f"{label} scores contain duplicate row IDs.")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(
                f"{label} row {index} score must be finite and within ±{MAX_SCORE_ABSOLUTE_VALUE}."
            )
        try:
            numeric_score = float(score)
        except (OverflowError, TypeError, ValueError):
            raise ValueError(
                f"{label} row {index} score must be finite and within ±{MAX_SCORE_ABSOLUTE_VALUE}."
            ) from None
        if not math.isfinite(numeric_score) or abs(numeric_score) > MAX_SCORE_ABSOLUTE_VALUE:
            raise ValueError(
                f"{label} row {index} score must be finite and within ±{MAX_SCORE_ABSOLUTE_VALUE}."
            )
        result[row_id] = numeric_score

    if len(result) < 2:
        raise ValueError("Paired comparison requires at least two matched rows.")
    return result


def _percentile(sorted_values: list[float], fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def compare_paired_scores(
    baseline_rows: Iterable[tuple[str, float]],
    candidate_rows: Iterable[tuple[str, float]],
    *,
    metric: str,
    seed: int = 0,
    replicates: int = DEFAULT_PAIRED_BOOTSTRAP_REPLICATES,
    confidence_level: float = 0.95,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Compare two precomputed score artifacts using a paired row bootstrap.

    Inputs are ``(stable_row_id, score)`` pairs. The ID sets must match exactly;
    input order does not affect alignment or the deterministic random stream.
    The bootstrap resamples whole row pairs with replacement. It does not read
    files, run a model, or retain identifiers in its result.
    """
    if not isinstance(metric, str) or not _METRIC_NAME.fullmatch(metric):
        raise ValueError("Metric must be a non-empty identifier up to 64 characters.")
    if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
        raise ValueError("Bootstrap seed must be an integer from 0 through 2^63 - 1.")
    if type(replicates) is not int or not 100 <= replicates <= MAX_PAIRED_BOOTSTRAP_REPLICATES:
        raise ValueError(
            f"Bootstrap replicates must be an integer from 100 through {MAX_PAIRED_BOOTSTRAP_REPLICATES}."
        )
    try:
        numeric_confidence_level = float(confidence_level)
    except (OverflowError, TypeError, ValueError):
        numeric_confidence_level = float("nan")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not math.isfinite(numeric_confidence_level)
        or not 0.5 <= numeric_confidence_level <= 0.999
    ):
        raise ValueError("Confidence level must be a finite number from 0.5 through 0.999.")
    if type(higher_is_better) is not bool:
        raise ValueError("Higher-is-better must be a boolean.")

    baseline = _validated_score_rows(baseline_rows, label="Baseline")
    candidate = _validated_score_rows(candidate_rows, label="Candidate")
    if baseline.keys() != candidate.keys():
        raise ValueError("Baseline and candidate artifacts must contain the same row IDs.")
    row_ids = sorted(baseline)
    if len(row_ids) * replicates > MAX_PAIRED_BOOTSTRAP_OPERATIONS:
        raise ValueError(
            "Requested bootstrap exceeds the supported row-resample operation limit; "
            "reduce rows or repetitions."
        )

    differences = [candidate[row_id] - baseline[row_id] for row_id in row_ids]
    baseline_mean = math.fsum(baseline[row_id] for row_id in row_ids) / len(row_ids)
    candidate_mean = math.fsum(candidate[row_id] for row_id in row_ids) / len(row_ids)
    observed_difference = math.fsum(differences) / len(differences)
    if len(differences) > 1:
        variance = math.fsum((value - observed_difference) ** 2 for value in differences) / (len(differences) - 1)
        standard_deviation = math.sqrt(variance)
    else:  # guarded by _validated_score_rows; kept explicit for static analyzers.
        standard_deviation = 0.0

    rng = random.Random(seed)
    row_count = len(differences)
    bootstrap_means: list[float] = []
    for _ in range(replicates):
        bootstrap_means.append(
            math.fsum(differences[rng.randrange(row_count)] for _ in range(row_count)) / row_count
        )
    bootstrap_means.sort()
    tail = (1.0 - numeric_confidence_level) / 2.0
    interval = {
        "level": numeric_confidence_level,
        "low": _percentile(bootstrap_means, tail),
        "high": _percentile(bootstrap_means, 1.0 - tail),
        "method": "paired percentile bootstrap over row IDs",
    }

    variance_is_zero = standard_deviation == 0.0
    if observed_difference == 0.0:
        direction = "unchanged"
    elif (observed_difference > 0.0) == higher_is_better:
        direction = "improved"
    else:
        direction = "regressed"
    return {
        "schema_version": 1,
        "comparison_type": "paired-bootstrap-prediction-scores",
        "metric": metric,
        "higher_is_better": higher_is_better,
        "row_count": row_count,
        "baseline_mean": baseline_mean,
        "candidate_mean": candidate_mean,
        "effect": {
            "kind": "mean_paired_difference",
            "candidate_minus_baseline": observed_difference,
            "paired_difference_standard_deviation": standard_deviation,
            "standardized_mean_difference": None if variance_is_zero else observed_difference / standard_deviation,
            "status": "degenerate_zero_variance" if variance_is_zero else "computed",
            "direction": direction,
        },
        "confidence_interval": interval,
        "bootstrap": {
            "seed": seed,
            "replicates": replicates,
            "resampling_unit": "paired row ID",
            "with_replacement": True,
            "maximum_operations": MAX_PAIRED_BOOTSTRAP_OPERATIONS,
        },
        "scope_note": (
            "This summarizes paired precomputed scores only. It does not load a model, "
            "execute inference, establish data independence, or provide a hypothesis-test p-value."
        ),
    }
