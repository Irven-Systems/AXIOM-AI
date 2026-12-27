"""Bounded offline probability-calibration metrics for multiclass JSONL predictions."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, BinaryIO

DEFAULT_CALIBRATION_BINS = 10
MIN_CALIBRATION_BINS = 2
MAX_CALIBRATION_BINS = 50
MAX_CALIBRATION_CLASSES = 100
MAX_CALIBRATION_CLASS_LABEL_CHARS = 128
MAX_CALIBRATION_EXAMPLE_ID_CHARS = 128
DEFAULT_CALIBRATION_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_CALIBRATION_MAX_ROWS = 100_000
DEFAULT_CALIBRATION_MAX_LINE_BYTES = 1024 * 1024
MAX_CALIBRATION_BYTES = 256 * 1024 * 1024
MAX_CALIBRATION_ROWS = 500_000
MAX_CALIBRATION_LINE_BYTES = 8 * 1024 * 1024
PROBABILITY_SUM_TOLERANCE = 1e-6
LOG_LOSS_PROBABILITY_FLOOR = 1e-15


class _DuplicateJSONKeyError(ValueError):
    """A JSON object contains a repeated key."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONKeyError("JSON objects must not contain duplicate keys.")
        result[key] = value
    return result


def evaluate_calibration_jsonl_stream(
    stream: BinaryIO,
    *,
    path: str,
    file_name: str,
    file_size_bytes: int,
    example_id_field: str = "example_id",
    label_field: str = "label",
    probabilities_field: str = "probabilities",
    bins: int = DEFAULT_CALIBRATION_BINS,
    max_bytes: int = DEFAULT_CALIBRATION_MAX_BYTES,
    max_rows: int = DEFAULT_CALIBRATION_MAX_ROWS,
    max_line_bytes: int = DEFAULT_CALIBRATION_MAX_LINE_BYTES,
) -> dict[str, Any]:
    """Score multiclass probability vectors against supplied class labels.

    The probability object maps class labels to probabilities. Every row must
    use the same class set, provide finite values in [0, 1], and sum to one
    within the documented floating-point tolerance. The report returns only
    aggregate metrics and confidence-bin counts, never example IDs or labels.
    """
    fields = (example_id_field, label_field, probabilities_field)
    if any(
        not isinstance(field, str)
        or not field.strip()
        or len(field) > 160
        for field in fields
    ) or len(set(fields)) != len(fields):
        raise ValueError("Calibration field names must be three distinct non-empty names up to 160 characters.")
    if type(bins) is not int or not MIN_CALIBRATION_BINS <= bins <= MAX_CALIBRATION_BINS:
        raise ValueError(f"Calibration bins must be an integer from {MIN_CALIBRATION_BINS} through {MAX_CALIBRATION_BINS}.")
    for label, value in (
        ("file size", file_size_bytes),
        ("byte limit", max_bytes),
        ("row limit", max_rows),
        ("line limit", max_line_bytes),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"Calibration {label} must be a non-negative integer.")
    if max_bytes < 1 or max_rows < 1 or max_line_bytes < 1:
        raise ValueError("Calibration scan limits must be positive integers.")
    if (
        max_bytes > MAX_CALIBRATION_BYTES
        or max_rows > MAX_CALIBRATION_ROWS
        or max_line_bytes > MAX_CALIBRATION_LINE_BYTES
    ):
        raise ValueError("Calibration scan limits exceed the supported safety ceiling.")

    seen_examples: set[str] = set()
    class_names: tuple[str, ...] | None = None
    digest = hashlib.sha256()
    bytes_scanned = 0
    lines_scanned = 0
    brier_sum = 0.0
    log_loss_sum = 0.0
    correct_predictions = 0
    confidence_bins = [
        {"count": 0, "confidence_sum": 0.0, "correct": 0}
        for _ in range(bins)
    ]

    stream.seek(0)
    while lines_scanned < max_rows and bytes_scanned < max_bytes:
        raw_line = stream.readline(min(max_line_bytes + 1, max_bytes - bytes_scanned))
        if not raw_line:
            break
        bytes_scanned += len(raw_line)
        digest.update(raw_line)
        lines_scanned += 1
        if len(raw_line) > max_line_bytes:
            raise ValueError(
                f"Calibration JSONL row {lines_scanned} exceeds the {max_line_bytes}-byte line limit."
            )
        if bytes_scanned == max_bytes and file_size_bytes > bytes_scanned and not raw_line.endswith(b"\n"):
            break
        if not raw_line.strip():
            raise ValueError(f"Calibration JSONL row {lines_scanned} must not be blank.")
        try:
            row = json.loads(
                raw_line.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_constant=lambda _value: (_ for _ in ()).throw(
                    ValueError("Non-finite JSON values are not allowed.")
                ),
            )
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, _DuplicateJSONKeyError, ValueError) as exc:
            raise ValueError(f"Calibration JSONL row {lines_scanned} is invalid: {exc}") from None
        if not isinstance(row, dict):
            raise ValueError(f"Calibration JSONL row {lines_scanned} must be a JSON object.")

        example_id = row.get(example_id_field)
        if (
            not isinstance(example_id, str)
            or not example_id.strip()
            or len(example_id) > MAX_CALIBRATION_EXAMPLE_ID_CHARS
            or example_id != example_id.strip()
        ):
            raise ValueError(
                f"Calibration JSONL row {lines_scanned} requires an example ID up to {MAX_CALIBRATION_EXAMPLE_ID_CHARS} characters."
            )
        if example_id in seen_examples:
            raise ValueError(f"Calibration JSONL contains a duplicate example ID at row {lines_scanned}.")
        seen_examples.add(example_id)

        label = row.get(label_field)
        if (
            not isinstance(label, str)
            or not label.strip()
            or len(label) > MAX_CALIBRATION_CLASS_LABEL_CHARS
            or label != label.strip()
        ):
            raise ValueError(f"Calibration JSONL row {lines_scanned} contains an invalid class label.")

        raw_probabilities = row.get(probabilities_field)
        if not isinstance(raw_probabilities, dict) or not 2 <= len(raw_probabilities) <= MAX_CALIBRATION_CLASSES:
            raise ValueError(
                f"Probability vectors on row {lines_scanned} must contain 2–{MAX_CALIBRATION_CLASSES} classes."
            )
        normalized: dict[str, float] = {}
        for class_name, probability in raw_probabilities.items():
            if (
                not isinstance(class_name, str)
                or not class_name.strip()
                or class_name != class_name.strip()
                or len(class_name) > MAX_CALIBRATION_CLASS_LABEL_CHARS
            ):
                raise ValueError(f"Calibration class labels on row {lines_scanned} are invalid.")
            if isinstance(probability, bool) or not isinstance(probability, (int, float)):
                raise ValueError(
                    f"Probabilities on row {lines_scanned} must be finite numbers from 0 through 1."
                )
            try:
                numeric_probability = float(probability)
            except (OverflowError, ValueError):
                raise ValueError(
                    f"Probabilities on row {lines_scanned} must be finite numbers from 0 through 1."
                ) from None
            if not math.isfinite(numeric_probability) or not 0 <= numeric_probability <= 1:
                raise ValueError(
                    f"Probabilities on row {lines_scanned} must be finite numbers from 0 through 1."
                )
            normalized[class_name] = numeric_probability

        if not math.isclose(
            math.fsum(normalized.values()),
            1.0,
            rel_tol=0.0,
            abs_tol=PROBABILITY_SUM_TOLERANCE,
        ):
            raise ValueError(
                f"Probabilities on row {lines_scanned} must sum to 1 within {PROBABILITY_SUM_TOLERANCE:g}."
            )
        current_classes = tuple(sorted(normalized))
        if class_names is None:
            class_names = current_classes
        elif current_classes != class_names:
            raise ValueError("Every calibration row must use the same class set.")
        if label not in normalized:
            raise ValueError(f"The true class label on row {lines_scanned} is missing from its probability vector.")

        predicted_class = max(class_names, key=lambda class_name: normalized[class_name])
        confidence = normalized[predicted_class]
        correct = predicted_class == label
        correct_predictions += int(correct)

        brier_sum += math.fsum(
            (normalized[class_name] - (1.0 if class_name == label else 0.0)) ** 2
            for class_name in class_names
        )
        true_probability = max(normalized[label], LOG_LOSS_PROBABILITY_FLOOR)
        log_loss_sum -= math.log(true_probability)

        bin_index = min(int(confidence * bins), bins - 1)
        confidence_bins[bin_index]["count"] += 1
        confidence_bins[bin_index]["confidence_sum"] += confidence
        confidence_bins[bin_index]["correct"] += int(correct)

    truncation_reasons: set[str] = set()
    if bytes_scanned >= max_bytes and file_size_bytes > bytes_scanned:
        truncation_reasons.add("max_bytes")
    if lines_scanned >= max_rows and file_size_bytes > bytes_scanned:
        truncation_reasons.add("max_rows")
    examples_evaluated = len(seen_examples)
    if examples_evaluated == 0:
        raise ValueError("Calibration JSONL contains no examples within the configured scan limits.")
    assert class_names is not None

    bins_report: list[dict[str, Any]] = []
    expected_calibration_error = 0.0
    for index, values in enumerate(confidence_bins):
        count = values["count"]
        lower = index / bins
        upper = (index + 1) / bins
        if count:
            average_confidence = values["confidence_sum"] / count
            accuracy = values["correct"] / count
            gap = abs(average_confidence - accuracy)
            expected_calibration_error += count / examples_evaluated * gap
        else:
            average_confidence = None
            accuracy = None
            gap = None
        bins_report.append({
            "index": index,
            "lower_bound": lower,
            "upper_bound": upper,
            "upper_inclusive": index == bins - 1,
            "count": count,
            "average_confidence": average_confidence,
            "accuracy": accuracy,
            "absolute_gap": gap,
        })

    complete_hash = bytes_scanned == file_size_bytes and not truncation_reasons
    return {
        "metric_schema_version": 1,
        "evaluation_type": "offline_probability_calibration",
        "path": path,
        "file_name": file_name,
        "dataset_manifest": {
            "sha256": digest.hexdigest() if complete_hash else None,
            "partial_sha256": digest.hexdigest() if not complete_hash else None,
            "bytes_hashed": bytes_scanned,
            "file_size_bytes": file_size_bytes,
            "full_content_hashed": complete_hash,
        },
        "fields": {
            "example_id": example_id_field,
            "label": label_field,
            "probabilities": probabilities_field,
        },
        "counts": {
            "lines_scanned": lines_scanned,
            "examples_evaluated": examples_evaluated,
            "classes": len(class_names),
            "correct_predictions": correct_predictions,
        },
        "metrics": {
            "accuracy": correct_predictions / examples_evaluated,
            "brier_score": brier_sum / examples_evaluated,
            "log_loss": log_loss_sum / examples_evaluated,
            "expected_calibration_error": expected_calibration_error,
        },
        "calibration_bins": bins_report,
        "configuration": {
            "bin_count": bins,
            "probability_sum_tolerance": PROBABILITY_SUM_TOLERANCE,
            "log_loss_probability_floor": LOG_LOSS_PROBABILITY_FLOOR,
            "brier_definition": "mean of the sum of squared one-hot multiclass probability errors",
            "ece_definition": "top-label expected calibration error using equal-width confidence bins",
            "tie_break": "lexicographically smallest class label",
        },
        "truncated": bool(truncation_reasons),
        "truncation_reasons": sorted(truncation_reasons),
        "limits": {
            "max_bytes": max_bytes,
            "max_rows": max_rows,
            "max_line_bytes": max_line_bytes,
            "max_classes": MAX_CALIBRATION_CLASSES,
            "max_class_label_characters": MAX_CALIBRATION_CLASS_LABEL_CHARS,
            "max_example_id_characters": MAX_CALIBRATION_EXAMPLE_ID_CHARS,
        },
        "privacy": {
            "example_ids_returned": False,
            "class_labels_returned": False,
            "true_labels_returned": False,
            "probability_vectors_returned": False,
            "raw_values_persisted": False,
        },
        "scope_note": (
            "Calibration metrics are computed from supplied probability vectors; no classifier is executed. "
            "The multiclass Brier score sums squared one-hot errors across classes and averages over examples. "
            "Log loss floors a true-class probability at 1e-15 to keep reports finite. ECE uses equal-width bins "
            "over maximum predicted confidence and top-label accuracy. A bounded scan describes only observed examples."
        ),
    }
