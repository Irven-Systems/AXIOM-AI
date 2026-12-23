from __future__ import annotations

import io
import json
import math

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from axiom.api.evaluation import CalibrationEvaluationInput, evaluate_calibration
from axiom.cli.main import app
from axiom.evaluation.calibration import evaluate_calibration_jsonl_stream


def _payload() -> bytes:
    rows = [
        {
            "example_id": "private-example-1",
            "label": "cat",
            "probabilities": {"cat": 0.8, "dog": 0.2},
        },
        {
            "example_id": "private-example-2",
            "label": "cat",
            "probabilities": {"cat": 0.6, "dog": 0.4},
        },
        {
            "example_id": "private-example-3",
            "label": "dog",
            "probabilities": {"cat": 0.1, "dog": 0.9},
        },
    ]
    return b"".join(
        (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )


def _evaluate(payload: bytes, **kwargs):
    kwargs.setdefault("bins", 2)
    return evaluate_calibration_jsonl_stream(
        io.BytesIO(payload),
        path="calibration.jsonl",
        file_name="calibration.jsonl",
        file_size_bytes=len(payload),
        **kwargs,
    )


def test_calibration_metrics_compute_multiclass_brier_log_loss_accuracy_and_ece():
    payload = _payload()
    report = _evaluate(payload)

    assert report["evaluation_type"] == "offline_probability_calibration"
    assert report["counts"] == {
        "lines_scanned": 3,
        "examples_evaluated": 3,
        "classes": 2,
        "correct_predictions": 3,
    }
    assert report["metrics"]["accuracy"] == 1.0
    assert report["metrics"]["brier_score"] == pytest.approx(0.14)
    assert report["metrics"]["log_loss"] == pytest.approx(
        -(math.log(0.8) + math.log(0.6) + math.log(0.9)) / 3
    )
    assert report["metrics"]["expected_calibration_error"] == pytest.approx(
        1 - (0.8 + 0.6 + 0.9) / 3
    )
    assert report["calibration_bins"] == [
        {
            "index": 0,
            "lower_bound": 0.0,
            "upper_bound": 0.5,
            "upper_inclusive": False,
            "count": 0,
            "average_confidence": None,
            "accuracy": None,
            "absolute_gap": None,
        },
        {
            "index": 1,
            "lower_bound": 0.5,
            "upper_bound": 1.0,
            "upper_inclusive": True,
            "count": 3,
            "average_confidence": pytest.approx((0.8 + 0.6 + 0.9) / 3),
            "accuracy": 1.0,
            "absolute_gap": pytest.approx(1 - (0.8 + 0.6 + 0.9) / 3),
        },
    ]
    assert report["dataset_manifest"]["sha256"]
    serialized = json.dumps(report)
    assert "private-example" not in serialized
    assert '"cat"' not in serialized
    assert '"dog"' not in serialized
    assert report["privacy"] == {
        "example_ids_returned": False,
        "class_labels_returned": False,
        "true_labels_returned": False,
        "probability_vectors_returned": False,
        "raw_values_persisted": False,
    }


def test_calibration_perfect_predictions_have_zero_brier_loss_and_ece():
    payload = b"".join(
        (
            json.dumps(
                {
                    "example_id": f"example-{index}",
                    "label": label,
                    "probabilities": probabilities,
                }
            ) + "\n"
        ).encode()
        for index, (label, probabilities) in enumerate(
            [
                ("red", {"red": 1.0, "blue": 0.0}),
                ("blue", {"red": 0.0, "blue": 1.0}),
            ]
        )
    )
    report = _evaluate(payload, bins=10)
    assert report["metrics"]["accuracy"] == 1.0
    assert report["metrics"]["brier_score"] == 0.0
    assert report["metrics"]["log_loss"] == 0.0
    assert report["metrics"]["expected_calibration_error"] == 0.0


def test_calibration_clips_zero_true_class_probability_for_finite_log_loss():
    row = {
        "example_id": "private-wrong",
        "label": "cat",
        "probabilities": {"cat": 0.0, "dog": 1.0},
    }
    report = _evaluate((json.dumps(row) + "\n").encode())
    assert report["metrics"]["accuracy"] == 0.0
    assert report["metrics"]["brier_score"] == 2.0
    assert report["metrics"]["log_loss"] == pytest.approx(-math.log(1e-15))
    assert math.isfinite(report["metrics"]["log_loss"])


@pytest.mark.parametrize(
    "probabilities, message",
    [
        ({"cat": True, "dog": 0.0}, "finite numbers"),
        ({"cat": float("nan"), "dog": 0.0}, "Non-finite JSON values"),
        ({"cat": 1.1, "dog": 0.0}, "finite numbers"),
        ({"cat": -0.1, "dog": 1.1}, "finite numbers"),
        ({"cat": 0.4, "dog": 0.4}, "must sum to 1"),
        ({"cat": 10**1000, "dog": 0.0}, "finite numbers"),
    ],
)
def test_calibration_rejects_invalid_probability_values_and_sums(probabilities, message):
    row = {"example_id": "q", "label": "cat", "probabilities": probabilities}
    payload = (json.dumps(row) + "\n").encode()
    with pytest.raises(ValueError, match=message):
        _evaluate(payload)


def test_calibration_rejects_missing_true_class_inconsistent_classes_and_duplicate_ids():
    missing_label = {
        "example_id": "q",
        "label": "fish",
        "probabilities": {"cat": 0.5, "dog": 0.5},
    }
    with pytest.raises(ValueError, match="missing from its probability vector"):
        _evaluate((json.dumps(missing_label) + "\n").encode())

    rows = [
        {"example_id": "q1", "label": "cat", "probabilities": {"cat": 0.5, "dog": 0.5}},
        {"example_id": "q2", "label": "cat", "probabilities": {"cat": 0.5, "fish": 0.5}},
    ]
    with pytest.raises(ValueError, match="same class set"):
        _evaluate(b"".join((json.dumps(row) + "\n").encode() for row in rows))

    duplicate = {
        "example_id": "same",
        "label": "cat",
        "probabilities": {"cat": 0.5, "dog": 0.5},
    }
    payload = (json.dumps(duplicate) + "\n" + json.dumps(duplicate) + "\n").encode()
    with pytest.raises(ValueError, match="duplicate example ID"):
        _evaluate(payload)


def test_calibration_rejects_duplicate_json_keys_and_invalid_bin_counts():
    duplicate_keys = (
        b'{"example_id":"q","label":"cat","probabilities":{"cat":0.5,"cat":0.6,"dog":0.4}}\n'
    )
    with pytest.raises(ValueError, match="duplicate keys"):
        _evaluate(duplicate_keys)

    with pytest.raises(ValueError, match="Calibration bins"):
        _evaluate(_payload(), bins=1)
    with pytest.raises(ValueError, match="Calibration bins"):
        _evaluate(_payload(), bins=51)


def test_calibration_does_not_score_an_incomplete_final_jsonl_row():
    rows = [
        {
            "example_id": "q1",
            "label": "cat",
            "probabilities": {"cat": 1.0, "dog": 0.0},
        },
        {
            "example_id": "q2",
            "label": "dog",
            "probabilities": {"cat": 0.0, "dog": 1.0},
        },
    ]
    first = (json.dumps(rows[0], separators=(",", ":")) + "\n").encode()
    second = (json.dumps(rows[1], separators=(",", ":")) + "\n").encode()
    payload = first + second
    report = evaluate_calibration_jsonl_stream(
        io.BytesIO(payload),
        path="calibration.jsonl",
        file_name="calibration.jsonl",
        file_size_bytes=len(payload),
        bins=2,
        max_bytes=len(first) + 5,
    )
    assert report["counts"]["examples_evaluated"] == 1
    assert report["truncated"] is True
    assert report["truncation_reasons"] == ["max_bytes"]
    assert report["dataset_manifest"]["sha256"] is None


def test_calibration_api_rejects_boolean_bin_counts_and_duplicate_fields():
    with pytest.raises(ValidationError):
        CalibrationEvaluationInput(path="calibration.jsonl", bins=True)
    with pytest.raises(ValidationError):
        CalibrationEvaluationInput(
            path="calibration.jsonl",
            label_field="same",
            probabilities_field="same",
        )
    with pytest.raises(ValidationError):
        CalibrationEvaluationInput(path="calibration.jsonl", max_rows=True)
    with pytest.raises(ValidationError):
        CalibrationEvaluationInput(path="calibration.jsonl", max_bytes=True)


def test_calibration_evaluation_cli_emits_metrics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "calibration.jsonl"
    dataset.write_bytes(_payload())
    result = CliRunner().invoke(
        app,
        ["evaluation", "calibration", str(dataset), "--bins", "2", "--json"],
    )
    assert result.exit_code == 0, result.stdout
    report = json.loads(result.stdout)["report"]
    assert report["counts"]["examples_evaluated"] == 3
    assert report["metrics"]["brier_score"] == pytest.approx(0.14)
    assert report["metrics"]["expected_calibration_error"] == pytest.approx(1 - (0.8 + 0.6 + 0.9) / 3)


def test_calibration_evaluation_api_uses_workspace_safe_dataset_and_returns_metrics(tmp_path, monkeypatch):
    import axiom.api.evaluation as evaluation_api

    root = tmp_path / "data"
    root.mkdir()
    (root / "calibration.jsonl").write_bytes(_payload())
    monkeypatch.setattr(evaluation_api, "_workspace_dataset_root", lambda: root)
    monkeypatch.setattr(evaluation_api, "_resolve_workspace_dataset", lambda workspace, relative: workspace / relative)

    response = evaluate_calibration(
        CalibrationEvaluationInput(path="calibration.jsonl", bins=2)
    )

    assert response["report"]["evaluation_type"] == "offline_probability_calibration"
    assert response["report"]["counts"]["examples_evaluated"] == 3
    assert response["report"]["metrics"]["brier_score"] == pytest.approx(0.14)
