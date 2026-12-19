from __future__ import annotations

import io
import json
import math

import pytest
from typer.testing import CliRunner

from axiom.api.evaluation import RankingEvaluationInput, evaluate_ranking
from axiom.cli.main import app
from axiom.evaluation.ranking import evaluate_ranking_jsonl_stream


def _payload() -> bytes:
    rows = [
        {
            "query_id": "private-query-1",
            "ranked_document_ids": ["d2", "d1", "d3"],
            "relevance": {"d1": 3, "d2": 0, "d3": 1, "d4": 4},
        },
        {
            "query_id": "private-query-2",
            "ranked_document_ids": ["x", "y"],
            "relevance": {"x": 2, "y": 0},
        },
    ]
    return b"".join(
        (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )


def _evaluate(payload: bytes, **kwargs):
    kwargs.setdefault("ks", [1, 3])
    return evaluate_ranking_jsonl_stream(
        io.BytesIO(payload),
        path="ranking.jsonl",
        file_name="ranking.jsonl",
        file_size_bytes=len(payload),
        **kwargs,
    )


def test_ranking_metrics_calculate_recall_mrr_map_and_ndcg_at_multiple_cutoffs():
    payload = _payload()
    report = _evaluate(payload)

    assert report["evaluation_type"] == "offline_ranking_metrics"
    assert report["counts"] == {"lines_scanned": 2, "queries_evaluated": 2}
    assert report["cutoffs"] == [1, 3]
    at_one = report["metrics_at_k"]["1"]
    assert at_one == {
        "recall@1": 0.5,
        "mrr@1": 0.5,
        "map@1": 0.5,
        "ndcg@1": 0.5,
    }

    first_query_dcg = 7 / math.log2(3) + 1 / math.log2(4)
    first_query_ideal = 15 + 7 / math.log2(3) + 1 / math.log2(4)
    at_three = report["metrics_at_k"]["3"]
    assert at_three["recall@3"] == pytest.approx(5 / 6)
    assert at_three["mrr@3"] == pytest.approx(0.75)
    assert at_three["map@3"] == pytest.approx((7 / 18 + 1) / 2)
    assert at_three["ndcg@3"] == pytest.approx(((first_query_dcg / first_query_ideal) + 1) / 2)

    assert report["dataset_manifest"]["sha256"]
    serialized = json.dumps(report)
    assert "private-query" not in serialized
    assert '"d1"' not in serialized
    assert '"d4"' not in serialized
    assert report["privacy"] == {
        "query_ids_returned": False,
        "document_ids_returned": False,
        "relevance_judgments_returned": False,
        "raw_values_persisted": False,
    }


@pytest.mark.parametrize(
    "row, message",
    [
        ({"query_id": "q", "ranked_document_ids": ["d", "d"], "relevance": {"d": 1}}, "duplicate IDs"),
        ({"query_id": "q", "ranked_document_ids": ["d"], "relevance": {"d": True}}, "integers from 0 through 4"),
        ({"query_id": "q", "ranked_document_ids": ["d"], "relevance": {"d": 1.5}}, "integers from 0 through 4"),
        ({"query_id": "q", "ranked_document_ids": ["d"], "relevance": {"d": -1}}, "integers from 0 through 4"),
        ({"query_id": "q", "ranked_document_ids": ["d"], "relevance": {"d": 5}}, "integers from 0 through 4"),
        ({"query_id": "q", "ranked_document_ids": ["d"], "relevance": {"d": 0}}, "at least one relevant"),
    ],
)
def test_ranking_evaluator_rejects_invalid_rankings_and_relevance_grades(row, message):
    payload = (json.dumps(row) + "\n").encode()
    with pytest.raises(ValueError, match=message):
        _evaluate(payload)


def test_ranking_evaluator_rejects_duplicate_query_ids_and_duplicate_json_keys():
    row = {
        "query_id": "q",
        "ranked_document_ids": ["d"],
        "relevance": {"d": 1},
    }
    payload = (json.dumps(row) + "\n" + json.dumps(row) + "\n").encode()
    with pytest.raises(ValueError, match="duplicate query ID"):
        _evaluate(payload)

    duplicate_key_payload = (
        b'{"query_id":"q","ranked_document_ids":["d"],'
        b'"relevance":{"d":1,"d":2}}\n'
    )
    with pytest.raises(ValueError, match="duplicate keys"):
        _evaluate(duplicate_key_payload)


def test_ranking_evaluator_validates_cutoffs_and_reports_bounded_scan_scope():
    with pytest.raises(ValueError, match="ascending order"):
        _evaluate(_payload(), ks=[3, 1])
    with pytest.raises(ValueError, match="unique integers"):
        _evaluate(_payload(), ks=[1, 1])

    payload = _payload()
    report = evaluate_ranking_jsonl_stream(
        io.BytesIO(payload),
        path="ranking.jsonl",
        file_name="ranking.jsonl",
        file_size_bytes=len(payload),
        ks=[1],
        max_rows=1,
    )
    assert report["truncated"] is True
    assert report["truncation_reasons"] == ["max_rows"]
    assert report["counts"]["queries_evaluated"] == 1
    assert report["dataset_manifest"]["full_content_hashed"] is False
    assert report["dataset_manifest"]["sha256"] is None
    assert report["dataset_manifest"]["partial_sha256"]


def test_ranking_evaluator_does_not_score_a_partial_final_jsonl_line():
    first = json.dumps({
        "query_id": "q1",
        "ranked_document_ids": ["d1"],
        "relevance": {"d1": 1},
    }, separators=(",", ":")).encode() + b"\\n"
    second = json.dumps({
        "query_id": "q2",
        "ranked_document_ids": ["d2"],
        "relevance": {"d2": 1},
    }, separators=(",", ":")).encode() + b"\\n"
    payload = first + second
    limit = len(first) + 5
    report = evaluate_ranking_jsonl_stream(
        io.BytesIO(payload),
        path="ranking.jsonl",
        file_name="ranking.jsonl",
        file_size_bytes=len(payload),
        ks=[1],
        max_bytes=limit,
    )
    assert report["counts"]["queries_evaluated"] == 1
    assert report["truncated"] is True
    assert report["truncation_reasons"] == ["max_bytes"]


def test_ranking_api_rejects_boolean_cutoffs_and_duplicate_field_names():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        RankingEvaluationInput(path="ranking.jsonl", ks=[True])
    with pytest.raises(ValidationError):
        RankingEvaluationInput(
            path="ranking.jsonl",
            query_id_field="same",
            ranked_ids_field="same",
        )


def test_ranking_evaluator_rejects_oversized_documents_and_unjudged_query():
    too_many_ids = {
        "query_id": "q",
        "ranked_document_ids": [f"d{i}" for i in range(1_002)],
        "relevance": {"d1": 1},
    }
    with pytest.raises(ValueError, match="between 1 and 1000"):
        _evaluate((json.dumps(too_many_ids) + "\n").encode())

    no_relevant_docs = {
        "query_id": "q",
        "ranked_document_ids": ["d"],
        "relevance": {"d": 0},
    }
    with pytest.raises(ValueError, match="at least one relevant"):
        _evaluate((json.dumps(no_relevant_docs) + "\n").encode())


def test_ranking_evaluation_cli_emits_aggregate_metrics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "ranking.jsonl"
    dataset.write_bytes(_payload())
    result = CliRunner().invoke(
        app,
        ["evaluation", "ranking", str(dataset), "--k", "1", "--k", "3", "--json"],
    )
    assert result.exit_code == 0, result.stdout
    report = json.loads(result.stdout)["report"]
    assert report["counts"]["queries_evaluated"] == 2
    assert report["metrics_at_k"]["1"]["mrr@1"] == 0.5


def test_ranking_evaluation_api_uses_workspace_safe_dataset_and_returns_metrics(tmp_path, monkeypatch):
    import axiom.api.evaluation as evaluation_api

    root = tmp_path / "data"
    root.mkdir()
    (root / "ranking.jsonl").write_bytes(_payload())
    monkeypatch.setattr(evaluation_api, "_workspace_dataset_root", lambda: root)
    monkeypatch.setattr(evaluation_api, "_resolve_workspace_dataset", lambda workspace, relative: workspace / relative)

    response = evaluate_ranking(RankingEvaluationInput(path="ranking.jsonl", ks=[1, 3]))

    assert response["report"]["evaluation_type"] == "offline_ranking_metrics"
    assert response["report"]["counts"]["queries_evaluated"] == 2
    assert response["report"]["metrics_at_k"]["1"]["recall@1"] == 0.5
