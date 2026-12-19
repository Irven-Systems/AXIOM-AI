"""Bounded offline ranking metrics for precomputed retrieval/reranking JSONL."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, BinaryIO

DEFAULT_RANKING_KS = (1, 3, 5, 10)
MAX_RANKING_K_VALUES = 10
MAX_RANKING_K = 100
MAX_RANKED_DOCUMENTS = 1_000
MAX_RELEVANCE_DOCUMENTS = 1_000
MAX_RANKING_ID_CHARS = 256
MAX_RANKING_QUERY_ID_CHARS = 128
DEFAULT_RANKING_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_RANKING_MAX_ROWS = 100_000
DEFAULT_RANKING_MAX_LINE_BYTES = 1024 * 1024


class _DuplicateJSONKeyError(ValueError):
    """A JSON object contains a repeated key."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONKeyError("JSON objects must not contain duplicate keys.")
        result[key] = value
    return result


def _validate_ids(values: Any, *, label: str, limit: int) -> list[str]:
    if not isinstance(values, list) or not 1 <= len(values) <= limit:
        raise ValueError(f"{label} must contain between 1 and {limit} entries.")
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > MAX_RANKING_ID_CHARS
            or value != value.strip()
        ):
            raise ValueError(f"{label} entries must be non-empty IDs up to {MAX_RANKING_ID_CHARS} characters.")
        if value in seen:
            raise ValueError(f"{label} must not contain duplicate IDs.")
        seen.add(value)
        normalized.append(value)
    return normalized


def _ranking_metrics(
    ranked_ids: list[str],
    relevance: dict[str, int],
    *,
    k: int,
) -> dict[str, float]:
    relevant_total = sum(grade > 0 for grade in relevance.values())
    if relevant_total < 1:
        raise ValueError("Every query must include at least one positively judged relevant document.")

    retrieved = ranked_ids[:k]
    first_relevant_rank: int | None = None
    relevant_retrieved = 0
    precision_sum = 0.0
    dcg = 0.0
    for rank, document_id in enumerate(retrieved, start=1):
        grade = relevance.get(document_id, 0)
        if grade > 0:
            relevant_retrieved += 1
            precision_sum += relevant_retrieved / rank
            if first_relevant_rank is None:
                first_relevant_rank = rank
        if grade > 0:
            dcg += (2**grade - 1) / math.log2(rank + 1)

    ideal_gains = sorted(
        (2**grade - 1 for grade in relevance.values() if grade > 0),
        reverse=True,
    )[:k]
    ideal_dcg = math.fsum(
        gain / math.log2(rank + 1)
        for rank, gain in enumerate(ideal_gains, start=1)
    )
    return {
        "recall": relevant_retrieved / relevant_total,
        "mrr": 0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank,
        "map": precision_sum / relevant_total,
        "ndcg": 0.0 if ideal_dcg <= 0 else dcg / ideal_dcg,
    }


def evaluate_ranking_jsonl_stream(
    stream: BinaryIO,
    *,
    path: str,
    file_name: str,
    file_size_bytes: int,
    query_id_field: str = "query_id",
    ranked_ids_field: str = "ranked_document_ids",
    relevance_field: str = "relevance",
    ks: tuple[int, ...] | list[int] = DEFAULT_RANKING_KS,
    max_bytes: int = DEFAULT_RANKING_MAX_BYTES,
    max_rows: int = DEFAULT_RANKING_MAX_ROWS,
    max_line_bytes: int = DEFAULT_RANKING_MAX_LINE_BYTES,
) -> dict[str, Any]:
    """Evaluate ranked document IDs against graded relevance judgments.

    Each JSONL object contains a unique query ID, an ordered list of retrieved
    document IDs, and a document-ID-to-integer-grade mapping. Grade zero is
    non-relevant; grades 1–4 are increasingly relevant. The result contains
    metrics only and does not return any query, document, or judgment IDs.
    """
    field_names = (query_id_field, ranked_ids_field, relevance_field)
    if any(
        not isinstance(field, str)
        or not field.strip()
        or len(field) > 160
        for field in field_names
    ) or len(set(field_names)) != len(field_names):
        raise ValueError("Ranking field names must be three distinct non-empty names up to 160 characters.")
    if (
        not isinstance(ks, (list, tuple))
        or not 1 <= len(ks) <= MAX_RANKING_K_VALUES
        or any(type(k) is not int or not 1 <= k <= MAX_RANKING_K for k in ks)
        or len(set(ks)) != len(ks)
    ):
        raise ValueError(
            f"Ranking cutoffs must contain 1–{MAX_RANKING_K_VALUES} unique integers from 1 through {MAX_RANKING_K}."
        )
    if tuple(ks) != tuple(sorted(ks)):
        raise ValueError("Ranking cutoffs must be supplied in ascending order.")
    for label, value in (
        ("file size", file_size_bytes),
        ("byte limit", max_bytes),
        ("row limit", max_rows),
        ("line limit", max_line_bytes),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"Ranking {label} must be a non-negative integer.")
    if max_bytes < 1 or max_rows < 1 or max_line_bytes < 1:
        raise ValueError("Ranking scan limits must be positive integers.")
    if max_bytes > 256 * 1024 * 1024 or max_rows > 500_000 or max_line_bytes > 8 * 1024 * 1024:
        raise ValueError("Ranking scan limits exceed the supported safety ceiling.")

    sums = {
        k: {"recall": 0.0, "mrr": 0.0, "map": 0.0, "ndcg": 0.0}
        for k in ks
    }
    seen_queries: set[str] = set()
    digest = hashlib.sha256()
    bytes_scanned = 0
    lines_scanned = 0
    truncation_reasons: set[str] = set()

    stream.seek(0)
    while lines_scanned < max_rows and bytes_scanned < max_bytes:
        raw_line = stream.readline(min(max_line_bytes + 1, max_bytes - bytes_scanned))
        if not raw_line:
            break
        bytes_scanned += len(raw_line)
        digest.update(raw_line)
        lines_scanned += 1
        if len(raw_line) > max_line_bytes:
            raise ValueError(f"Ranking JSONL row {lines_scanned} exceeds the {max_line_bytes}-byte line limit.")
        if bytes_scanned == max_bytes and file_size_bytes > bytes_scanned and not raw_line.endswith(b"\\n"):
            truncation_reasons.add("max_bytes")
            break
        if not raw_line.strip():
            raise ValueError(f"Ranking JSONL row {lines_scanned} must not be blank.")
        try:
            row = json.loads(
                raw_line.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("Non-finite JSON values are not allowed.")),
            )
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, _DuplicateJSONKeyError, ValueError) as exc:
            raise ValueError(f"Ranking JSONL row {lines_scanned} is invalid: {exc}") from None
        if not isinstance(row, dict):
            raise ValueError(f"Ranking JSONL row {lines_scanned} must be a JSON object.")

        query_id = row.get(query_id_field)
        if (
            not isinstance(query_id, str)
            or not query_id.strip()
            or len(query_id) > MAX_RANKING_QUERY_ID_CHARS
            or query_id != query_id.strip()
        ):
            raise ValueError(
                f"Ranking JSONL row {lines_scanned} requires a query ID up to {MAX_RANKING_QUERY_ID_CHARS} characters."
            )
        if query_id in seen_queries:
            raise ValueError(f"Ranking JSONL contains a duplicate query ID at row {lines_scanned}.")
        seen_queries.add(query_id)

        ranked_ids = _validate_ids(
            row.get(ranked_ids_field),
            label=f"Ranked document IDs on row {lines_scanned}",
            limit=MAX_RANKED_DOCUMENTS,
        )
        relevance = row.get(relevance_field)
        if not isinstance(relevance, dict) or not 1 <= len(relevance) <= MAX_RELEVANCE_DOCUMENTS:
            raise ValueError(
                f"Relevance judgments on row {lines_scanned} must contain 1–{MAX_RELEVANCE_DOCUMENTS} documents."
            )
        normalized_relevance: dict[str, int] = {}
        for document_id, grade in relevance.items():
            if (
                not isinstance(document_id, str)
                or not document_id.strip()
                or len(document_id) > MAX_RANKING_ID_CHARS
                or document_id != document_id.strip()
            ):
                raise ValueError(f"Relevance document IDs on row {lines_scanned} are invalid.")
            if type(grade) is not int or not 0 <= grade <= 4:
                raise ValueError(f"Relevance grades on row {lines_scanned} must be integers from 0 through 4.")
            normalized_relevance[document_id] = grade
        if not any(grade > 0 for grade in normalized_relevance.values()):
            raise ValueError(f"Ranking JSONL row {lines_scanned} must contain at least one relevant document.")

        for k in ks:
            values = _ranking_metrics(ranked_ids, normalized_relevance, k=k)
            for metric, score in values.items():
                sums[k][metric] += score

    if bytes_scanned >= max_bytes and file_size_bytes > bytes_scanned:
        truncation_reasons.add("max_bytes")
    if lines_scanned >= max_rows and file_size_bytes > bytes_scanned:
        truncation_reasons.add("max_rows")
    if lines_scanned == 0:
        raise ValueError("Ranking JSONL contains no query rows within the configured scan limits.")

    query_count = len(seen_queries)
    metrics_at_k = {
        str(k): {
            f"{name}@{k}": values[name] / query_count
            for name in ("recall", "mrr", "map", "ndcg")
        }
        for k, values in sums.items()
    }
    complete_hash = bytes_scanned == file_size_bytes and not truncation_reasons
    return {
        "metric_schema_version": 1,
        "evaluation_type": "offline_ranking_metrics",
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
            "query_id": query_id_field,
            "ranked_document_ids": ranked_ids_field,
            "relevance": relevance_field,
        },
        "counts": {
            "lines_scanned": lines_scanned,
            "queries_evaluated": query_count,
        },
        "cutoffs": list(ks),
        "metrics_at_k": metrics_at_k,
        "truncated": bool(truncation_reasons),
        "truncation_reasons": sorted(truncation_reasons),
        "limits": {
            "max_bytes": max_bytes,
            "max_rows": max_rows,
            "max_line_bytes": max_line_bytes,
            "max_ranked_documents_per_query": MAX_RANKED_DOCUMENTS,
            "max_relevance_documents_per_query": MAX_RELEVANCE_DOCUMENTS,
            "max_relevance_grade": 4,
        },
        "privacy": {
            "query_ids_returned": False,
            "document_ids_returned": False,
            "relevance_judgments_returned": False,
            "raw_values_persisted": False,
        },
        "scope_note": (
            "Macro-averaged offline ranking metrics over the evaluated JSONL queries. "
            "Recall and average precision use all positively judged documents in each query's "
            "provided relevance mapping as the denominator. Unjudged retrieved documents are "
            "treated as non-relevant. nDCG uses gains 2^grade − 1 and logarithmic rank discount. "
            "A bounded scan describes only the queries observed in that scan."
        ),
    }
