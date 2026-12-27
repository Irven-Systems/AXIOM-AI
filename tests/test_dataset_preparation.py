from __future__ import annotations

import hashlib
import io
import json
import threading

import pytest

from kriya.datasets.preparation import (
    DatasetPreparationError,
    create_jsonl_split_manifest,
    prepare_tokenized_jsonl,
    verify_preparation_manifest,
)
from kriya.datasets.progress import DatasetScanCancelled


class CharacterTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        prefix = [1] if add_special_tokens else []
        return [*prefix, *(ord(character) for character in text)]


def _jsonl(rows: list[dict]) -> bytes:
    return b"".join(
        (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )


def test_tokenized_preparation_is_reproducible_bounded_and_value_free():
    raw = _jsonl([
        {"text": "private alpha", "email": "person@example.test"},
        {"text": "beta"},
    ])
    source = io.BytesIO(raw)
    first_output = io.BytesIO()
    fingerprint = hashlib.sha256(b"test-tokenizer-v1").hexdigest()

    first = prepare_tokenized_jsonl(
        source,
        first_output,
        tokenizer=CharacterTokenizer(),
        tokenizer_fingerprint=fingerprint,
        max_sequence_length=6,
    )
    second_output = io.BytesIO()
    second = prepare_tokenized_jsonl(
        io.BytesIO(raw),
        second_output,
        tokenizer=CharacterTokenizer(),
        tokenizer_fingerprint=fingerprint,
        max_sequence_length=6,
    )

    assert first == second
    assert verify_preparation_manifest(first) is True
    assert first["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert first["output_sha256"] == hashlib.sha256(first_output.getvalue()).hexdigest()
    assert first["source_rows"] == 2
    assert first["prepared_rows"] == 2
    assert first["truncated_rows"] == 1
    assert first["tokens"]["total"] == 11
    assert b"private alpha" not in first_output.getvalue()
    assert b"person@example.test" not in first_output.getvalue()
    records = [json.loads(line) for line in first_output.getvalue().splitlines()]
    assert records[0]["input_ids"] == records[0]["labels"]
    assert records[0]["attention_mask"] == [1] * len(records[0]["input_ids"])
    assert records[0]["source_row"] == 0
    assert records[1]["source_row"] == 1

    tampered = dict(first)
    tampered["truncated_rows"] += 1
    assert verify_preparation_manifest(tampered) is False


def test_tokenized_preparation_requires_a_fingerprinted_tokenizer_and_empty_output():
    raw = _jsonl([{"text": "small"}])
    with pytest.raises(DatasetPreparationError, match="fingerprint"):
        prepare_tokenized_jsonl(
            io.BytesIO(raw),
            io.BytesIO(),
            tokenizer=CharacterTokenizer(),
            tokenizer_fingerprint="unknown",
        )

    output = io.BytesIO(b"existing")
    output.seek(0)
    with pytest.raises(DatasetPreparationError, match="empty"):
        prepare_tokenized_jsonl(
            io.BytesIO(raw),
            output,
            tokenizer=CharacterTokenizer(),
            tokenizer_fingerprint=hashlib.sha256(b"tokenizer").hexdigest(),
        )


def test_tokenized_preparation_rejects_invalid_rows_without_echoing_private_text():
    raw = _jsonl([{"body": "PRIVATE_SENTINEL"}])
    output = io.BytesIO()
    with pytest.raises(DatasetPreparationError) as error:
        prepare_tokenized_jsonl(
            io.BytesIO(raw),
            output,
            tokenizer=CharacterTokenizer(),
            tokenizer_fingerprint=hashlib.sha256(b"tokenizer").hexdigest(),
        )
    assert "PRIVATE_SENTINEL" not in str(error.value)


def test_tokenized_preparation_enforces_byte_row_token_and_cancellation_limits():
    raw = _jsonl([{"text": "a"}, {"text": "b"}])
    fingerprint = hashlib.sha256(b"tokenizer").hexdigest()

    with pytest.raises(DatasetPreparationError, match="byte limit"):
        prepare_tokenized_jsonl(
            io.BytesIO(raw), io.BytesIO(), tokenizer=CharacterTokenizer(),
            tokenizer_fingerprint=fingerprint, max_bytes=4, max_line_bytes=4,
        )
    with pytest.raises(DatasetPreparationError, match="row limit"):
        prepare_tokenized_jsonl(
            io.BytesIO(raw), io.BytesIO(), tokenizer=CharacterTokenizer(),
            tokenizer_fingerprint=fingerprint, max_rows=1,
        )
    with pytest.raises(DatasetPreparationError, match="total token limit"):
        prepare_tokenized_jsonl(
            io.BytesIO(raw), io.BytesIO(), tokenizer=CharacterTokenizer(),
            tokenizer_fingerprint=fingerprint, max_total_tokens=2,
        )

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(DatasetScanCancelled):
        prepare_tokenized_jsonl(
            io.BytesIO(raw), io.BytesIO(), tokenizer=CharacterTokenizer(),
            tokenizer_fingerprint=fingerprint, cancel_event=cancel,
        )


def test_split_manifest_is_deterministic_stratified_and_keeps_duplicates_together():
    rows = [
        {"id": f"positive-{index}", "label": "positive", "text": f"example {index}"}
        for index in range(4)
    ] + [
        {"id": f"negative-{index}", "label": "negative", "text": f"other {index}"}
        for index in range(4)
    ]
    rows.append(dict(rows[0]))
    source = _jsonl(rows)
    kwargs = {
        "seed": 42,
        "ratios": {"train": 0.5, "validation": 0.25, "test": 0.25},
        "label_field": "label",
        "group_field": "id",
    }
    first = create_jsonl_split_manifest(io.BytesIO(source), **kwargs)
    second = create_jsonl_split_manifest(io.BytesIO(source), **kwargs)

    assert first == second
    assert verify_preparation_manifest(first) is True
    assert first["row_count"] == 9
    assert first["group_count"] == 8
    assert first["strata_count"] == 2
    assert first["leakage_checks"]["cross_split_group_count"] == 0
    assert sum(first["splits"][name]["row_count"] for name in ("train", "validation", "test")) == 9
    group_counts_by_label = {"positive": [], "negative": []}
    for split_name in ("train", "validation", "test"):
        indexes = first["splits"][split_name]["row_indices"]
        for label in group_counts_by_label:
            group_counts_by_label[label].append(len({rows[index]["id"] for index in indexes if rows[index]["label"] == label}))
    assert group_counts_by_label == {"positive": [2, 1, 1], "negative": [2, 1, 1]}
    duplicate_splits = {
        name
        for name, details in first["splits"].items()
        if 0 in details["row_indices"] or 8 in details["row_indices"]
    }
    assert len(duplicate_splits) == 1
    rendered = json.dumps(first)
    assert "positive" not in rendered
    assert "negative" not in rendered
    assert "example 0" not in rendered


def test_split_manifest_groups_records_and_rejects_mixed_group_labels():
    grouped_rows = [
        {"group": "document-a", "label": "same", "text": "part one"},
        {"group": "document-a", "label": "same", "text": "part two"},
        {"group": "document-b", "label": "other", "text": "part three"},
    ]
    manifest = create_jsonl_split_manifest(
        io.BytesIO(_jsonl(grouped_rows)),
        seed="stable",
        ratios={"train": 0.5, "validation": 0.25, "test": 0.25},
        label_field="label",
        group_field="group",
    )
    first_split = next(
        name for name, details in manifest["splits"].items()
        if 0 in details["row_indices"]
    )
    assert 1 in manifest["splits"][first_split]["row_indices"]

    mixed_rows = [
        {"group": "document-a", "label": "one"},
        {"group": "document-a", "label": "two"},
    ]
    with pytest.raises(DatasetPreparationError, match="different labels"):
        create_jsonl_split_manifest(
            io.BytesIO(_jsonl(mixed_rows)),
            seed=1,
            label_field="label",
            group_field="group",
        )


def test_split_manifest_enforces_limits_and_never_splits_exact_duplicate_rows():
    duplicate = {"text": "reused"}
    raw = _jsonl([duplicate, {"text": "unique"}, duplicate])
    manifest = create_jsonl_split_manifest(io.BytesIO(raw), seed=7)
    locations = {
        name for name, details in manifest["splits"].items()
        if 0 in details["row_indices"] or 2 in details["row_indices"]
    }
    assert len(locations) == 1
    assert manifest["group_count"] == 2

    with pytest.raises(DatasetPreparationError, match="byte limit"):
        create_jsonl_split_manifest(io.BytesIO(raw), seed=7, max_bytes=4, max_line_bytes=4)
    with pytest.raises(DatasetPreparationError, match="row limit"):
        create_jsonl_split_manifest(io.BytesIO(raw), seed=7, max_rows=1)


def test_null_group_values_are_unassigned_while_exact_duplicates_stay_together():
    rows = [
        {"group": None, "text": "duplicate"},
        {"group": None, "text": "other null row"},
        {"group": None, "text": "duplicate"},
        {"group": "shared", "text": "grouped one"},
        {"group": "shared", "text": "grouped two"},
    ]
    manifest = create_jsonl_split_manifest(
        io.BytesIO(_jsonl(rows)), seed=9, group_field="group"
    )

    assert manifest["group_count"] == 3
    split_for_row = {
        index: name
        for name, details in manifest["splits"].items()
        for index in details["row_indices"]
    }
    assert split_for_row[0] == split_for_row[2]
    assert split_for_row[3] == split_for_row[4]


def test_split_planner_polls_cancellation_after_reading_before_cpu_allocation():
    class CancelAfterInputChecks:
        def __init__(self, input_check_count: int):
            self.input_check_count = input_check_count
            self.calls = 0

        def is_set(self) -> bool:
            self.calls += 1
            return self.calls > self.input_check_count

    rows = [{"text": f"row-{index}"} for index in range(4)]
    # The bounded reader polls once per record and once for EOF. The next poll
    # must happen in CPU-side union/group allocation, before a manifest returns.
    cancellation = CancelAfterInputChecks(input_check_count=len(rows) + 1)
    with pytest.raises(DatasetScanCancelled):
        create_jsonl_split_manifest(
            io.BytesIO(_jsonl(rows)), seed=11, cancel_event=cancellation
        )
    assert cancellation.calls == len(rows) + 2
