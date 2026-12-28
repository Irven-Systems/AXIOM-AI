from __future__ import annotations

import hashlib
import io
import json
import threading

import pytest

from kriya.datasets.preparation import (
    DatasetArtifacts,
    DatasetPreparationError,
    collate_tokenized_rows,
    create_jsonl_split_manifest,
    iter_tokenized_jsonl,
    iter_length_aware_tokenized_batches,
    iter_packed_tokenized_rows,
    load_dataset_artifacts,
    materialize_jsonl_splits,
    prepare_tokenized_jsonl,
    verify_dataset_artifacts,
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


def test_near_duplicate_text_grouping_is_opt_in_normalized_and_deterministic():
    base = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega one two three four five six seven eight nine ten"
    lightly_edited = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda altered nu xi omicron pi rho sigma tau upsilon phi chi psi omega one two three four five six seven eight nine ten"
    unrelated = "red orange yellow green blue violet indigo black white silver gold copper bronze pearl ruby emerald sapphire"
    rows = [
        {"id": "first", "text": base},
        {"id": "normalized-copy", "text": "ALPHA, beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega one two three four five six seven eight nine ten!"},
        {"id": "edited-copy", "text": lightly_edited},
        {"id": "unrelated", "text": unrelated},
    ]
    raw = _jsonl(rows)

    default_manifest = create_jsonl_split_manifest(io.BytesIO(raw), seed=4)
    ratios = {"train": 0.5, "validation": 0.5, "test": 0.0}
    first = create_jsonl_split_manifest(io.BytesIO(raw), seed=4, text_field="text", ratios=ratios)
    second = create_jsonl_split_manifest(io.BytesIO(raw), seed=4, text_field="text", ratios=ratios)

    assert default_manifest["group_count"] == 4
    assert first == second
    assert first["group_count"] == 2
    assert first["leakage_checks"]["near_duplicate_method"] == "normalized-word-3-shingle-jaccard-v1"
    assert first["leakage_checks"]["near_duplicate_jaccard_threshold"] == 0.8
    assert first["leakage_checks"]["cross_split_group_count"] == 0
    split_for_row = {
        index: name
        for name, details in first["splits"].items()
        for index in details["row_indices"]
    }
    assert split_for_row[0] == split_for_row[1] == split_for_row[2]
    assert split_for_row[3] != split_for_row[0]
    assert base not in json.dumps(first)


def test_near_duplicate_grouping_rejects_invalid_text_and_mixed_labels():
    with pytest.raises(DatasetPreparationError, match="string in the configured text field"):
        create_jsonl_split_manifest(
            io.BytesIO(_jsonl([{"text": 42}])), seed=2, text_field="text"
        )

    rows = [
        {"text": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega one two three four five six seven eight nine ten", "label": "one"},
        {"text": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda changed nu xi omicron pi rho sigma tau upsilon phi chi psi omega one two three four five six seven eight nine ten", "label": "two"},
    ]
    with pytest.raises(DatasetPreparationError, match="different labels"):
        create_jsonl_split_manifest(
            io.BytesIO(_jsonl(rows)), seed=2, text_field="text", label_field="label"
        )


def _token_row(source_row: int, token_ids: list[int]) -> dict:
    return {
        "source_row": source_row,
        "input_ids": token_ids,
        "attention_mask": [1] * len(token_ids),
        "labels": token_ids.copy(),
    }


def test_length_aware_batches_obey_padded_token_budget_and_keep_row_mapping():
    rows = [
        _token_row(0, [10, 11, 12, 13]),
        _token_row(1, [20, 21]),
        _token_row(2, [30, 31]),
    ]
    batches = list(iter_length_aware_tokenized_batches(
        iter(rows),
        pad_token_id=99,
        max_batch_size=3,
        max_batch_tokens=8,
        max_total_tokens=8,
        bucket_size=3,
    ))

    assert len(batches) == 2
    assert batches[0] == {
        "input_ids": [[20, 21], [30, 31]],
        "attention_mask": [[1, 1], [1, 1]],
        "labels": [[20, 21], [30, 31]],
        "source_rows": [1, 2],
    }
    assert batches[1] == {
        "input_ids": [[10, 11, 12, 13]],
        "attention_mask": [[1, 1, 1, 1]],
        "labels": [[10, 11, 12, 13]],
        "source_rows": [0],
    }


def test_packed_rows_mask_document_boundaries_and_expose_attention_segments():
    packed = list(iter_packed_tokenized_rows(
        iter([_token_row(7, [10, 11]), _token_row(8, [20, 21])]),
        max_sequence_length=4,
    ))

    assert packed == [{
        "input_ids": [10, 11, 20, 21],
        "attention_mask": [1, 1, 1, 1],
        "labels": [-100, 11, -100, 21],
        "position_ids": [0, 1, 0, 1],
        "segment_ids": [0, 0, 1, 1],
        "source_rows": [7, 8],
    }]

    split_packs = list(iter_packed_tokenized_rows(
        [_token_row(9, [1, 2, 3]), _token_row(10, [4, 5])],
        max_sequence_length=3,
    ))
    assert [pack["source_rows"] for pack in split_packs] == [[9], [10]]
    assert split_packs[1]["labels"] == [-100, 5]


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


def test_split_artifacts_are_deterministic_persistent_and_fingerprint_verified(tmp_path):
    rows = [
        {"label": "one", "text": "row one"},
        {"label": "one", "text": "row two"},
        {"label": "one", "text": "row five"},
        {"label": "two", "text": "row three"},
        {"label": "two", "text": "row four"},
        {"label": "two", "text": "row six"},
    ]
    source_bytes = _jsonl(rows)
    output_relatives = {
        "train": "data/train.jsonl",
        "validation": "data/validation.jsonl",
        "test": "data/test.jsonl",
    }
    artifacts_by_root = []

    for root_name in ("first", "second"):
        root = tmp_path / root_name
        data_dir = root / "data"
        data_dir.mkdir(parents=True)
        source_path = data_dir / "source.jsonl"
        source_path.write_bytes(source_bytes)
        with source_path.open("rb") as source:
            artifacts = materialize_jsonl_splits(
                source,
                workspace_root=root,
                output_paths=output_relatives,
                manifest_path="data/splits.json",
                seed="stable",
                ratios={"train": 0.5, "validation": 0.25, "test": 0.25},
                label_field="label",
            )
        artifacts_by_root.append((root, artifacts))

    first_root, first = artifacts_by_root[0]
    second_root, second = artifacts_by_root[1]
    assert isinstance(first, DatasetArtifacts)
    assert first.source_fingerprint == hashlib.sha256(source_bytes).hexdigest()
    assert first.counts == {"train": 2, "validation": 2, "test": 2}
    assert first.manifest_sha256 == second.manifest_sha256
    assert sum(first.counts.values()) == len(rows)
    for split_name in ("train", "validation", "test"):
        assert first.split_paths[split_name].read_bytes() == second.split_paths[split_name].read_bytes()

    manifest = json.loads(first.manifest_path.read_text(encoding="utf-8"))
    assert verify_preparation_manifest(manifest) is True
    assert manifest["source_sha256"] == first.source_fingerprint
    assert manifest["seed"] == "stable"
    assert manifest["splits"]["train"]["path"] == "data/train.jsonl"
    assert manifest["splits"]["train"]["sha256"] == hashlib.sha256(
        first.split_paths["train"].read_bytes()
    ).hexdigest()
    assert verify_dataset_artifacts(first, workspace_root=first_root, source_path="data/source.jsonl") is True
    loaded = load_dataset_artifacts(
        workspace_root=first_root,
        manifest_path="data/splits.json",
        source_path="data/source.jsonl",
    )
    assert loaded == first
    assert verify_dataset_artifacts(loaded, workspace_root=second_root) is False

    (first_root / "data" / "source.jsonl").write_bytes(_jsonl([{"label": "changed", "text": "changed"}]))
    assert verify_dataset_artifacts(loaded, workspace_root=first_root, source_path="data/source.jsonl") is False


def test_materialized_splits_apply_near_duplicate_text_grouping(tmp_path):
    long_text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega one two three four five six seven eight nine ten"
    rows = [
        {"tag": "near-copy", "text": long_text},
        {"tag": "near-copy", "text": long_text.upper().replace("DELTA", "delta,")},
        {"text": "red amber green blue violet indigo silver orange black white yellow brown cyan magenta"},
        {"text": "river mountain forest valley meadow orchard desert island canyon glacier"},
        {"text": "quiet morning sunlight window garden coffee notebook paper pencil"},
        {"text": "winter lantern snowfall cabin fireplace wool blanket"},
    ]
    root = tmp_path / "workspace"
    data_dir = root / "data"
    data_dir.mkdir(parents=True)
    source_path = data_dir / "source.jsonl"
    source_path.write_bytes(_jsonl(rows))

    with source_path.open("rb") as source:
        artifacts = materialize_jsonl_splits(
            source,
            workspace_root=root,
            output_paths={
                "train": "data/train.jsonl",
                "validation": "data/validation.jsonl",
                "test": "data/test.jsonl",
            },
            manifest_path="data/splits.json",
            seed="duplicate-check",
            text_field="text",
            ratios={"train": 0.4, "validation": 0.3, "test": 0.3},
        )

    manifest = json.loads(artifacts.manifest_path.read_text(encoding="utf-8"))
    assert manifest["leakage_checks"]["near_duplicate_method"] == "normalized-word-3-shingle-jaccard-v1"
    pair_splits = [
        name for name, split_path in artifacts.split_paths.items()
        if sum(
            json.loads(line).get("tag") == "near-copy"
            for line in split_path.read_text(encoding="utf-8").splitlines()
        ) == 2
    ]
    assert len(pair_splits) == 1


def test_split_artifact_manifest_is_commit_marker_and_outputs_are_not_replaced(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    output_relatives = {
        "train": "data/train.jsonl",
        "validation": "data/validation.jsonl",
        "test": "data/test.jsonl",
    }
    raw = _jsonl([{"text": "alpha"}, {"text": "beta"}])

    with pytest.raises(DatasetPreparationError, match="output byte limit"):
        materialize_jsonl_splits(
            io.BytesIO(raw),
            workspace_root=tmp_path,
            output_paths=output_relatives,
            manifest_path="data/splits.json",
            seed=1,
            max_output_bytes=4,
        )
    assert sorted(path.name for path in data_dir.iterdir()) == []

    existing = data_dir / "test.jsonl"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(DatasetPreparationError, match="new files"):
        materialize_jsonl_splits(
            io.BytesIO(raw),
            workspace_root=tmp_path,
            output_paths=output_relatives,
            manifest_path="data/splits.json",
            seed=1,
        )
    assert existing.read_text(encoding="utf-8") == "keep"


def test_split_artifact_outputs_must_stay_inside_the_explicit_workspace(tmp_path):
    (tmp_path / "data").mkdir()
    with pytest.raises(DatasetPreparationError, match="workspace-relative"):
        materialize_jsonl_splits(
            io.BytesIO(_jsonl([{"text": "private"}])),
            workspace_root=tmp_path,
            output_paths={
                "train": "../outside/train.jsonl",
                "validation": "data/validation.jsonl",
                "test": "data/test.jsonl",
            },
            manifest_path="data/splits.json",
            seed=1,
        )
    assert list((tmp_path / "data").iterdir()) == []


def test_tokenized_loader_verifies_fingerprint_and_collates_right_padded_rows(tmp_path):
    raw = _jsonl([{"text": "ab"}, {"text": "c"}])
    tokenized_path = tmp_path / "tokens.jsonl"
    tokenizer_fingerprint = hashlib.sha256(b"tokenizer-v1").hexdigest()
    with tokenized_path.open("wb") as output:
        manifest = prepare_tokenized_jsonl(
            io.BytesIO(raw),
            output,
            tokenizer=CharacterTokenizer(),
            tokenizer_fingerprint=tokenizer_fingerprint,
        )

    rows = list(iter_tokenized_jsonl(
        tokenized_path,
        expected_sha256=manifest["output_sha256"],
    ))
    batch = collate_tokenized_rows(rows, pad_token_id=99)
    assert batch == {
        "input_ids": [[1, ord("a"), ord("b")], [1, ord("c"), 99]],
        "attention_mask": [[1, 1, 1], [1, 1, 0]],
        "labels": [[1, ord("a"), ord("b")], [1, ord("c"), -100]],
        "source_rows": [0, 1],
    }

    tokenized_path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(DatasetPreparationError, match="fingerprint"):
        list(iter_tokenized_jsonl(
            tokenized_path,
            expected_sha256=manifest["output_sha256"],
        ))
