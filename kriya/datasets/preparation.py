"""Deterministic, bounded dataset preparation primitives.

The helpers in this module operate on already-open local streams. Callers are
responsible for opening workspace files with the repository's safe-path APIs
and for publishing tokenized output atomically. Tokenizer execution is injected
by the caller; this module never downloads a model or executes remote code.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from decimal import Decimal
from typing import Any, BinaryIO, Callable, Protocol, Sequence
from threading import Event

from kriya.datasets.progress import check_scan_cancelled

DEFAULT_PREPARATION_MAX_BYTES = 256 * 1024 * 1024
MAX_PREPARATION_MAX_BYTES = 1024 * 1024 * 1024
DEFAULT_PREPARATION_MAX_ROWS = 100_000
MAX_PREPARATION_MAX_ROWS = 1_000_000
DEFAULT_PREPARATION_MAX_LINE_BYTES = 1024 * 1024
MAX_PREPARATION_MAX_LINE_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_SEQUENCE_LENGTH = 4096
MAX_SEQUENCE_LENGTH = 131_072
DEFAULT_MAX_TOTAL_TOKENS = 16_000_000
MAX_TOTAL_TOKENS = 100_000_000
DEFAULT_MAX_OUTPUT_BYTES = 512 * 1024 * 1024
MAX_OUTPUT_BYTES = 4 * 1024 * 1024 * 1024
_SPLIT_NAMES = ("train", "validation", "test")
_SHA256_LENGTH = 64


class DatasetPreparationError(ValueError):
    """A dataset failed validation or exceeded a preparation resource bound."""


class BoundedTokenizer(Protocol):
    """Local tokenizer interface consumed by :func:`prepare_tokenized_jsonl`.

    The adapter may wrap a local Hugging Face tokenizer. Implementations must
    return unpadded integer IDs and must not perform network access.
    """

    def encode(self, text: str, *, add_special_tokens: bool = True) -> Sequence[int]: ...


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON constant: {value}")


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _limits(max_bytes: int, max_rows: int, max_line_bytes: int) -> None:
    if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_PREPARATION_MAX_BYTES:
        raise DatasetPreparationError("Dataset byte limit is outside the supported range.")
    if type(max_rows) is not int or not 1 <= max_rows <= MAX_PREPARATION_MAX_ROWS:
        raise DatasetPreparationError("Dataset row limit is outside the supported range.")
    if (
        type(max_line_bytes) is not int
        or not 1 <= max_line_bytes <= MAX_PREPARATION_MAX_LINE_BYTES
        or max_line_bytes > max_bytes
    ):
        raise DatasetPreparationError("Dataset line limit is outside the supported range.")


def _stream_snapshot(stream: BinaryIO) -> tuple[int, int] | None:
    try:
        info = os.fstat(stream.fileno())
    except (AttributeError, OSError, ValueError):
        return None
    return (info.st_size, info.st_mtime_ns)


def _require_start(stream: BinaryIO, label: str) -> None:
    try:
        position = stream.tell()
    except (AttributeError, OSError, ValueError):
        return
    if position != 0:
        raise DatasetPreparationError(f"{label} stream must start at byte zero.")


def _require_empty_output(stream: BinaryIO) -> None:
    try:
        if not stream.seekable():
            return
        position = stream.tell()
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(position)
    except (AttributeError, OSError, ValueError):
        # Non-seekable outputs are supported; their caller must provide an empty
        # staging stream and publish it only after successful return.
        return
    if size != 0:
        raise DatasetPreparationError("Tokenized output stream must be empty.")


def _seal_manifest(payload: dict[str, Any]) -> dict[str, Any]:
    digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    return {**payload, "manifest_sha256": digest}


def verify_preparation_manifest(manifest: Any) -> bool:
    """Verify the content digest attached to a returned preparation manifest."""
    if not isinstance(manifest, dict):
        return False
    digest = manifest.get("manifest_sha256")
    if not isinstance(digest, str) or len(digest) != _SHA256_LENGTH:
        return False
    if any(ch not in "0123456789abcdef" for ch in digest):
        return False
    payload = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    try:
        expected = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        return False
    return digest == expected


def _read_bounded_jsonl(
    stream: BinaryIO,
    *,
    max_bytes: int,
    max_rows: int,
    max_line_bytes: int,
    on_line: Callable[[dict[str, Any], int, int], None],
    cancel_event: Event | None,
) -> tuple[str, int, int, int]:
    """Visit valid object rows while hashing exact input bytes under hard caps."""
    _limits(max_bytes, max_rows, max_line_bytes)
    _require_start(stream, "Dataset")
    initial = _stream_snapshot(stream)
    digest = hashlib.sha256()
    total_bytes = line_number = record_count = blank_lines = 0

    while True:
        check_scan_cancelled(cancel_event)
        remaining_bytes = max_bytes - total_bytes
        remaining_line = max_line_bytes + 1
        read_size = min(remaining_bytes + 1, remaining_line)
        raw = stream.readline(max(1, read_size))
        if not raw:
            break
        if len(raw) > remaining_bytes:
            raise DatasetPreparationError("Dataset exceeds the byte limit.")
        total_bytes += len(raw)
        digest.update(raw)
        line_number += 1
        body = raw.rstrip(b"\r\n")
        if len(body) > max_line_bytes:
            raise DatasetPreparationError(f"Dataset line {line_number} exceeds the line limit.")
        if not body.strip():
            blank_lines += 1
            continue
        try:
            value = json.loads(body.decode("utf-8"), parse_constant=_reject_constant)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
            raise DatasetPreparationError(f"Dataset line {line_number} is not valid UTF-8 JSON.") from None
        if not isinstance(value, dict):
            raise DatasetPreparationError(f"Dataset line {line_number} must contain a JSON object.")
        record_count += 1
        if record_count > max_rows:
            raise DatasetPreparationError("Dataset exceeds the row limit.")
        on_line(value, record_count - 1, line_number)

    final = _stream_snapshot(stream)
    if initial is not None and final is not None and initial != final:
        raise DatasetPreparationError("Dataset changed during preparation.")
    return digest.hexdigest(), total_bytes, record_count, blank_lines


def _validate_fingerprint(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise DatasetPreparationError(f"{label} fingerprint must be a SHA-256 hex digest.")
    candidate = value.removeprefix("sha256:").lower()
    if len(candidate) != _SHA256_LENGTH or any(ch not in "0123456789abcdef" for ch in candidate):
        raise DatasetPreparationError(f"{label} fingerprint must be a SHA-256 hex digest.")
    return candidate


def prepare_tokenized_jsonl(
    source: BinaryIO,
    output: BinaryIO,
    *,
    tokenizer: BoundedTokenizer,
    tokenizer_fingerprint: str,
    text_field: str = "text",
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    add_special_tokens: bool = True,
    max_bytes: int = DEFAULT_PREPARATION_MAX_BYTES,
    max_rows: int = DEFAULT_PREPARATION_MAX_ROWS,
    max_line_bytes: int = DEFAULT_PREPARATION_MAX_LINE_BYTES,
    cancel_event: Event | None = None,
) -> dict[str, Any]:
    """Tokenize a bounded JSONL stream into privacy-preserving token JSONL.

    Each non-empty source record must contain one string at ``text_field``.
    Output records contain only source row number, ``input_ids``, an all-one
    attention mask, and matching causal-LM labels. The input text and unrelated
    fields are not copied. The caller should write to a temporary file and
    atomically publish it only after this function returns successfully.
    """
    _limits(max_bytes, max_rows, max_line_bytes)
    _require_start(source, "Dataset")
    _require_start(output, "Output")
    _require_empty_output(output)
    if not isinstance(text_field, str) or not text_field.strip() or len(text_field) > 160:
        raise DatasetPreparationError("Text field must be a non-empty name of at most 160 characters.")
    if type(max_sequence_length) is not int or not 1 <= max_sequence_length <= MAX_SEQUENCE_LENGTH:
        raise DatasetPreparationError("Sequence length is outside the supported range.")
    if type(max_total_tokens) is not int or not 1 <= max_total_tokens <= MAX_TOTAL_TOKENS:
        raise DatasetPreparationError("Total token limit is outside the supported range.")
    if type(max_output_bytes) is not int or not 1 <= max_output_bytes <= MAX_OUTPUT_BYTES:
        raise DatasetPreparationError("Output byte limit is outside the supported range.")
    if type(add_special_tokens) is not bool:
        raise DatasetPreparationError("Special-token option must be a boolean.")
    tokenizer_hash = _validate_fingerprint(tokenizer_fingerprint, "Tokenizer")
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise DatasetPreparationError("Tokenizer must provide a local encode(text) method.")

    output_hash = hashlib.sha256()
    output_bytes = token_count = truncated_records = empty_records = 0
    token_lengths: list[int] = []

    def process(row: dict[str, Any], record_index: int, line_number: int) -> None:
        nonlocal output_bytes, token_count, truncated_records, empty_records
        check_scan_cancelled(cancel_event)
        text = row.get(text_field)
        if not isinstance(text, str):
            raise DatasetPreparationError(
                f"Dataset line {line_number} is missing a string in the configured text field."
            )
        if not text.strip():
            empty_records += 1
            return
        try:
            encoded = encode(text, add_special_tokens=add_special_tokens)
        except Exception as exc:
            # Do not include exception text because tokenizers can echo input text.
            raise DatasetPreparationError(
                f"Tokenizer failed on dataset line {line_number} ({type(exc).__name__})."
            ) from None
        if not isinstance(encoded, Sequence) or isinstance(encoded, (str, bytes, bytearray)):
            raise DatasetPreparationError("Tokenizer returned an invalid token sequence.")
        if any(type(token_id) is not int or token_id < 0 for token_id in encoded):
            raise DatasetPreparationError("Tokenizer returned invalid token IDs; expected non-negative integers.")
        original_length = len(encoded)
        token_ids = list(encoded[:max_sequence_length])
        if original_length > max_sequence_length:
            truncated_records += 1
        if not token_ids:
            raise DatasetPreparationError(f"Tokenizer produced no tokens for dataset line {line_number}.")
        if token_count + len(token_ids) > max_total_tokens:
            raise DatasetPreparationError("Dataset exceeds the total token limit.")
        result = {
            "source_row": record_index,
            "input_ids": token_ids,
            "attention_mask": [1] * len(token_ids),
            "labels": token_ids,
        }
        raw = (_canonical_json(result) + "\n").encode("utf-8")
        if output_bytes + len(raw) > max_output_bytes:
            raise DatasetPreparationError("Tokenized dataset exceeds the output byte limit.")
        written = output.write(raw)
        if written is not None and written != len(raw):
            raise DatasetPreparationError("Could not write a complete tokenized dataset row.")
        output_hash.update(raw)
        output_bytes += len(raw)
        token_count += len(token_ids)
        token_lengths.append(len(token_ids))

    source_hash, source_bytes, source_rows, blank_lines = _read_bounded_jsonl(
        source,
        max_bytes=max_bytes,
        max_rows=max_rows,
        max_line_bytes=max_line_bytes,
        on_line=process,
        cancel_event=cancel_event,
    )
    prepared_rows = len(token_lengths)
    if prepared_rows == 0:
        raise DatasetPreparationError("Dataset contains no non-empty training records.")
    token_lengths.sort()
    p95_index = max(0, math.ceil(0.95 * len(token_lengths)) - 1)
    return _seal_manifest({
        "schema_version": 1,
        "algorithm": "kriya-tokenized-jsonl-v1",
        "source_sha256": source_hash,
        "source_bytes": source_bytes,
        "source_rows": source_rows,
        "blank_lines": blank_lines,
        "prepared_rows": prepared_rows,
        "skipped_empty_text_rows": empty_records,
        "output_sha256": output_hash.hexdigest(),
        "output_bytes": output_bytes,
        "tokenizer_sha256": tokenizer_hash,
        "text_field": text_field,
        "add_special_tokens": add_special_tokens,
        "max_sequence_length": max_sequence_length,
        "truncated_rows": truncated_records,
        "tokens": {
            "total": token_count,
            "minimum_per_row": token_lengths[0],
            "maximum_per_row": token_lengths[-1],
            "p95_per_row": token_lengths[p95_index],
        },
        "limits": {
            "max_bytes": max_bytes,
            "max_rows": max_rows,
            "max_line_bytes": max_line_bytes,
            "max_total_tokens": max_total_tokens,
            "max_output_bytes": max_output_bytes,
        },
    })


def _ratios(value: dict[str, float] | None) -> dict[str, Decimal]:
    supplied = {"train": 0.8, "validation": 0.1, "test": 0.1} if value is None else value
    if not isinstance(supplied, dict) or set(supplied) != set(_SPLIT_NAMES):
        raise DatasetPreparationError("Split ratios must define train, validation, and test.")
    result: dict[str, Decimal] = {}
    for name in _SPLIT_NAMES:
        ratio = supplied[name]
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or (isinstance(ratio, float) and not math.isfinite(ratio))
        ):
            raise DatasetPreparationError("Split ratios must be finite numbers between zero and one.")
        decimal_ratio = Decimal(str(ratio))
        if not Decimal(0) <= decimal_ratio <= Decimal(1):
            raise DatasetPreparationError("Split ratios must be finite numbers between zero and one.")
        result[name] = decimal_ratio
    total = sum(result.values())
    if result["train"] <= 0 or abs(total - Decimal(1)) > Decimal("0.000000001"):
        raise DatasetPreparationError("Split ratios must sum to one and allocate rows to training.")
    result = {name: ratio / total for name, ratio in result.items()}
    return result


def _allocate_counts(total: int, ratios: dict[str, Decimal]) -> dict[str, int]:
    exact = {name: Decimal(total) * ratios[name] for name in _SPLIT_NAMES}
    counts = {name: int(exact[name]) for name in _SPLIT_NAMES}
    remaining = total - sum(counts.values())
    order = sorted(
        _SPLIT_NAMES,
        key=lambda name: (-(exact[name] - Decimal(counts[name])), _SPLIT_NAMES.index(name)),
    )
    for name in order[:remaining]:
        counts[name] += 1
    return counts


def _cancellable_identity_key(value: str, cancel_event: Event | None) -> str:
    check_scan_cancelled(cancel_event)
    return value


def _cancellable_stratum_key(
    item: tuple[str, list[tuple[str, list[int]]]],
    cancel_event: Event | None,
) -> str:
    check_scan_cancelled(cancel_event)
    return item[0]


def _cancellable_index_key(index: int, cancel_event: Event | None) -> int:
    check_scan_cancelled(cancel_event)
    return index


def create_jsonl_split_manifest(
    source: BinaryIO,
    *,
    seed: str | int,
    ratios: dict[str, float] | None = None,
    label_field: str | None = None,
    group_field: str | None = None,
    max_bytes: int = DEFAULT_PREPARATION_MAX_BYTES,
    max_rows: int = DEFAULT_PREPARATION_MAX_ROWS,
    max_line_bytes: int = DEFAULT_PREPARATION_MAX_LINE_BYTES,
    cancel_event: Event | None = None,
) -> dict[str, Any]:
    """Create row-index splits with deterministic stratification and leakage checks.

    Exact duplicate rows are always assigned together. When ``group_field`` is
    given, rows with the same non-null JSON value are also assigned together;
    null values are treated as unknown and do not create a shared group.
    Optional stratification requires each connected group to have one label
    value. The manifest exposes indexes and aggregate counts only, never row,
    group, or label values.
    """
    _limits(max_bytes, max_rows, max_line_bytes)
    if type(seed) not in {str, int} or len(str(seed)) > 128:
        raise DatasetPreparationError("Split seed must be a short string or integer.")
    for name, field in (("Label", label_field), ("Group", group_field)):
        if field is not None and (
            not isinstance(field, str) or not field.strip() or len(field) > 160
        ):
            raise DatasetPreparationError(f"{name} field must be a non-empty name of at most 160 characters.")
    split_ratios = _ratios(ratios)
    row_hashes: list[str] = []
    group_hashes: list[str | None] = []
    label_hashes: list[str | None] = []

    def collect(row: dict[str, Any], record_index: int, line_number: int) -> None:
        try:
            row_hash = hashlib.sha256(_canonical_json(row).encode("utf-8")).hexdigest()
            if group_field is not None:
                if group_field not in row:
                    raise DatasetPreparationError(
                        f"Dataset line {line_number} is missing the configured group field."
                    )
                group_value = row[group_field]
                group_hash = (
                    hashlib.sha256(_canonical_json(group_value).encode("utf-8")).hexdigest()
                    if group_value is not None else None
                )
            else:
                group_hash = None
            if label_field is not None:
                if label_field not in row:
                    raise DatasetPreparationError(
                        f"Dataset line {line_number} is missing the configured label field."
                    )
                label_hash = hashlib.sha256(_canonical_json(row[label_field]).encode("utf-8")).hexdigest()
            else:
                label_hash = None
        except (TypeError, ValueError):
            raise DatasetPreparationError(f"Dataset line {line_number} contains unsupported JSON values.") from None
        row_hashes.append(row_hash)
        group_hashes.append(group_hash)
        label_hashes.append(label_hash)

    source_hash, source_bytes, rows, blank_lines = _read_bounded_jsonl(
        source,
        max_bytes=max_bytes,
        max_rows=max_rows,
        max_line_bytes=max_line_bytes,
        on_line=collect,
        cancel_event=cancel_event,
    )
    if rows == 0:
        raise DatasetPreparationError("Dataset contains no records to split.")

    parent = list(range(rows))

    def find(index: int) -> int:
        while parent[index] != index:
            check_scan_cancelled(cancel_event)
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    first_by_row: dict[str, int] = {}
    first_by_group: dict[str, int] = {}
    for index, row_hash in enumerate(row_hashes):
        check_scan_cancelled(cancel_event)
        previous = first_by_row.setdefault(row_hash, index)
        union(index, previous)
        group_hash = group_hashes[index]
        if group_hash is not None:
            previous_group = first_by_group.setdefault(group_hash, index)
            union(index, previous_group)

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(rows):
        check_scan_cancelled(cancel_event)
        components[find(index)].append(index)

    strata: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    for members in components.values():
        check_scan_cancelled(cancel_event)
        labels: set[str | None] = set()
        identities: list[str] = []
        explicit_groups: set[str] = set()
        for index in members:
            check_scan_cancelled(cancel_event)
            labels.add(label_hashes[index])
            identities.append(row_hashes[index])
            if group_hashes[index] is not None:
                explicit_groups.add(group_hashes[index])
        if label_field is not None and len(labels) != 1:
            raise DatasetPreparationError(
                "Rows in one leakage-prevention group have different labels; choose a compatible group field."
            )
        label = next(iter(labels)) if label_field is not None else "unstratified"
        identities.sort(key=lambda value: _cancellable_identity_key(value, cancel_event))
        group_identity = hashlib.sha256("\n".join(identities).encode("ascii")).hexdigest()
        if group_field is not None:
            explicit = sorted(
                explicit_groups,
                key=lambda value: _cancellable_identity_key(value, cancel_event),
            )
            group_identity = hashlib.sha256((group_identity + "\n" + "\n".join(explicit)).encode("ascii")).hexdigest()
        strata[label].append((group_identity, members))

    assigned: dict[str, list[int]] = {name: [] for name in _SPLIT_NAMES}
    for label, groups in sorted(
        strata.items(),
        key=lambda item: _cancellable_stratum_key(item, cancel_event),
    ):
        check_scan_cancelled(cancel_event)

        def order_key(item: tuple[str, list[int]]) -> str:
            check_scan_cancelled(cancel_event)
            return hashlib.sha256(f"{seed}\0{label}\0{item[0]}".encode("utf-8")).hexdigest()

        ordered = sorted(
            groups,
            key=order_key,
        )
        quotas = _allocate_counts(len(ordered), split_ratios)
        cursor = 0
        for name in _SPLIT_NAMES:
            selected = ordered[cursor : cursor + quotas[name]]
            for _, members in selected:
                check_scan_cancelled(cancel_event)
                assigned[name].extend(members)
            cursor += quotas[name]

    for indexes in assigned.values():
        check_scan_cancelled(cancel_event)
        indexes.sort(key=lambda index: _cancellable_index_key(index, cancel_event))
    assignment_sets: dict[str, set[int]] = {}
    for name, indexes in assigned.items():
        check_scan_cancelled(cancel_event)
        assignment_sets[name] = set(indexes)
    if sum(len(indexes) for indexes in assigned.values()) != rows:
        raise DatasetPreparationError("Split allocation did not include every dataset row.")
    for left_index, left_name in enumerate(_SPLIT_NAMES):
        check_scan_cancelled(cancel_event)
        for right_name in _SPLIT_NAMES[left_index + 1 :]:
            check_scan_cancelled(cancel_event)
            if assignment_sets[left_name] & assignment_sets[right_name]:
                raise DatasetPreparationError("Split allocation contains overlapping rows.")
    row_split: dict[int, str] = {}
    for name, indexes in assigned.items():
        for index in indexes:
            check_scan_cancelled(cancel_event)
            row_split[index] = name
    cross_split_groups = 0
    for members in components.values():
        check_scan_cancelled(cancel_event)
        assigned_names: set[str] = set()
        for index in members:
            check_scan_cancelled(cancel_event)
            assigned_names.add(row_split[index])
        if len(assigned_names) != 1:
            cross_split_groups += 1
    if cross_split_groups:
        raise DatasetPreparationError("Leakage-prevention group was split across dataset partitions.")

    return _seal_manifest({
        "schema_version": 1,
        "algorithm": "kriya-deterministic-split-v1",
        "seed": str(seed),
        "source_sha256": source_hash,
        "source_bytes": source_bytes,
        "row_count": rows,
        "blank_lines": blank_lines,
        "group_count": len(components),
        "strata_count": len(strata),
        "ratios": {name: float(split_ratios[name]) for name in _SPLIT_NAMES},
        "splits": {
            name: {"row_indices": assigned[name], "row_count": len(assigned[name])}
            for name in _SPLIT_NAMES
        },
        "leakage_checks": {
            "exact_duplicate_rows_kept_together": True,
            "explicit_group_field_used": group_field is not None,
            "group_field_sha256": hashlib.sha256(group_field.encode("utf-8")).hexdigest() if group_field else None,
            "label_field_used": label_field is not None,
            "label_field_sha256": hashlib.sha256(label_field.encode("utf-8")).hexdigest() if label_field else None,
            "cross_split_group_count": cross_split_groups,
        },
        "limits": {
            "max_bytes": max_bytes,
            "max_rows": max_rows,
            "max_line_bytes": max_line_bytes,
        },
    })
