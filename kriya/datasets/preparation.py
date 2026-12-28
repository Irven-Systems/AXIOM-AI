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
import re
import tempfile
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, Iterator, Protocol, Sequence
from threading import Event

from kriya.datasets.progress import check_scan_cancelled
from kriya.path_safety import open_regular_file, resolve_workspace_output_path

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
_MAX_ARTIFACT_MANIFEST_BYTES = 32 * 1024 * 1024
_DEFAULT_MAX_TOKENIZED_BATCH_ROWS = 256
_MAX_TOKENIZED_BATCH_ROWS = 4096
NEAR_DUPLICATE_SHINGLE_WORDS = 3
NEAR_DUPLICATE_MIN_UNIQUE_SHINGLES = 5
NEAR_DUPLICATE_MIN_JACCARD_NUMERATOR = 4
NEAR_DUPLICATE_MIN_JACCARD_DENOMINATOR = 5
MAX_NEAR_DUPLICATE_TEXT_CHARS_PER_ROW = 65_536
MAX_NEAR_DUPLICATE_SHINGLES_PER_ROW = 8192
MAX_NEAR_DUPLICATE_TOTAL_SHINGLES = 1_000_000
MAX_NEAR_DUPLICATE_CANDIDATE_PAIRS = 10_000_000
MAX_NEAR_DUPLICATE_SHINGLE_COMPARISONS = 50_000_000


class DatasetPreparationError(ValueError):
    """A dataset failed validation or exceeded a preparation resource bound."""


@dataclass(frozen=True, slots=True)
class DatasetArtifacts:
    """Published local split files and their persistent integrity manifest.

    ``split_paths`` and ``manifest_path`` are resolved local paths. The
    manifest itself stores workspace-relative paths so it remains portable
    when a workspace is moved as a unit.
    """

    split_paths: dict[str, Path]
    manifest_path: Path
    manifest_sha256: str
    source_fingerprint: str
    counts: dict[str, int]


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


def _stream_snapshot(stream: BinaryIO) -> tuple[int, int, int, int] | None:
    try:
        info = os.fstat(stream.fileno())
    except (AttributeError, OSError, ValueError):
        return None
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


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


def _near_duplicate_signature(
    text: str,
    *,
    cancel_event: Event | None,
) -> tuple[str | None, frozenset[int] | None, int]:
    """Return a normalized-text digest, optional unique shingles, and count.

    Unicode NFKC, case folding, and Unicode word extraction make punctuation,
    capitalization, and spacing differences irrelevant. Very short texts are
    eligible only for normalized exact matching; they do not have enough
    lexical evidence for a useful similarity estimate.
    """
    if len(text) > MAX_NEAR_DUPLICATE_TEXT_CHARS_PER_ROW:
        raise DatasetPreparationError("Near-duplicate text exceeds the per-record character limit.")
    normalized = unicodedata.normalize("NFKC", text).casefold()
    if len(normalized) > MAX_NEAR_DUPLICATE_TEXT_CHARS_PER_ROW:
        raise DatasetPreparationError("Normalized near-duplicate text exceeds the per-record character limit.")
    words = re.findall(r"\w+", normalized, flags=re.UNICODE)
    if not words:
        return None, None, 0
    text_digest = hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()
    shingle_count = max(0, len(words) - NEAR_DUPLICATE_SHINGLE_WORDS + 1)
    if shingle_count > MAX_NEAR_DUPLICATE_SHINGLES_PER_ROW:
        raise DatasetPreparationError("Near-duplicate text exceeds the per-record shingle limit.")

    shingles: set[int] = set()
    for start in range(shingle_count):
        check_scan_cancelled(cancel_event)
        shingle = "\x1f".join(words[start : start + NEAR_DUPLICATE_SHINGLE_WORDS])
        fingerprint = int.from_bytes(
            hashlib.blake2b(shingle.encode("utf-8"), digest_size=8, person=b"KriyaShg").digest(),
            "big",
        )
        shingles.add(fingerprint)
        if len(shingles) > MAX_NEAR_DUPLICATE_SHINGLES_PER_ROW:
            raise DatasetPreparationError("Near-duplicate text exceeds the per-record shingle limit.")
    if len(shingles) < NEAR_DUPLICATE_MIN_UNIQUE_SHINGLES:
        return text_digest, None, shingle_count
    return text_digest, frozenset(shingles), shingle_count


def create_jsonl_split_manifest(
    source: BinaryIO,
    *,
    seed: str | int,
    ratios: dict[str, float] | None = None,
    label_field: str | None = None,
    group_field: str | None = None,
    text_field: str | None = None,
    max_bytes: int = DEFAULT_PREPARATION_MAX_BYTES,
    max_rows: int = DEFAULT_PREPARATION_MAX_ROWS,
    max_line_bytes: int = DEFAULT_PREPARATION_MAX_LINE_BYTES,
    cancel_event: Event | None = None,
) -> dict[str, Any]:
    """Create row-index splits with deterministic stratification and leakage checks.

    Exact duplicate rows are always assigned together. When ``group_field`` is
    given, rows with the same non-null JSON value are also assigned together;
    null values are treated as unknown and do not create a shared group.
    Setting ``text_field`` opts into near-duplicate grouping: text is normalized
    with Unicode NFKC, case folding, and word extraction, then represented by
    unique 3-word shingles. Rows are grouped when their exact shingle-set
    Jaccard similarity is at least 0.8. Non-empty text with fewer than 5 unique
    shingles is grouped only when its normalized text matches exactly; text
    with no word tokens is skipped. The inverted
    shingle index is complete for this threshold because a qualifying pair
    must share at least one shingle. Work is capped at 10,000,000 candidate
    pairs and 50,000,000 shared-shingle comparisons, with 65,536 characters
    and 8,192 shingle windows per record and 1,000,000 windows per dataset.
    Exceeding a cap fails closed.

    This threshold can miss edited or reordered near duplicates whose shingle
    Jaccard similarity is below 0.8. Boilerplate can cause unrelated records to
    group when they share enough distinct shingles; connected groups are
    transitive. Short texts are restricted to normalized exact matches to
    reduce accidental grouping. Optional stratification requires each connected
    group to have one label value. The manifest exposes indexes and aggregate
    counts only, never row, group, label, or text values.
    """
    _limits(max_bytes, max_rows, max_line_bytes)
    if type(seed) not in {str, int} or len(str(seed)) > 128:
        raise DatasetPreparationError("Split seed must be a short string or integer.")
    for name, field in (("Label", label_field), ("Group", group_field), ("Text", text_field)):
        if field is not None and (
            not isinstance(field, str) or not field.strip() or len(field) > 160
        ):
            raise DatasetPreparationError(f"{name} field must be a non-empty name of at most 160 characters.")
    split_ratios = _ratios(ratios)
    row_hashes: list[str] = []
    group_hashes: list[str | None] = []
    label_hashes: list[str | None] = []
    normalized_text_hashes: list[str | None] = []
    near_duplicate_shingles: list[frozenset[int] | None] = []
    total_near_duplicate_shingles = 0

    def collect(row: dict[str, Any], record_index: int, line_number: int) -> None:
        nonlocal total_near_duplicate_shingles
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
            if text_field is not None:
                if text_field not in row or not isinstance(row[text_field], str):
                    raise DatasetPreparationError(
                        f"Dataset line {line_number} is missing a string in the configured text field."
                    )
                normalized_text_hash, row_shingles, shingle_count = _near_duplicate_signature(
                    row[text_field],
                    cancel_event=cancel_event,
                )
                total_near_duplicate_shingles += shingle_count
                if total_near_duplicate_shingles > MAX_NEAR_DUPLICATE_TOTAL_SHINGLES:
                    raise DatasetPreparationError("Dataset exceeds the total near-duplicate shingle limit.")
            else:
                normalized_text_hash = None
                row_shingles = None
        except DatasetPreparationError:
            raise
        except (TypeError, ValueError):
            raise DatasetPreparationError(f"Dataset line {line_number} contains unsupported JSON values.") from None
        row_hashes.append(row_hash)
        group_hashes.append(group_hash)
        label_hashes.append(label_hash)
        normalized_text_hashes.append(normalized_text_hash)
        near_duplicate_shingles.append(row_shingles)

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
    first_by_normalized_text: dict[str, int] = {}
    for index, row_hash in enumerate(row_hashes):
        check_scan_cancelled(cancel_event)
        previous = first_by_row.setdefault(row_hash, index)
        union(index, previous)
        group_hash = group_hashes[index]
        if group_hash is not None:
            previous_group = first_by_group.setdefault(group_hash, index)
            union(index, previous_group)

    near_duplicate_candidate_pairs = 0
    near_duplicate_shingle_comparisons = 0
    if text_field is not None:
        shingle_index: dict[int, list[int]] = defaultdict(list)

        for index, (text_hash, row_shingles) in enumerate(
            zip(normalized_text_hashes, near_duplicate_shingles, strict=True)
        ):
            check_scan_cancelled(cancel_event)
            if text_hash is not None:
                previous_text = first_by_normalized_text.setdefault(text_hash, index)
                union(index, previous_text)
                if previous_text != index:
                    continue
            if row_shingles is None:
                continue

            shared_shingles_by_candidate: dict[int, int] = defaultdict(int)
            for shingle in sorted(row_shingles):
                check_scan_cancelled(cancel_event)
                for candidate in shingle_index.get(shingle, ()):
                    near_duplicate_shingle_comparisons += 1
                    if near_duplicate_shingle_comparisons > MAX_NEAR_DUPLICATE_SHINGLE_COMPARISONS:
                        raise DatasetPreparationError("Near-duplicate shingle comparison limit exceeded.")
                    shared_shingles_by_candidate[candidate] += 1
            near_duplicate_candidate_pairs += len(shared_shingles_by_candidate)
            if near_duplicate_candidate_pairs > MAX_NEAR_DUPLICATE_CANDIDATE_PAIRS:
                raise DatasetPreparationError("Near-duplicate candidate comparison limit exceeded.")
            for candidate, shared_count in sorted(shared_shingles_by_candidate.items()):
                check_scan_cancelled(cancel_event)
                other_shingles = near_duplicate_shingles[candidate]
                if other_shingles is None:
                    continue
                union_count = len(row_shingles) + len(other_shingles) - shared_count
                if (
                    shared_count * NEAR_DUPLICATE_MIN_JACCARD_DENOMINATOR
                    >= union_count * NEAR_DUPLICATE_MIN_JACCARD_NUMERATOR
                ):
                    union(index, candidate)
            for shingle in row_shingles:
                shingle_index[shingle].append(index)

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

    leakage_checks: dict[str, Any] = {
        "exact_duplicate_rows_kept_together": True,
        "explicit_group_field_used": group_field is not None,
        "group_field_sha256": hashlib.sha256(group_field.encode("utf-8")).hexdigest() if group_field else None,
        "label_field_used": label_field is not None,
        "label_field_sha256": hashlib.sha256(label_field.encode("utf-8")).hexdigest() if label_field else None,
        "cross_split_group_count": cross_split_groups,
    }
    if text_field is not None:
        leakage_checks.update({
            "near_duplicate_text_field_used": True,
            "near_duplicate_text_field_sha256": hashlib.sha256(text_field.encode("utf-8")).hexdigest(),
            "near_duplicate_method": "normalized-word-3-shingle-jaccard-v1",
            "near_duplicate_jaccard_threshold": 0.8,
            "near_duplicate_min_unique_shingles": NEAR_DUPLICATE_MIN_UNIQUE_SHINGLES,
            "near_duplicate_candidate_pairs_compared": near_duplicate_candidate_pairs,
            "near_duplicate_shingle_comparisons": near_duplicate_shingle_comparisons,
        })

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
        "leakage_checks": leakage_checks,
        "limits": {
            "max_bytes": max_bytes,
            "max_rows": max_rows,
            "max_line_bytes": max_line_bytes,
        },
    })


def _resolve_artifact_paths(
    workspace_root: Path,
    relative_paths: dict[str, str],
    *,
    require_new: bool,
) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    try:
        root = Path(workspace_root)
        if not root.is_dir():
            raise DatasetPreparationError("Workspace root must be an existing directory.")
        for label, relative_path in relative_paths.items():
            path, available = resolve_workspace_output_path(
                relative_path,
                root,
                allow_existing_output=True,
                return_availability=True,
            )
            if require_new and not available:
                raise DatasetPreparationError("Dataset artifact output paths must be new files.")
            resolved[label] = path
    except DatasetPreparationError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise DatasetPreparationError("Dataset artifact paths must be safe workspace-relative files.") from exc
    return resolved


def _new_staged_file(destination: Path) -> tuple[Path, BinaryIO]:
    try:
        descriptor, raw_path = tempfile.mkstemp(
            prefix=".kriya-dataset-",
            suffix=".tmp",
            dir=destination.parent,
        )
        return Path(raw_path), os.fdopen(descriptor, "wb")
    except OSError as exc:
        raise DatasetPreparationError("Could not create a safe dataset artifact staging file.") from exc


def _write_all(stream: BinaryIO, raw: bytes) -> None:
    written = stream.write(raw)
    if written is not None and written != len(raw):
        raise DatasetPreparationError("Could not write a complete dataset artifact row.")


def _publish_no_replace(staged: Path, destination: Path) -> None:
    try:
        os.link(staged, destination, follow_symlinks=False)
    except FileExistsError:
        raise DatasetPreparationError("Dataset artifact output path already exists.") from None
    except OSError as exc:
        raise DatasetPreparationError("Dataset artifact could not be published safely.") from exc


def _remove_published_if_still_staged(staged: Path, destination: Path) -> None:
    """Remove a partial publication only when it still names our staged inode."""
    try:
        staged_info = os.stat(staged, follow_symlinks=False)
        destination_info = os.stat(destination, follow_symlinks=False)
        if (staged_info.st_dev, staged_info.st_ino) == (destination_info.st_dev, destination_info.st_ino):
            os.unlink(destination)
    except OSError:
        pass


def materialize_jsonl_splits(
    source: BinaryIO,
    *,
    workspace_root: Path,
    output_paths: dict[str, str],
    manifest_path: str,
    seed: str | int,
    ratios: dict[str, float] | None = None,
    label_field: str | None = None,
    group_field: str | None = None,
    text_field: str | None = None,
    max_bytes: int = DEFAULT_PREPARATION_MAX_BYTES,
    max_rows: int = DEFAULT_PREPARATION_MAX_ROWS,
    max_line_bytes: int = DEFAULT_PREPARATION_MAX_LINE_BYTES,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    cancel_event: Event | None = None,
) -> DatasetArtifacts:
    """Materialize deterministic split JSONL files and a checksummed manifest.

    All destinations must be new workspace-relative files with existing parent
    directories. Rows are canonicalized as JSON and emitted in source order.
    Split files are staged in their destination directories, published without
    replacement, then committed by publishing the manifest last. A reader can
    treat the manifest as the all-artifacts-ready marker.
    """
    _limits(max_bytes, max_rows, max_line_bytes)
    if type(max_output_bytes) is not int or not 1 <= max_output_bytes <= MAX_OUTPUT_BYTES:
        raise DatasetPreparationError("Split output byte limit is outside the supported range.")
    if not isinstance(output_paths, dict) or set(output_paths) != set(_SPLIT_NAMES):
        raise DatasetPreparationError("Output paths must define train, validation, and test.")
    if any(not isinstance(value, str) or not value.lower().endswith(".jsonl") for value in output_paths.values()):
        raise DatasetPreparationError("Split output paths must be workspace-relative JSONL files.")
    if not isinstance(manifest_path, str) or not manifest_path.lower().endswith(".json"):
        raise DatasetPreparationError("Manifest path must be a workspace-relative JSON file.")

    relative_paths = {name: output_paths[name] for name in _SPLIT_NAMES}
    relative_paths["manifest"] = manifest_path
    if len(set(relative_paths.values())) != len(relative_paths):
        raise DatasetPreparationError("Dataset artifact paths must be distinct.")
    destinations = _resolve_artifact_paths(workspace_root, relative_paths, require_new=True)

    try:
        if not source.seekable():
            raise DatasetPreparationError("Dataset source must be seekable for two-pass split materialization.")
    except (AttributeError, OSError, ValueError) as exc:
        raise DatasetPreparationError("Dataset source must be seekable for split materialization.") from exc

    split_manifest = create_jsonl_split_manifest(
        source,
        seed=seed,
        ratios=ratios,
        label_field=label_field,
        group_field=group_field,
        text_field=text_field,
        max_bytes=max_bytes,
        max_rows=max_rows,
        max_line_bytes=max_line_bytes,
        cancel_event=cancel_event,
    )
    try:
        source.seek(0)
    except (AttributeError, OSError, ValueError) as exc:
        raise DatasetPreparationError("Dataset source could not be rewound for split materialization.") from exc

    staged: dict[str, Path] = {}
    streams: dict[str, BinaryIO] = {}
    output_digests = {name: hashlib.sha256() for name in _SPLIT_NAMES}
    output_sizes = {name: 0 for name in _SPLIT_NAMES}
    published: list[str] = []
    output_rows = {name: 0 for name in _SPLIT_NAMES}
    total_output_bytes = 0
    try:
        for name in _SPLIT_NAMES:
            staged[name], streams[name] = _new_staged_file(destinations[name])

        split_indexes = {
            name: split_manifest["splits"][name]["row_indices"]
            for name in _SPLIT_NAMES
        }
        index_cursors = {name: 0 for name in _SPLIT_NAMES}

        def copy_row(row: dict[str, Any], record_index: int, line_number: int) -> None:
            nonlocal total_output_bytes
            check_scan_cancelled(cancel_event)
            selected_name: str | None = None
            for name in _SPLIT_NAMES:
                cursor = index_cursors[name]
                indexes = split_indexes[name]
                if cursor < len(indexes) and indexes[cursor] == record_index:
                    if selected_name is not None:
                        raise DatasetPreparationError("Split allocation contains overlapping rows.")
                    selected_name = name
                    index_cursors[name] = cursor + 1
            if selected_name is None:
                raise DatasetPreparationError("Split allocation did not include every dataset row.")
            raw = (_canonical_json(row) + "\n").encode("utf-8")
            if total_output_bytes + len(raw) > max_output_bytes:
                raise DatasetPreparationError("Split datasets exceed the output byte limit.")
            _write_all(streams[selected_name], raw)
            output_digests[selected_name].update(raw)
            output_sizes[selected_name] += len(raw)
            output_rows[selected_name] += 1
            total_output_bytes += len(raw)

        source_hash, source_bytes, source_rows, _ = _read_bounded_jsonl(
            source,
            max_bytes=max_bytes,
            max_rows=max_rows,
            max_line_bytes=max_line_bytes,
            on_line=copy_row,
            cancel_event=cancel_event,
        )
        if (
            source_hash != split_manifest["source_sha256"]
            or source_bytes != split_manifest["source_bytes"]
            or source_rows != split_manifest["row_count"]
        ):
            raise DatasetPreparationError("Dataset changed between split planning and materialization.")
        if any(index_cursors[name] != len(split_indexes[name]) for name in _SPLIT_NAMES):
            raise DatasetPreparationError("Split allocation did not include every dataset row.")

        for name in _SPLIT_NAMES:
            streams[name].flush()
            os.fsync(streams[name].fileno())
            streams[name].close()

        artifact_manifest = _seal_manifest({
            "schema_version": 1,
            "algorithm": "kriya-jsonl-artifacts-v1",
            "source_sha256": split_manifest["source_sha256"],
            "source_bytes": split_manifest["source_bytes"],
            "source_row_count": split_manifest["row_count"],
            "seed": split_manifest["seed"],
            "ratios": split_manifest["ratios"],
            "split_plan_sha256": split_manifest["manifest_sha256"],
            "splits": {
                name: {
                    "path": relative_paths[name],
                    "row_count": output_rows[name],
                    "sha256": output_digests[name].hexdigest(),
                    "bytes": output_sizes[name],
                }
                for name in _SPLIT_NAMES
            },
            "leakage_checks": split_manifest["leakage_checks"],
            "limits": {
                "max_bytes": max_bytes,
                "max_rows": max_rows,
                "max_line_bytes": max_line_bytes,
                "max_output_bytes": max_output_bytes,
            },
        })
        manifest_raw = (_canonical_json(artifact_manifest) + "\n").encode("utf-8")
        if len(manifest_raw) > _MAX_ARTIFACT_MANIFEST_BYTES:
            raise DatasetPreparationError("Dataset artifact manifest exceeds the supported size limit.")
        staged["manifest"], manifest_stream = _new_staged_file(destinations["manifest"])
        with manifest_stream:
            _write_all(manifest_stream, manifest_raw)
            manifest_stream.flush()
            os.fsync(manifest_stream.fileno())

        for name in _SPLIT_NAMES:
            check_scan_cancelled(cancel_event)
            _publish_no_replace(staged[name], destinations[name])
            published.append(name)
        # The manifest is the commit marker and is deliberately published last.
        check_scan_cancelled(cancel_event)
        _publish_no_replace(staged["manifest"], destinations["manifest"])
        published.append("manifest")
    except Exception:
        for stream in streams.values():
            if not stream.closed:
                try:
                    stream.close()
                except OSError:
                    pass
        for name in reversed(published):
            _remove_published_if_still_staged(staged[name], destinations[name])
        for path in staged.values():
            try:
                path.unlink()
            except OSError:
                pass
        raise

    for path in staged.values():
        try:
            path.unlink()
        except OSError:
            pass

    return DatasetArtifacts(
        split_paths={name: destinations[name] for name in _SPLIT_NAMES},
        manifest_path=destinations["manifest"],
        manifest_sha256=artifact_manifest["manifest_sha256"],
        source_fingerprint=artifact_manifest["source_sha256"],
        counts={name: output_rows[name] for name in _SPLIT_NAMES},
    )


def _hash_local_file(path: Path, *, max_bytes: int) -> tuple[str, int, tuple[int, int] | None]:
    try:
        with open_regular_file(path) as stream:
            initial = _stream_snapshot(stream)
            if initial is not None and initial[2] > max_bytes:
                raise DatasetPreparationError("Dataset artifact exceeds the byte limit.")
            digest = hashlib.sha256()
            total = 0
            while True:
                chunk = stream.read(min(64 * 1024, max_bytes - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise DatasetPreparationError("Dataset artifact exceeds the byte limit.")
                digest.update(chunk)
            final = _stream_snapshot(stream)
            if initial is not None and final is not None and initial != final:
                raise DatasetPreparationError("Dataset artifact changed while being verified.")
            if initial is not None and total != initial[2]:
                raise DatasetPreparationError("Dataset artifact changed while being verified.")
            return digest.hexdigest(), total, initial
    except DatasetPreparationError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise DatasetPreparationError("Dataset artifact could not be read safely.") from exc


def _read_artifact_manifest(path: Path) -> dict[str, Any]:
    try:
        with open_regular_file(path) as stream:
            raw = stream.read(_MAX_ARTIFACT_MANIFEST_BYTES + 1)
            if len(raw) > _MAX_ARTIFACT_MANIFEST_BYTES:
                raise DatasetPreparationError("Dataset artifact manifest exceeds the supported size limit.")
            value = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except DatasetPreparationError:
        raise
    except (OSError, RuntimeError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise DatasetPreparationError("Dataset artifact manifest could not be read safely.") from exc
    if not isinstance(value, dict) or not verify_preparation_manifest(value):
        raise DatasetPreparationError("Dataset artifact manifest checksum is invalid.")
    if value.get("schema_version") != 1 or value.get("algorithm") != "kriya-jsonl-artifacts-v1":
        raise DatasetPreparationError("Dataset artifact manifest schema is unsupported.")
    return value


def _artifact_result_from_manifest(
    manifest: dict[str, Any],
    *,
    workspace_root: Path,
    manifest_path: str,
) -> DatasetArtifacts:
    try:
        source_fingerprint = _validate_fingerprint(manifest.get("source_sha256"), "Source")
        if type(manifest.get("source_bytes")) is not int or manifest["source_bytes"] < 0:
            raise DatasetPreparationError("Dataset artifact manifest has an invalid source size.")
        source_row_count = manifest.get("source_row_count")
        if type(source_row_count) is not int or source_row_count < 1:
            raise DatasetPreparationError("Dataset artifact manifest has an invalid source row count.")
        ratios = manifest.get("ratios")
        _ratios(ratios)
        if not isinstance(manifest.get("seed"), str):
            raise DatasetPreparationError("Dataset artifact manifest has an invalid split seed.")
        if not _validate_fingerprint(manifest.get("split_plan_sha256"), "Split plan"):
            raise DatasetPreparationError("Dataset artifact manifest has an invalid split-plan digest.")
        split_details = manifest.get("splits")
        if not isinstance(split_details, dict) or set(split_details) != set(_SPLIT_NAMES):
            raise DatasetPreparationError("Dataset artifact manifest does not define all dataset splits.")
        relative_paths: dict[str, str] = {"manifest": manifest_path}
        counts: dict[str, int] = {}
        for name in _SPLIT_NAMES:
            details = split_details[name]
            if not isinstance(details, dict):
                raise DatasetPreparationError("Dataset artifact manifest contains an invalid split entry.")
            relative_path = details.get("path")
            if not isinstance(relative_path, str) or not relative_path.lower().endswith(".jsonl"):
                raise DatasetPreparationError("Dataset artifact manifest contains an invalid split path.")
            row_count = details.get("row_count")
            byte_count = details.get("bytes")
            if type(row_count) is not int or row_count < 0 or type(byte_count) is not int or byte_count < 0:
                raise DatasetPreparationError("Dataset artifact manifest contains invalid split counts.")
            _validate_fingerprint(details.get("sha256"), f"{name.title()} split")
            relative_paths[name] = relative_path
            counts[name] = row_count
        if sum(counts.values()) != source_row_count:
            raise DatasetPreparationError("Dataset artifact split counts do not match the source row count.")
        if len(set(relative_paths.values())) != len(relative_paths):
            raise DatasetPreparationError("Dataset artifact paths must be distinct.")
        paths = _resolve_artifact_paths(workspace_root, relative_paths, require_new=False)
    except DatasetPreparationError:
        raise
    except (TypeError, ValueError, KeyError) as exc:
        raise DatasetPreparationError("Dataset artifact manifest is invalid.") from exc
    return DatasetArtifacts(
        split_paths={name: paths[name] for name in _SPLIT_NAMES},
        manifest_path=paths["manifest"],
        manifest_sha256=manifest["manifest_sha256"],
        source_fingerprint=source_fingerprint,
        counts=counts,
    )


def verify_dataset_artifacts(
    artifacts: DatasetArtifacts,
    *,
    workspace_root: Path,
    source_path: str | None = None,
) -> bool:
    """Recheck the persisted manifest and every split fingerprint before use.

    When ``source_path`` is provided, its bytes are also hashed against the
    source fingerprint recorded during split creation.
    """
    try:
        if not isinstance(artifacts, DatasetArtifacts):
            return False
        root = Path(workspace_root).resolve(strict=True)
        manifest_relative = artifacts.manifest_path.relative_to(root).as_posix()
        manifest_path = _resolve_artifact_paths(
            workspace_root,
            {"manifest": manifest_relative},
            require_new=False,
        )["manifest"]
        manifest = _read_artifact_manifest(manifest_path)
        expected = _artifact_result_from_manifest(
            manifest,
            workspace_root=workspace_root,
            manifest_path=manifest_relative,
        )
        if (
            artifacts.manifest_sha256 != expected.manifest_sha256
            or artifacts.source_fingerprint != expected.source_fingerprint
            or artifacts.counts != expected.counts
            or artifacts.split_paths != expected.split_paths
        ):
            return False
        limits = manifest.get("limits")
        if not isinstance(limits, dict):
            return False
        max_bytes = limits.get("max_bytes")
        max_output_bytes = limits.get("max_output_bytes")
        if (
            type(max_bytes) is not int
            or not 1 <= max_bytes <= MAX_PREPARATION_MAX_BYTES
            or type(max_output_bytes) is not int
            or not 1 <= max_output_bytes <= MAX_OUTPUT_BYTES
        ):
            return False
        for name in _SPLIT_NAMES:
            details = manifest["splits"][name]
            actual_hash, actual_bytes, _ = _hash_local_file(
                expected.split_paths[name],
                max_bytes=max_output_bytes,
            )
            if actual_hash != details["sha256"] or actual_bytes != details["bytes"]:
                return False
        if sum(manifest["splits"][name]["bytes"] for name in _SPLIT_NAMES) > max_output_bytes:
            return False
        if source_path is not None:
            source_file = _resolve_artifact_paths(
                workspace_root,
                {"source": source_path},
                require_new=False,
            )["source"]
            actual_hash, actual_bytes, _ = _hash_local_file(source_file, max_bytes=max_bytes)
            if actual_hash != expected.source_fingerprint or actual_bytes != manifest["source_bytes"]:
                return False
        return True
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError, DatasetPreparationError):
        return False


def load_dataset_artifacts(
    *,
    workspace_root: Path,
    manifest_path: str,
    source_path: str | None = None,
) -> DatasetArtifacts:
    """Load and fully verify a persistent dataset artifact bundle."""
    path = _resolve_artifact_paths(
        workspace_root,
        {"manifest": manifest_path},
        require_new=False,
    )["manifest"]
    manifest = _read_artifact_manifest(path)
    artifacts = _artifact_result_from_manifest(
        manifest,
        workspace_root=workspace_root,
        manifest_path=manifest_path,
    )
    if not verify_dataset_artifacts(
        artifacts,
        workspace_root=workspace_root,
        source_path=source_path,
    ):
        raise DatasetPreparationError("Dataset artifact fingerprints do not match their manifest.")
    return artifacts


def _validate_tokenized_row(row: Any, *, max_sequence_length: int) -> dict[str, Any]:
    if not isinstance(row, dict) or set(row) != {"source_row", "input_ids", "attention_mask", "labels"}:
        raise DatasetPreparationError("Tokenized dataset row has an invalid schema.")
    source_row = row["source_row"]
    input_ids = row["input_ids"]
    attention_mask = row["attention_mask"]
    labels = row["labels"]
    if type(source_row) is not int or source_row < 0:
        raise DatasetPreparationError("Tokenized dataset row has an invalid source row index.")
    if (
        not isinstance(input_ids, list)
        or not input_ids
        or len(input_ids) > max_sequence_length
        or any(type(token) is not int or token < 0 for token in input_ids)
    ):
        raise DatasetPreparationError("Tokenized dataset row has invalid input token IDs.")
    if (
        not isinstance(attention_mask, list)
        or len(attention_mask) != len(input_ids)
        or any(type(value) is not int or value != 1 for value in attention_mask)
    ):
        raise DatasetPreparationError("Tokenized dataset row has an invalid attention mask.")
    if (
        not isinstance(labels, list)
        or len(labels) != len(input_ids)
        or any(type(value) is not int or value < 0 for value in labels)
        or labels != input_ids
    ):
        raise DatasetPreparationError("Tokenized dataset row has invalid causal-LM labels.")
    return row


def iter_tokenized_jsonl(
    path: Path,
    *,
    expected_sha256: str,
    max_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    max_rows: int = DEFAULT_PREPARATION_MAX_ROWS,
    max_line_bytes: int = DEFAULT_PREPARATION_MAX_LINE_BYTES,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    cancel_event: Event | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield validated token rows only after verifying the file fingerprint.

    The file is hashed before the first row is yielded, then checked again
    while it is consumed so a changed artifact fails closed.
    """
    if (
        type(max_bytes) is not int
        or not 1 <= max_bytes <= MAX_OUTPUT_BYTES
        or type(max_rows) is not int
        or not 1 <= max_rows <= MAX_PREPARATION_MAX_ROWS
        or type(max_line_bytes) is not int
        or not 1 <= max_line_bytes <= MAX_PREPARATION_MAX_LINE_BYTES
        or max_line_bytes > max_bytes
    ):
        raise DatasetPreparationError("Tokenized dataset limits are outside the supported range.")
    if type(max_sequence_length) is not int or not 1 <= max_sequence_length <= MAX_SEQUENCE_LENGTH:
        raise DatasetPreparationError("Sequence length is outside the supported range.")
    expected_hash = _validate_fingerprint(expected_sha256, "Tokenized dataset")
    file_path = Path(path)
    initial_hash, initial_bytes, expected_snapshot = _hash_local_file(file_path, max_bytes=max_bytes)
    if initial_hash != expected_hash:
        raise DatasetPreparationError("Tokenized dataset fingerprint does not match the expected SHA-256.")

    try:
        with open_regular_file(file_path) as stream:
            initial_snapshot = _stream_snapshot(stream)
            if expected_snapshot is not None and initial_snapshot != expected_snapshot:
                raise DatasetPreparationError("Tokenized dataset changed before consumption.")
            digest = hashlib.sha256()
            total_bytes = row_count = 0
            line_number = 0
            while True:
                check_scan_cancelled(cancel_event)
                remaining_bytes = max_bytes - total_bytes
                raw = stream.readline(min(remaining_bytes + 1, max_line_bytes + 2))
                if not raw:
                    break
                if len(raw) > remaining_bytes:
                    raise DatasetPreparationError("Tokenized dataset exceeds the byte limit.")
                total_bytes += len(raw)
                digest.update(raw)
                line_number += 1
                body = raw.rstrip(b"\r\n")
                if len(body) > max_line_bytes:
                    raise DatasetPreparationError(f"Tokenized dataset line {line_number} exceeds the line limit.")
                if not body.strip():
                    raise DatasetPreparationError("Tokenized dataset contains a blank line.")
                try:
                    parsed = json.loads(body.decode("utf-8"), parse_constant=_reject_constant)
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
                    raise DatasetPreparationError(
                        f"Tokenized dataset line {line_number} is not valid UTF-8 JSON."
                    ) from None
                row_count += 1
                if row_count > max_rows:
                    raise DatasetPreparationError("Tokenized dataset exceeds the row limit.")
                yield _validate_tokenized_row(parsed, max_sequence_length=max_sequence_length)
            final_snapshot = _stream_snapshot(stream)
            if (
                total_bytes != initial_bytes
                or digest.hexdigest() != expected_hash
                or (initial_snapshot is not None and final_snapshot is not None and initial_snapshot != final_snapshot)
            ):
                raise DatasetPreparationError("Tokenized dataset changed while being consumed.")
    except DatasetPreparationError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise DatasetPreparationError("Tokenized dataset could not be consumed safely.") from exc


def collate_tokenized_rows(
    rows: Sequence[dict[str, Any]],
    *,
    pad_token_id: int = 0,
    max_batch_size: int = _DEFAULT_MAX_TOKENIZED_BATCH_ROWS,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    max_batch_tokens: int = 1_000_000,
) -> dict[str, list[Any]]:
    """Right-pad a bounded batch using ``-100`` for ignored label positions.

    The returned lists form a small framework-neutral loader contract; callers
    can convert them to their training framework's tensor type after checking
    their own device and memory budget.
    """
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        raise DatasetPreparationError("Tokenized batch must be a finite row sequence.")
    if type(max_batch_size) is not int or not 1 <= max_batch_size <= _MAX_TOKENIZED_BATCH_ROWS:
        raise DatasetPreparationError("Tokenized batch size is outside the supported range.")
    if type(max_sequence_length) is not int or not 1 <= max_sequence_length <= MAX_SEQUENCE_LENGTH:
        raise DatasetPreparationError("Sequence length is outside the supported range.")
    if type(max_batch_tokens) is not int or not 1 <= max_batch_tokens <= MAX_TOTAL_TOKENS:
        raise DatasetPreparationError("Tokenized batch token limit is outside the supported range.")
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise DatasetPreparationError("Padding token ID must be a non-negative integer.")
    if not 1 <= len(rows) <= max_batch_size:
        raise DatasetPreparationError("Tokenized batch must contain a supported number of rows.")

    validated = [_validate_tokenized_row(row, max_sequence_length=max_sequence_length) for row in rows]
    token_total = sum(len(row["input_ids"]) for row in validated)
    if token_total > max_batch_tokens:
        raise DatasetPreparationError("Tokenized batch exceeds the token limit.")
    padded_length = max(len(row["input_ids"]) for row in validated)
    if padded_length * len(validated) > max_batch_tokens:
        raise DatasetPreparationError("Padded tokenized batch exceeds the token limit.")
    input_ids: list[list[int]] = []
    attention_masks: list[list[int]] = []
    labels: list[list[int]] = []
    source_rows: list[int] = []
    for row in validated:
        pad_count = padded_length - len(row["input_ids"])
        input_ids.append([*row["input_ids"], *([pad_token_id] * pad_count)])
        attention_masks.append([*row["attention_mask"], *([0] * pad_count)])
        labels.append([*row["labels"], *([-100] * pad_count)])
        source_rows.append(row["source_row"])
    return {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "labels": labels,
        "source_rows": source_rows,
    }


def iter_length_aware_tokenized_batches(
    rows: Iterable[dict[str, Any]],
    *,
    pad_token_id: int = 0,
    max_batch_size: int = _DEFAULT_MAX_TOKENIZED_BATCH_ROWS,
    max_batch_tokens: int = 1_000_000,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    bucket_size: int = 1024,
    max_rows: int = DEFAULT_PREPARATION_MAX_ROWS,
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
    cancel_event: Event | None = None,
) -> Iterator[dict[str, list[Any]]]:
    """Yield dynamically padded, length-aware batches from a bounded stream.

    Rows are held in a bounded bucket, sorted by token length, then grouped so
    both row count and the padded ``batch_rows * longest_row`` cost stay under
    their limits. This can reorder rows within each bucket; ``source_rows`` in
    each yielded batch preserves the mapping back to source order. The bucket's
    total unpadded tokens is also capped by ``max_batch_tokens``.
    """
    if isinstance(rows, (str, bytes, bytearray)):
        raise DatasetPreparationError("Tokenized rows must be a finite row iterable.")
    if type(max_batch_size) is not int or not 1 <= max_batch_size <= _MAX_TOKENIZED_BATCH_ROWS:
        raise DatasetPreparationError("Tokenized batch size is outside the supported range.")
    if type(max_batch_tokens) is not int or not 1 <= max_batch_tokens <= MAX_TOTAL_TOKENS:
        raise DatasetPreparationError("Tokenized batch token limit is outside the supported range.")
    if type(max_sequence_length) is not int or not 1 <= max_sequence_length <= MAX_SEQUENCE_LENGTH:
        raise DatasetPreparationError("Sequence length is outside the supported range.")
    if type(bucket_size) is not int or not 1 <= bucket_size <= _MAX_TOKENIZED_BATCH_ROWS:
        raise DatasetPreparationError("Tokenized batch bucket size is outside the supported range.")
    if type(max_rows) is not int or not 1 <= max_rows <= MAX_PREPARATION_MAX_ROWS:
        raise DatasetPreparationError("Tokenized row limit is outside the supported range.")
    if type(max_total_tokens) is not int or not 1 <= max_total_tokens <= MAX_TOTAL_TOKENS:
        raise DatasetPreparationError("Total token limit is outside the supported range.")
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise DatasetPreparationError("Padding token ID must be a non-negative integer.")
    try:
        row_iterator = iter(rows)
    except TypeError as exc:
        raise DatasetPreparationError("Tokenized rows must be a finite row iterable.") from exc

    def emit_bucket(bucket: list[dict[str, Any]]) -> Iterator[dict[str, list[Any]]]:
        ordered = sorted(
            enumerate(bucket),
            key=lambda item: (len(item[1]["input_ids"]), item[1]["source_row"], item[0]),
        )
        batch: list[dict[str, Any]] = []
        longest = 0
        for _, row in ordered:
            check_scan_cancelled(cancel_event)
            row_length = len(row["input_ids"])
            if row_length > max_batch_tokens:
                raise DatasetPreparationError("A tokenized row exceeds the batch token limit.")
            next_longest = max(longest, row_length)
            if batch and (
                len(batch) >= max_batch_size
                or next_longest * (len(batch) + 1) > max_batch_tokens
            ):
                yield collate_tokenized_rows(
                    batch,
                    pad_token_id=pad_token_id,
                    max_batch_size=max_batch_size,
                    max_sequence_length=max_sequence_length,
                    max_batch_tokens=max_batch_tokens,
                )
                batch = []
                longest = 0
                next_longest = row_length
            batch.append(row)
            longest = next_longest
        if batch:
            yield collate_tokenized_rows(
                batch,
                pad_token_id=pad_token_id,
                max_batch_size=max_batch_size,
                max_sequence_length=max_sequence_length,
                max_batch_tokens=max_batch_tokens,
            )

    bucket: list[dict[str, Any]] = []
    bucket_tokens = total_tokens = row_count = 0
    for raw_row in row_iterator:
        check_scan_cancelled(cancel_event)
        if row_count >= max_rows:
            raise DatasetPreparationError("Tokenized dataset exceeds the row limit.")
        row = _validate_tokenized_row(raw_row, max_sequence_length=max_sequence_length)
        row_length = len(row["input_ids"])
        if row_length > max_batch_tokens:
            raise DatasetPreparationError("A tokenized row exceeds the batch token limit.")
        if total_tokens + row_length > max_total_tokens:
            raise DatasetPreparationError("Tokenized dataset exceeds the total token limit.")
        if bucket and (
            len(bucket) >= bucket_size or bucket_tokens + row_length > max_batch_tokens
        ):
            yield from emit_bucket(bucket)
            bucket = []
            bucket_tokens = 0
        bucket.append(row)
        bucket_tokens += row_length
        total_tokens += row_length
        row_count += 1
    if bucket:
        yield from emit_bucket(bucket)


def iter_packed_tokenized_rows(
    rows: Iterable[dict[str, Any]],
    *,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    max_rows: int = DEFAULT_PREPARATION_MAX_ROWS,
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
    cancel_event: Event | None = None,
) -> Iterator[dict[str, list[int]]]:
    """Pack independent token rows into bounded sequences with explicit boundaries.

    Each packed result has an all-one attention mask for its unpadded tokens,
    a ``segment_ids`` entry per token, and one ``source_rows`` entry per input
    row. Position IDs restart at zero for each segment. The first label in
    every segment is ``-100`` so the model is not
    trained to predict the new row's first token from the previous row. A
    trainer must use ``segment_ids`` to build block-diagonal attention; the
    ordinary one-dimensional attention mask does not isolate packed documents.
    """
    if isinstance(rows, (str, bytes, bytearray)):
        raise DatasetPreparationError("Tokenized rows must be a finite row iterable.")
    if type(max_sequence_length) is not int or not 1 <= max_sequence_length <= MAX_SEQUENCE_LENGTH:
        raise DatasetPreparationError("Sequence length is outside the supported range.")
    if type(max_rows) is not int or not 1 <= max_rows <= MAX_PREPARATION_MAX_ROWS:
        raise DatasetPreparationError("Tokenized row limit is outside the supported range.")
    if type(max_total_tokens) is not int or not 1 <= max_total_tokens <= MAX_TOTAL_TOKENS:
        raise DatasetPreparationError("Total token limit is outside the supported range.")
    try:
        row_iterator = iter(rows)
    except TypeError as exc:
        raise DatasetPreparationError("Tokenized rows must be a finite row iterable.") from exc

    input_ids: list[int] = []
    attention_mask: list[int] = []
    labels: list[int] = []
    position_ids: list[int] = []
    segment_ids: list[int] = []
    source_rows: list[int] = []
    row_count = total_tokens = 0

    def completed_pack() -> dict[str, list[int]]:
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "position_ids": position_ids,
            "segment_ids": segment_ids,
            "source_rows": source_rows,
        }

    for raw_row in row_iterator:
        check_scan_cancelled(cancel_event)
        if row_count >= max_rows:
            raise DatasetPreparationError("Tokenized dataset exceeds the row limit.")
        row = _validate_tokenized_row(raw_row, max_sequence_length=max_sequence_length)
        row_length = len(row["input_ids"])
        if total_tokens + row_length > max_total_tokens:
            raise DatasetPreparationError("Tokenized dataset exceeds the total token limit.")
        if input_ids and len(input_ids) + row_length > max_sequence_length:
            yield completed_pack()
            input_ids = []
            attention_mask = []
            labels = []
            position_ids = []
            segment_ids = []
            source_rows = []
        segment_id = len(source_rows)
        source_rows.append(row["source_row"])
        for token_index, token_id in enumerate(row["input_ids"]):
            input_ids.append(token_id)
            attention_mask.append(1)
            labels.append(-100 if token_index == 0 else row["labels"][token_index])
            position_ids.append(token_index)
            segment_ids.append(segment_id)
        total_tokens += row_length
        row_count += 1
    if input_ids:
        yield completed_pack()
