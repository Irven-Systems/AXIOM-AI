# Training and dataset intelligence

KRIYA is adding bounded building blocks for preparing local training data,
estimating adapter state, comparing measured trial results, and admitting local
compute work. Each building block states what it measures and what it does not
prove. Dataset and adapter recommendations do not start training.

The Python APIs, CLI, HTTP API, Control Center, and MCP surfaces are described
in the matching sections below and in the API and SDK references.

## Autonomous local training engine

`kriya train auto` is the execution path that connects local model inspection,
dataset preparation, candidate training, validation, persistent experiment
state, resource admission, export, and adapter reload verification. Its CLI,
HTTP, MCP, Python SDK, TypeScript SDK, and Control Center entrypoints call the
same engine. Unlike the planning and analysis helpers below, this command
starts local training workers.

The engine accepts a local Transformers model directory, JSONL dataset, model
and dataset workspace paths, objective, seed, and time/memory budgets. It
materializes train/validation/test splits into a workspace-local manifest,
verifies their fingerprints, and passes the training split directly to the
Transformers + PEFT LoRA worker. Validation drives candidate decisions; held-out
test data is evaluated after selection. The SQLite store records measured
worker throughput and memory, trial checkpoints, decisions, budget, and export
hashes. Durable compute leases coordinate KRIYA processes in the same
workspace. See [Local fine-tuning](Local-Fine-Tuning.md) and the
[autonomous engine contract](execution/kriya-autonomous-engine-contract.md).

The executable path is local and currently supports Transformers + PEFT LoRA.
QLoRA, Unsloth, and AdaLoRA are not represented as working backend choices.
Length-aware and packed dataset utilities remain preprocessing operations; the
trainer does not yet consume segment-aware packed token IDs or apply curriculum
or validation-driven sample reweighting. The gradient sensitivity allocator
and nonuniform rank pattern remain separate from the autonomous candidate plan
until an integrated probe has safe memory accounting. CUDA/ROCm hardware
verification and comparative benchmark matrices remain pending.

## Tokenized dataset preparation

`kriya.datasets.preparation.prepare_tokenized_jsonl` reads an already-open
binary JSONL stream and writes a tokenized JSONL stream. The caller supplies a
local tokenizer object with `encode(text, add_special_tokens=...)` and a
SHA-256 fingerprint identifying the tokenizer files/configuration used for the
run. KRIYA does not download a tokenizer or execute remote model code.

The output contains a zero-based source row number, `input_ids`, an all-one
`attention_mask`, and matching causal-LM `labels`. The source text and other
record fields are omitted. Blank lines are ignored; rows with an empty text
field are counted and skipped. Text fields that are missing or not strings
fail closed.

```python
import hashlib
import io
from pathlib import Path

from transformers import AutoTokenizer
from kriya.datasets.preparation import prepare_tokenized_jsonl

model_dir = Path("./models/local-model")
tokenizer = AutoTokenizer.from_pretrained(
    model_dir,
    local_files_only=True,
    trust_remote_code=False,
)
digest = hashlib.sha256()
with (model_dir / "tokenizer.json").open("rb") as tokenizer_file:
    for chunk in iter(lambda: tokenizer_file.read(64 * 1024), b""):
        digest.update(chunk)
tokenizer_hash = digest.hexdigest()
source = io.BytesIO(b'{"text":"A local example."}\n')
tokenized = io.BytesIO()

manifest = prepare_tokenized_jsonl(
    source,
    tokenized,
    tokenizer=tokenizer,
    tokenizer_fingerprint=tokenizer_hash,
    text_field="text",
    max_sequence_length=1024,
    max_total_tokens=1_000_000,
)
```

This in-memory example is for a small input. For a real dataset, open the
source with KRIYA's safe workspace-path helpers and write to a new temporary
file. Publish that file atomically only after preparation returns successfully.
The output stream must be empty and start at byte zero. The returned manifest
has a deterministic SHA-256 and can be checked with
`verify_preparation_manifest(manifest)`.

Input scanning defaults to 256 MiB, 100,000 non-empty JSON objects, and 1 MiB
per line. Supported maxima are 1 GiB, 1,000,000 rows, and 16 MiB per line. The
default sequence cap is 4,096 tokens, the default aggregate token cap is 16
million, and the default output cap is 512 MiB. Truncation counts and token
length summaries are included in the manifest. Callers can pass a cancellation
event; the helper checks it at each row boundary.

The manifest hashes input and output bytes and records the tokenizer
fingerprint, selected field, sequence cap, truncation count, and resource caps.
It omits source values. The tokenizer fingerprint is only as complete as the
files the caller included when computing it; production callers should hash all
local tokenizer, vocabulary, special-token, and configuration files used by the
tokenizer, with a bounded streaming read. The current fine-tuning worker
still accepts text JSONL, so tokenized output is not yet a direct input to
`kriya train run`.

## Deterministic train/validation/test splits

`create_jsonl_split_manifest` returns row indexes rather than creating split
files. Its ratios apply to leakage-prevention groups, so row counts can differ
from the requested proportions when groups have different sizes. Optional
`label_field` stratification keeps groups with the same label distributed
across the configured split proportions.

```python
from pathlib import Path
from kriya.datasets.preparation import create_jsonl_split_manifest

with Path("./data/train.jsonl").open("rb") as source:
    split = create_jsonl_split_manifest(
        source,
        seed=42,
        ratios={"train": 0.8, "validation": 0.1, "test": 0.1},
        label_field="category",
        group_field="document_id",
    )

train_rows = split["splits"]["train"]["row_indices"]
```

Exact duplicate records always stay in one split. Non-null values in
`group_field` also stay together. A null group value means unknown grouping and
does not group unrelated rows; exact duplicates with null group values are
still kept together. If one explicit group contains multiple labels while
stratification is enabled, the helper rejects the split rather than choosing a
label silently.

The manifest includes the exact source-byte hash, seed, normalized ratios,
row-index lists, aggregate counts, resource caps, and a manifest hash. It does
not include row, label, or group values. Verify its digest with
`verify_preparation_manifest(split)` before relying on a copied manifest. The
helper does not persist the manifest or materialize train/validation/test
files; the caller must keep it with the corresponding source snapshot and
handle any file writes atomically. The autonomous training engine uses the
separate `materialize_jsonl_splits` API to atomically publish its own durable
split artifacts and verifies them before training and recovery.

## LoRA adapter allocation estimates

`plan_adapter_allocation` selects the highest uniform rank from the requested
range that fits an explicitly supplied adapter-state budget. Supply one
`AdapterTargetShape` for each distinct projection and use `copies` for repeated
layers.

```python
from kriya.core.adapter_allocation import AdapterTargetShape, plan_adapter_allocation

plan = plan_adapter_allocation(
    [
        AdapterTargetShape("q_proj", in_features=1024, out_features=1024, copies=8),
        AdapterTargetShape("v_proj", in_features=1024, out_features=1024, copies=8),
    ],
    remaining_memory_bytes=8 * 1024**2,
    minimum_rank=4,
    preferred_rank=32,
)

if plan.status == "ready":
    recommended_rank = plan.selected_rank
```

The estimate is `rank × (input dimensions + output dimensions) × copies`, then
multiplied by the supplied parameter, gradient, and optimizer-state bytes and a
safety factor. The default state uses 4 bytes per adapter parameter, 4 per
gradient value, 8 per optimizer-state value, and a 1.25 safety factor.

The caller must reserve base-model weights, activations, temporary kernels,
other runtime allocations, and allocator fragmentation separately. The helper
does not inspect a model, attach an adapter, train, or prove that a model fits
the device. If memory is unknown, pass `None`; the result reports
`unknown_budget` and does not select a rank. If the minimum rank exceeds the
budget, the status is `insufficient_budget`.

## Bounded configuration search

`kriya.optimizer.search_configurations` deduplicates and orders a finite list
of scalar configurations, calls an injected evaluator within the configured
trial/time budgets, applies measured constraints, and ranks feasible results.
It does not launch a trainer or benchmark by itself. The autonomous training
engine separately launches local workers and persists their measurements; the
general optimizer utility remains useful to callers with their own evaluators.

```python
import threading

from kriya.optimizer import search_configurations

cancel_event = threading.Event()

def evaluate_one(config, budget):
    budget.check()
    # Run an explicitly bounded local trial and return its observed metrics.
    # run_one_local_trial is application-owned, not a KRIYA function.
    # The evaluator owns device admission, measurement, and cleanup.
    return run_one_local_trial(config, timeout=budget.remaining_seconds)

result = search_configurations(
    candidates=[
        {"rank": 4, "sequence_length": 512},
        {"rank": 8, "sequence_length": 512},
    ],
    evaluator=evaluate_one,
    priority="balanced",
    max_evaluations=2,
    max_elapsed_seconds=300,
    cancellation_requested=cancel_event.is_set,
    max_memory_gb=12,
    min_quality_score=0.8,
)
```

The helper accepts at most 256 candidates and evaluates at most 64 trials.
Constraints can include a minimum token rate, maximum peak memory, and minimum
quality score. The evaluator must provide measured metrics such as
`tokens_per_second`, `peak_memory_gb`, and `quality_score` for the selected
objective and constraints. Failed candidate results retain only the exception
type, not its message. A returned `SearchBudget` can be polled inside longer
trials; cancellation cannot interrupt an evaluator that ignores it.

Search results are returned in memory. KRIYA does not persist sweep definitions
or results, automatically start training, or claim that an unmeasured estimate
is a trial result.

## Paired score comparisons

`compare_paired_scores` compares two caller-supplied score sequences keyed by
stable row IDs. It verifies exact ID-set alignment, computes the mean
candidate-minus-baseline difference, and applies a deterministic paired
percentile bootstrap.

```python
from kriya.evaluation import compare_paired_scores

comparison = compare_paired_scores(
    baseline_rows=[("row-1", 0.7), ("row-2", 0.9), ("row-3", 0.4)],
    candidate_rows=[("row-1", 0.8), ("row-2", 0.9), ("row-3", 0.5)],
    metric="accuracy",
    seed=1729,
    replicates=1000,
    confidence_level=0.95,
    higher_is_better=True,
)
```

Use this only after computing one compatible score per stable row ID for both
artifacts. The helper does not read prediction files, verify dataset snapshots,
run inference, or assess semantic quality. It returns aggregate means, the
paired effect, and a confidence interval; row IDs are omitted. It does not
return a hypothesis-test p-value. Inputs are limited to 10,000 rows per
artifact, bootstrap repetitions to 100–5,000, and resampling work to 20 million
row draws.

## Adaptive learning-rate recovery

The local fine-tuning core supports `learning_rate_policy="loss_plateau"`.
`constant` remains the default. The plateau policy lowers the current rate by
`learning_rate_factor` after `learning_rate_patience` consecutive optimizer
steps that do not beat the best loss by `learning_rate_improvement_threshold`.
It never raises the rate and stops decreasing at `minimum_learning_rate`.
These controls affect the learning rate only; KRIYA does not automatically
change batch size, sequence length, adapter rank, or device after an out-of-
memory error.

The adaptive controller state and exact policy settings are saved in KRIYA
checkpoints. Resume rejects changed policy settings so the next steps continue
with the same best loss, patience counter, and current rate. This is a local
loss-plateau policy, not a general optimizer scheduler or a quality guarantee.

## Local compute admission scheduler

`ComputeScheduler` is an in-process, thread-safe reservation queue. Capacities
are explicit per-device byte budgets; requests specify model, KV-cache, batch,
and workspace bytes. Independent FIFO queues prevent one device from blocking
another. A waiting request is not bypassed by a smaller later request.

```python
from kriya.core.compute_scheduler import ComputeScheduler, MemoryReservation
from kriya.core.fine_tuning import run_finetuning_with_compute_reservation

# The caller supplies a capacity budget; KRIYA does not discover it.
scheduler = ComputeScheduler(
    {"mps": 16 * 1024**3},
    max_active_per_device=1,
    max_queue_per_device=8,
)
reservation = MemoryReservation(
    model_bytes=8 * 1024**3,
    kv_cache_bytes=0,
    batch_bytes=1 * 1024**3,
    workspace_bytes=512 * 1024**2,
)

job = run_finetuning_with_compute_reservation(
    config={
        "model_path": "./models/local-model",
        "dataset_path": "./data/train.jsonl",
        "output_dir": "./outputs/scheduled-lora",
        "max_steps": 2,
        "sequence_length": 128,
    },
    scheduler=scheduler,
    device_id="mps",
    reservation=reservation,
    timeout_seconds=30,
)
```

`kriya.core.fine_tuning.run_finetuning_with_compute_reservation(...)` is an
explicit opt-in wrapper around synchronous local fine-tuning. It holds the
declared reservation for the entire synchronous run and releases it on return
or exception.
`timeout_seconds` bounds only the admission wait, not training runtime. The
caller supplies the `ComputeScheduler`, device ID, `MemoryReservation`, and
admission timeout. The wrapper does not verify that the fine-tuning runtime
selected the same device ID.

Every declared reservation must fit the supplied capacity. Unknown devices,
over-capacity reservations, full queues, deadlines, and cancellation fail with
distinct errors. `snapshot()` exposes active and waiting counts and reserved
bytes without model identifiers.

Neither the scheduler nor the training wrapper detects verified device
capacity, estimates the actual footprint, or tracks allocator usage; capacity
and each reservation are advisory values supplied by the caller. Queues are
not persisted or coordinated between KRIYA processes. The opt-in wrapper is a
core synchronous fine-tuning API. Standard CLI and HTTP API training jobs,
inference runners, and the other product surfaces do not use it yet.

## Training-backend smoke validation

Run a tiny, network-free LoRA training smoke after installing the optional
training dependencies:

```bash
python -m pip install -e '.[training]'
python scripts/validate_training_backend.py --require-device cpu --max-steps 1
```

Replace `cpu` with `mps`, `cuda`, or `rocm` to require that exact backend. If
the requested device is unavailable or would not be selected, validation fails
before building the synthetic model or starting training. The script builds a
tiny random GPT-2 and tokenizer in a temporary directory, trains one or two
steps on two synthetic rows, and checks that adapter files were written. It
does not download models, benchmark throughput, or measure quality/fit for a
user model. A passing smoke proves only that this small local run completed on
the selected backend.

## CLI, API, MCP, SDK, and Control Center

The local CLI exposes split creation and tokenization directly. The other
intelligence commands accept a workspace-contained version-1 JSON request file
and print a version-1 JSON result:

```bash
kriya intelligence split-manifest --path data/train.jsonl --seed 42 \
  --train-ratio 0.8 --validation-ratio 0.1 --test-ratio 0.1 \
  --label-field category --group-field document_id

kriya intelligence tokenize --source data/train.jsonl \
  --tokenizer models/local-model --output data/train.tokens.jsonl \
  --text-field text --max-sequence-length 1024

kriya intelligence adapter-plan --input-json data/adapter-plan.json
kriya intelligence compare-scores --input-json data/paired-scores.json
kriya intelligence rank-trials --input-json data/measured-trials.json
```

The HTTP API uses `POST /api/intelligence/dataset/splits`,
`/api/intelligence/dataset/tokenize`, `/api/intelligence/adapters/allocate`,
`/api/intelligence/evaluation/paired-scores`, and
`/api/intelligence/optimizer/rank-measured-trials`. Requests use
`schema_version: 1`. The split, adapter, paired-score, and measured-trial
routes are planning/analysis operations; tokenization writes a new file under
the workspace `data/` directory and requires the API write scope when bearer
scopes are enabled. See [API reference](API.md) for payloads and response
shapes.

The MCP server exposes `kriya_dataset_split_manifest`,
`kriya_dataset_tokenize`, `kriya_adapter_allocation_plan`,
`kriya_paired_score_compare`, and `kriya_optimizer_rank_trials`. MCP permission
grants still apply; tokenization is the only write capability in this group.
The Python SDK methods are `dataset_split_manifest`, `tokenize_dataset`,
`allocate_adapter`, `paired_scores`, and `rank_measured_trials`; the
TypeScript methods use camelCase equivalents. Their typed request and result
contracts are described in [SDKs](SDKs.md).

The Control Center now exposes **Dataset split manifest** and **Local dataset
tokenization** under Datasets, **Adapter rank allocation** and **Rank measured
configuration trials** under Training, and **Paired score bootstrap** under
Evaluation. Tokenization writes a new file only after the user submits the
operation; the other panels return manifests or aggregate plans/reports and do
not start model work. The Python SDK methods are `dataset_split_manifest`,
`tokenize_dataset`, `allocate_adapter`, `paired_scores`, and
`rank_measured_trials`; TypeScript exposes `datasetSplitManifest`,
`tokenizeDataset`, `allocateAdapter`, `pairedScores`, and `rankMeasuredTrials`.

The compute scheduler described above is a core in-process helper. Its
explicit fine-tuning wrapper has no CLI, HTTP API, MCP, SDK, or Control Center
entry point yet.
