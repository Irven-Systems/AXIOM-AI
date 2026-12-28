# KRIYA SDKs

KRIYA publishes independently installable clients for its versioned local API.

| Language | Package | Runtime | Install |
| --- | --- | --- | --- |
| Python | `kriya-ai-sdk` | Python 3.11+, standard library only | `python -m pip install kriya-ai-sdk` |
| TypeScript | `@kriya-ai/sdk` | Node.js 18+ or modern browsers, Fetch API | `npm install @kriya-ai/sdk` |

The package source lives in `sdk/python` and `sdk/typescript`. They are
versioned independently from the Control Center bundle, but currently target
the KRIYA API contract v1.

## Common client guarantees

- Explicit base URL, bearer token, workspace selector, per-request timeout,
  request IDs and structured API errors.
- Non-loopback origins must use HTTPS. Redirects are not followed, so bearer
  credentials are not forwarded to another origin.
- No implicit retries, cloud-provider calls, telemetry sampling or background
  polling.
- Workspace backup download and restore methods; restore creates a new managed
  workspace and does not overwrite the active workspace.
- Typed methods for metadata, health, workspace inventory, models, datasets,
  local runtime, engine status/telemetry, persistent telemetry history,
  workspace knowledge bases, workspace diagnostics and roadmap audit,
  privacy-filtered runtime trace pages, security posture, SPDX SBOM inventory,
  plugin-manifest inventory, and local prediction job start/list/status/resume/cancel.
- Typed intelligence methods for deterministic dataset split manifests,
  explicit local tokenization to a new output path, adapter-rank budgeting,
  paired-score bootstrap analysis, and ranking caller-supplied measured trials.

The Python SDK uses the standard library. It provides both a bytes-returning
backup convenience method and a chunked method that writes to a
caller-owned binary stream. The TypeScript SDK provides a bytes convenience
method and a streaming `ReadableStream` method.

## API compatibility

`GET /api/meta` reports `api_contract_version` separately from the KRIYA
application version. The SDK operation registry at
`sdk/openapi/kriya-v1-operations.json` is checked against the live FastAPI
OpenAPI schema. The verifier also ensures that each listed public operation is
implemented in both packages:

```bash
python scripts/verify_sdk_contract.py --json
python -m pytest -q tests/test_sdk_contract.py tests/test_sdk_python.py
npm install --prefix sdk/typescript
npm test --prefix sdk/typescript
```

Additive response fields are supported within v1. Breaking changes require a
parallel API version; clients should ignore unknown response properties.

## Publishing

The Python and TypeScript packages have independent package metadata and
release versions. Build and inspect them separately:

```bash
python -m pip install build
python -m build --sdist --wheel --outdir dist sdk/python
npm install --prefix sdk/typescript
npm pack --prefix sdk/typescript
```

The gated publisher is `.github/workflows/sdk-release.yml`. It is
`workflow_dispatch` only and runs the contract checks, Python SDK tests,
TypeScript build/tests, and package builds before any publish job starts. It
accepts `both`, `python`, or `typescript`; ordinary pushes never publish.

Before publishing, configure a PyPI Trusted Publisher for repository
`manit6752025/KRIYA-AI`, workflow `sdk-release.yml`, environment `pypi`.
Create the GitHub `pypi` deployment environment. For npm, configure the
`npm` deployment environment and add a package-scoped publish token as the
`NPM_TOKEN` repository/environment secret. The workflow uses npm provenance
and publishes `@kriya-ai/sdk` with public access.

The workflow does not run until a maintainer explicitly dispatches it, and
registry credentials are never committed to the repository. The packages
remain unpublished until the external PyPI/npm publisher configuration and
release action are completed successfully.

## Local prediction jobs

Both SDKs expose typed prediction-job lifecycle methods. Explicit start and
resume calls consume local compute; list/status calls return bounded metadata
only. Resume revalidates the dataset fingerprint, model/adapter, generation
settings, and checkpoint identity and digest on the server. A stale or damaged
checkpoint is rejected instead of being published or silently restarted.

## Dataset and training intelligence

The `dataset_split_manifest` / `datasetSplitManifest` methods create
deterministic train, validation, and test row-index manifests. Exact duplicate
rows remain together, optional group fields prevent related rows from crossing
partitions, and the result contains hashes and aggregate counts rather than
dataset values. This operation writes no file.

The `tokenize_dataset` / `tokenizeDataset` methods require an explicit local
source, tokenizer directory, and new JSONL output path. KRIYA loads only local
tokenizers with remote code disabled and rejects an existing output file rather
than overwriting it. Tokenized output contains token IDs and row metadata;
source text is not returned. This operation writes the selected output file,
but does not start training.

`allocate_adapter` / `allocateAdapter` estimates adapter training-state memory
from caller-supplied projection shapes and an optional budget. Its estimate
excludes base-model weights, activations, and runtime overhead.
`paired_scores` / `pairedScores` compares precomputed, row-aligned numeric
scores with a seeded paired bootstrap and returns aggregate statistics only.
`rank_measured_trials` / `rankMeasuredTrials` ranks metrics supplied by the
caller; it does not start benchmarks, training, or inference.
