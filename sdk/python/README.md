# KRIYA Python SDK

The Python SDK is a small, synchronous client for the versioned KRIYA HTTP API.
It uses Python's standard library and requires Python 3.11 or newer; no HTTP
client dependency is added to an application.

## Install

After publishing:

```bash
python -m pip install kriya-ai-sdk
```

For local development from this repository:

```bash
python -m pip install ./sdk/python
```

## Connect

Start the local API with `kriya gui`, then:

```python
from kriya_sdk import KriyaClient

with KriyaClient() as kriya:
    print(kriya.health())
    print(kriya.meta())
    runtime = kriya.runtime()
    print(runtime["status"])
    print(kriya.workspaces()["workspaces"])
```

The default origin is `http://127.0.0.1:40507`. Remote non-loopback origins
must use HTTPS. The client does not follow redirects, preventing bearer
credentials from being forwarded to another origin.

## Authentication and workspace selection

```python
from kriya_sdk import KriyaClient

client = KriyaClient(
    "https://kriya.internal.example",
    token="YOUR_KRIYA_API_READ_OR_WRITE_TOKEN",
    workspace_id="ws-0123456789abcdef0123456789abcdef",
    timeout=30,
)
try:
    models = client.models(limit=25, offset=0)
finally:
    client.close()
```

Configure `KRIYA_API_READ_TOKEN` and `KRIYA_API_WRITE_TOKEN` in the daemon
before using scoped bearer access. Use the read token for read operations and
the write token only for operations that mutate workspace state or perform
runtime actions. The SDK never persists credentials. The workspace ID is
transmitted as `X-KRIYA-Workspace-ID`; it is a routing selector, not an
authorization credential.

Every request carries a generated `X-Request-ID`. `KriyaAPIError` exposes
`status_code`, `code`, `request_id`, and structured `details`. Transport
and timeout failures are represented by `KriyaNetworkError`.

## Examples

```python
from kriya_sdk import KriyaClient, KriyaAPIError

with KriyaClient(token="READ_TOKEN") as kriya:
    for model in kriya.models(limit=20)["models"]:
        print(model["name"])

    print(kriya.engine_telemetry()["cpu"])
    print(kriya.telemetry_history(limit=120)["total"])

    try:
        kriya.configure_telemetry_history(enabled=True, max_samples=120, max_age_days=30)
        kriya.record_telemetry_sample()
    except KriyaAPIError as exc:
        print(exc.status_code, exc.code, exc.request_id)
```

For large archives, stream directly into a caller-owned binary stream rather than building an archive-sized bytes object:

```python
from pathlib import Path
from kriya_sdk import KriyaClient

with KriyaClient(token="READ_TOKEN") as kriya:
    with Path("workspace-backup.zip").open("xb") as output:
        byte_count = kriya.download_workspace_backup_to("ws-example", output)
```

Workspace backups are also available as bytes for smaller files. Restores always create a new managed
workspace and do not overwrite the active workspace:

```python
from pathlib import Path
from kriya_sdk import KriyaClient

with KriyaClient(token="WRITE_TOKEN") as kriya:
    archive = kriya.download_workspace_backup("ws-0123456789abcdef0123456789abcdef")
    Path("workspace-backup.zip").write_bytes(archive)
    result = kriya.restore_workspace_backup(archive, "Restored workspace")
    print(result["workspace"]["id"])
```

Backups may contain private workspace files, datasets, model weights and
credentials saved in the workspace. Archives are not encrypted; protect them.

## Compatibility

The package supports API contract v1. The API contract version is independent
of the KRIYA application version. Clients should ignore additive response
fields; breaking API changes require a parallel API version. Use `kriya.meta()`
to check compatibility before relying on newer endpoints.

The SDK has no automatic retries, implicit cloud-provider calls or background
polling. Sampling, mutations, model loading and generation happen only when
their explicit methods are called.

## Local prediction jobs

Prediction jobs run only when explicitly requested. They use the selected
workspace's local model, dataset and compute device; the SDK does not download
models or send prompts to a cloud service.

\`\`\`python
from kriya_sdk import KriyaClient

request = {
    "model_path": "models/my-model",
    "dataset_path": "data/evaluation.jsonl",
    "output_path": "data/predictions.jsonl",
    "max_new_tokens": 32,
    "device": "cpu",
}

with KriyaClient(token="WRITE_TOKEN") as kriya:
    started = kriya.start_prediction_job(request)
    job_id = started["job"]["id"]

    # Job summaries contain progress and integrity status, not prompts or output.
    print(kriya.prediction_job(job_id)["job"]["status"])
    print(kriya.prediction_jobs(limit=20)["jobs"])

    # Resume only after a process interruption. A normally queued/running
    # or completed job is not resumable.
    job = kriya.prediction_job(job_id)["job"]
    if job["status"] == "interrupted" and job.get("resumable"):
        resumed = kriya.resume_prediction_job(job_id)
        print(resumed["scope"]["generation_resumed_after_restart"])

    # Cancellation is cooperative and only applies while the worker is active.
    # kriya.cancel_prediction_job(job_id)
\`\`\`

The server revalidates the dataset, model/adapter and saved generation settings
before resuming. A changed input or invalid checkpoint is rejected; partial
checkpoint data is never reported as a completed evaluation artifact. Use
resume_prediction_job only after inspecting the job state and deciding to
continue the local computation.

## Dataset and training intelligence

Typed operations provide deterministic, aggregate-only split planning, bounded
adapter rank estimates, paired bootstrap comparison of caller-provided scores,
and ranking of caller-provided measurements. Those operations do not start
model work or write files. Tokenization is an explicit local write that
requires a new output path; existing files are rejected.

```python
with KriyaClient(token="READ_TOKEN") as kriya:
    split = kriya.dataset_split_manifest({
        "schema_version": 1,
        "path": "data/train.jsonl",
        "seed": 42,
        "group_field": "conversation_id",
    })
    print(split["manifest"]["splits"]["train"]["row_count"])

    allocation = kriya.allocate_adapter({
        "schema_version": 1,
        "targets": [{"name": "q_proj", "in_features": 4096, "out_features": 4096}],
        "remaining_memory_bytes": 2 * 1024**3,
    })
    print(allocation["plan"]["selected_rank"])
```

To create tokenized data, call `tokenize_dataset()` with explicit
`source_path`, `tokenizer_path`, and new `output_path`. The tokenizer is loaded
without network access or remote code. The output contains token IDs and row
metadata, and tokenization does not start training. `paired_scores()` requires
matching row IDs and returns aggregate statistics. `rank_measured_trials()`
uses caller-supplied measurements and starts no benchmark or model execution.

## Autonomous training experiments

Autonomous experiments explicitly start local model work. Requests use
workspace-relative model, dataset, and output paths. The server enforces the
time, memory, trial, step, and sequence-length limits and returns a filtered
summary with candidate metrics rather than raw dataset rows or worker reports.

```python
with KriyaClient(token="WRITE_TOKEN") as kriya:
    result = kriya.start_autonomous_experiment({
        "model_path": "models/my-causal-model",
        "dataset_path": "data/train.jsonl",
        "output_dir": "outputs/kriya-auto/run-1",
        "objective": "balanced",
        "time_budget_seconds": 3600,
        "memory_budget_bytes": 12 * 1024**3,
        "max_trials": 6,
        "max_steps": 12,
        "sequence_length": 128,
        "text_field": "text",
        "seed": 1729,
    })
    experiment_id = result["experiment"]["id"]
    print(kriya.autonomous_experiment(experiment_id)["experiment"]["status"])

    # Pause at a safe trial boundary, then resume from durable state.
    # kriya.cancel_autonomous_experiment(experiment_id)
    # kriya.resume_autonomous_experiment(experiment_id)
```

Pause and resume are explicit operations. The Python client does not poll in
the background; call `autonomous_experiment()` when you want a fresh status.
