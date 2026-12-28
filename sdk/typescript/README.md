# KRIYA TypeScript SDK

A small TypeScript client for the versioned KRIYA HTTP API. The package works
in Node.js 18+ and modern browsers, uses the platform Fetch API, and has no
runtime dependencies.

## Install

After publishing:

```bash
npm install @kriya-ai/sdk
```

## Connect

Start the local daemon with `kriya gui`:

```ts
import { KriyaClient } from "@kriya-ai/sdk";

const kriya = new KriyaClient();

try {
  const [health, metadata, runtime] = await Promise.all([
    kriya.health(),
    kriya.meta(),
    kriya.runtime(),
  ]);
  console.log(health.status, metadata.api_contract_version, runtime);
} finally {
  kriya.close();
}
```

The default API origin is `http://127.0.0.1:40507`. Non-loopback services
must use HTTPS. The client sets `redirect: "error"` so authentication headers
are never forwarded to redirect destinations.

## Authentication and workspaces

```ts
import { KriyaAPIError, KriyaClient } from "@kriya-ai/sdk";

const kriya = new KriyaClient({
  baseUrl: "https://kriya.internal.example",
  token: process.env.KRIYA_API_READ_TOKEN,
  workspaceId: "ws-0123456789abcdef0123456789abcdef",
  timeoutMs: 30_000,
});

try {
  const models = await kriya.models({ limit: 25, offset: 0 });
  console.log(models);
} catch (error) {
  if (error instanceof KriyaAPIError) {
    console.error(error.statusCode, error.code, error.requestId);
  }
  throw error;
} finally {
  kriya.close();
}
```

The token is sent as an Authorization bearer token and is never persisted.
The workspace ID is sent as `X-KRIYA-Workspace-ID`; it selects workspace
context but is not an authorization credential. Every request carries an
`X-Request-ID`. API errors expose status, error code, request ID and details.
No automatic retry or background polling is performed.

## Workspace backup and restore

```ts
import { KriyaClient } from "@kriya-ai/sdk";

const kriya = new KriyaClient({ token: process.env.KRIYA_API_WRITE_TOKEN });
try {
  const archive = await kriya.downloadWorkspaceBackup("ws-0123456789abcdef0123456789abcdef");
  const restored = await kriya.restoreWorkspaceBackup(
    new Blob([archive], { type: "application/zip" }),
    "Restored workspace",
  );
  console.log(restored.workspace.id);
} finally {
  kriya.close();
}
```

Restore always creates a new managed workspace; it does not overwrite the
active workspace. Backup files can contain secrets, datasets and model weights.
They are not encrypted by KRIYA and must be protected by the caller.

For very large backup archives, use the streaming method instead of
buffering the complete ZIP in a single `Uint8Array`:

```ts
const stream = await kriya.downloadWorkspaceBackupStream("ws-example");
const destination = new WritableStream<Uint8Array>({
  async write(chunk) {
    // Persist this chunk to your file or object-store sink.
    await persistChunk(chunk);
  },
});
await stream.pipeTo(destination);
```

The stream owns the request timeout and abort controller until it reaches EOF,
is cancelled, or errors. Always consume or cancel it to release the request
resources. The bytes-returning method remains convenient for smaller archives.

## API v1 compatibility

The SDK targets API contract v1; this is independent of the application version.
Additive response fields are safe to ignore. Breaking changes require a parallel
API contract version. Use `kriya.meta()` to discover the contract exposed by
the running daemon. The operation manifest in the repository is checked against
the live FastAPI OpenAPI document by the SDK contract tests.

## Local prediction jobs

Prediction jobs consume local compute only after an explicit start or resume
call. They use local workspace assets and never trigger a model download or
cloud fallback.

\`\`\`ts
import { KriyaClient } from "@kriya-ai/sdk";

const kriya = new KriyaClient({ token: process.env.KRIYA_API_WRITE_TOKEN });
try {
  const started = await kriya.startPredictionJob({
    model_path: "models/my-model",
    dataset_path: "data/evaluation.jsonl",
    output_path: "data/predictions.jsonl",
    max_new_tokens: 32,
    device: "cpu",
  });
  const jobId = started.job.id;

  console.log((await kriya.predictionJob(jobId)).job.status);
  console.log((await kriya.predictionJobs(20)).jobs);

  // Resume only after a process interruption. A normally queued/running
  // or completed job is not resumable.
  const job = (await kriya.predictionJob(jobId)).job;
  if (job.status === "interrupted" && job.resumable) {
    const resumed = await kriya.resumePredictionJob(jobId);
    console.log(resumed.scope.generation_resumed_after_restart);
  }

  // Cooperative cancellation of an active worker:
  // await kriya.cancelPredictionJob(jobId);
} finally {
  kriya.close();
}
\`\`\`

Resume is accepted only after the server verifies the original dataset,
model/adapter, generation configuration and committed checkpoint identity,
size and SHA-256. The client cannot bypass those checks. Job summaries omit
prompts, generated predictions and private filesystem paths.

## Dataset and training intelligence

Typed methods provide deterministic aggregate-only split manifests, explicit
local tokenization, bounded adapter-rank estimates, paired bootstrap score
comparisons, and ranking of caller-supplied measured trials. Split planning,
adapter allocation, score comparison, and trial ranking do not write files or
start model work. Tokenization is an explicit local write to a new output path;
existing files are rejected.

```ts
const split = await kriya.datasetSplitManifest({
  schema_version: 1,
  path: "data/train.jsonl",
  seed: 42,
  group_field: "conversation_id",
});
console.log(split.manifest.splits.train.row_count);

const allocation = await kriya.allocateAdapter({
  schema_version: 1,
  targets: [{ name: "q_proj", in_features: 4096, out_features: 4096 }],
  remaining_memory_bytes: 2 * 1024 ** 3,
});
console.log(allocation.plan.selected_rank);
```

`tokenizeDataset()` requires explicit source, local tokenizer, and new output
paths. It disables tokenizer network access and remote code, writes token IDs
with row metadata, and does not start training. `pairedScores()` requires
matching row IDs and returns aggregate statistics; `rankMeasuredTrials()` only
uses the measurements supplied in its request.

## Autonomous training experiments

Autonomous experiments explicitly start local model work. Use workspace-relative
model, dataset, and output paths. The server enforces the time, memory, trial,
step, and sequence limits and returns filtered candidate summaries without raw
dataset rows or worker reports.

```ts
const started = await kriya.startAutonomousExperiment({
  model_path: "models/my-causal-model",
  dataset_path: "data/train.jsonl",
  output_dir: "outputs/kriya-auto/run-1",
  objective: "balanced",
  time_budget_seconds: 3600,
  memory_budget_bytes: 12 * 1024 ** 3,
  max_trials: 6,
  max_steps: 12,
  sequence_length: 128,
  text_field: "text",
  seed: 1729,
});
const experimentId = started.experiment.id;
console.log((await kriya.autonomousExperiment(experimentId)).experiment.status);

// Pause at a safe trial boundary, then resume from durable state.
// await kriya.cancelAutonomousExperiment(experimentId);
// await kriya.resumeAutonomousExperiment(experimentId);
```

The client does not poll in the background; call `autonomousExperiment()` when
you want a fresh status.
