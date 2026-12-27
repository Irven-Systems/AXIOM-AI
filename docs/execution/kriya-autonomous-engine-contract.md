# Autonomous training engine contract

This contract is the integration boundary for the autonomous training work on
`codex/kriya-intelligence-implementation`. The public surfaces must call one
core engine and must not accept caller-supplied measurements.

## Core entrypoint

```python
run_autonomous_experiment(
    request: AutonomousTrainingRequest,
    *,
    workspace_root: Path,
    store: ExperimentStore | None = None,
    cancel_event: Event | None = None,
) -> AutonomousExperimentResult
```

The request contains a local model directory, a local JSONL dataset, an output
directory, an objective (`accuracy`, `quality`, `speed`, or `balanced`), a wall-clock
budget, a memory budget, and a bounded trial/step budget. The result contains
the durable experiment ID, terminal state, selected measured candidate,
evaluations, artifact paths and SHA-256 hashes, the validation report, and
warnings about unavailable measurements. Model and dataset paths are resolved
inside the caller's workspace guard. No network model loading is permitted.

## Trial contract

The engine creates and persists candidates before starting workers. A trial
record includes its immutable candidate configuration, fidelity/step budget,
status, process identity, timestamps, training and validation metrics, peak
memory when available, backend/device, checkpoint lineage, output files, file
hashes, and sanitized failure data. Only backend-run values are marked
measured. Estimates and hardware values remain separately labeled.

Candidate search launches isolated local Transformers + PEFT training workers;
the stored measurements come from those workers and their validation runs.
Promotion continues compatible checkpoints, and trial/sweep state is persisted
before each next stage.

Candidate selection uses validation data only. Test data is excluded from
configuration ranking, early stopping, curriculum changes, and checkpoint
selection, and may be evaluated once after a winner is fixed. Trial promotion
continues a checkpoint only when the existing checkpoint compatibility checks
prove that model, dataset, adapter, optimizer, RNG, and device state match.

## Persistence and recovery

The SQLite store owns experiment/trial lifecycle and budget accounting. Store
operations are transactional and idempotent where retry is expected. States
are explicit; terminal trials are never restarted by resume. On startup the
engine reconciles stale worker identities and marks incomplete work resumable
or failed with an evidence-bearing reason. All state needed to decide whether
to continue is persisted before the next worker starts.

## Worker boundary

The initial implementation uses Kriya's local Transformers + PEFT LoRA
execution path. It must reject unsupported configurations before loading a
model, use local-only loading, poll cancellation at safe boundaries, enforce a
hard deadline between optimizer steps, and report failures without embedding
dataset text or credentials. Optional backends are advertised only when a
working capability implementation exists.

## Resource accounting

Admission is based on a current capacity observation plus a conservative
configuration estimate. A durable per-workspace SQLite lease reserves the
estimate's upper bound around every training, validation, export reload, and
held-out evaluation operation. CUDA uses device-wide total/free counters;
CPU uses system-wide memory; Apple Silicon MPS uses the system-wide shared-memory
observation. Unknown capacity fails before a worker starts. Lease loss signals
cooperative cancellation, and live expired leases continue to count until
released or the owner process exits. Estimates carry their source and
uncertainty; measured worker peaks are recorded separately. These leases
coordinate Kriya processes in one workspace and do not control unrelated host
applications.

## Public surfaces

CLI, HTTP, MCP, Python SDK, TypeScript SDK, and Control Center call the same
entrypoint or its persisted experiment operations. They may validate request
shape and permissions, but may not duplicate search, promotion, evaluation, or
recovery logic.
