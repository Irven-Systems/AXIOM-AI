# KRIYA autonomous training architecture audit

## Scope

This audit describes the `codex/kriya-intelligence-implementation` branch after
the autonomous engine, durable experiment store, and local compute scheduler
were connected. It records implemented behavior and boundaries; it does not
claim every requested backend, training intervention, benchmark, or hardware
target is complete.

## Ownership boundaries

- `kriya/core/autonomous_training.py` owns the end-to-end local experiment
  lifecycle, candidate planning, real worker calls, validation-only promotion,
  export, and reload verification.
- `kriya/core/experiment_store.py` owns the versioned SQLite experiment/trial
  state machine, idempotent writes, request/checkpoint history, and stale-runner
  recovery metadata.
- `kriya/core/fine_tuning.py` and checkpoint helpers own the bounded
  Transformers + PEFT training loop, LoRA configuration, optimizer state,
  checkpoint compatibility, finite-gradient checks, and OOM sequence recovery.
- `kriya/core/compute_scheduler.py` owns local capacity observations and
  durable FIFO memory leases. `kriya/core/memory_calibration.py` owns
  architecture-aware estimates, hardware/config keys, residual observations,
  intervals, and uncertainty labels.
- `kriya/datasets/preparation.py` owns JSONL validation, fingerprints,
  leakage-aware grouping, split manifests/materialization, and bounded
  tokenized/packed preparation utilities.
- `kriya/core/gradient_adapter_allocator.py` owns the standalone gradient
  sensitivity probe and rank-budget allocator. The general `kriya/optimizer/`
  package remains an evaluator-injected search utility.
- `kriya/evaluation/training_benchmark.py` owns the executable local benchmark
  harness and result persistence. It reports unsupported runners and unrun
  ablations explicitly.
- `kriya/api/`, `kriya/cli/`, `kriya/mcp/`, `sdk/`, and `src/` adapt the same
  durable engine to HTTP, CLI, MCP, Python, TypeScript, and Control Center
  callers. They do not own separate orchestration loops.

## Shared execution contracts

1. Model, dataset, split, and export paths stay inside the configured local
   workspace. Training model loads are local-only.
2. The engine writes train, validation, and test split artifacts once and
   verifies source and split fingerprints before training or recovery. Search,
   promotion, and checkpoint selection use validation data. Test data is
   evaluated after selection.
3. Every measured candidate is launched through an isolated worker process.
   Compatible promotions continue from verified checkpoints instead of
   restarting at step zero. Worker metrics are stored separately from
   estimates.
4. Candidate plans and promotion decisions are persisted before their next
   worker starts. Candidate choice can use frozen compatible warm-start
   observations and measured local trials; a lightweight inverse-distance
   surrogate is used when enough measured observations exist. Promotion uses
   measured validation/resource Pareto results, projected remaining cost, and
   the remaining wall-clock budget.
5. A conservative memory upper bound becomes the per-operation reservation.
   CUDA uses device-wide counters, CPU uses system memory, and Apple Silicon
   MPS uses shared system memory. Leases coordinate KRIYA jobs in one workspace;
   they cannot reserve memory for unrelated applications. Unknown capacity
   fails before a worker starts.
6. Lease heartbeat loss reaches the worker/evaluator cancellation signal.
   Expired leases owned by a still-live process remain counted until released
   or the process exits; this prevents a second KRIYA worker from overbooking
   while the first one may still be active.
7. Final exports carry per-file SHA-256 values and pass a local adapter reload
   check before the report marks the experiment complete.

## Current limitations

- The training backend is Transformers + PEFT LoRA. QLoRA, Unsloth, and
  AdaLoRA do not have working autonomous execution paths. The benchmark harness
  does not pretend these runners were measured.
- The gradient sensitivity/rank allocator is not yet invoked by the
  autonomous candidate plan. That plan still searches uniform LoRA ranks.
- Tokenized JSONL and length-aware/packed rows remain preparation utilities;
  the training worker consumes text JSONL and does not yet use segment-aware
  packed token IDs, curriculum scheduling, difficulty estimates, or
  validation-driven sample reweighting.
- Adaptive recovery handles loss-plateau learning-rate reductions and bounded
  OOM sequence-length reductions. Validation early stopping, checkpoint
  rollback, and dataset-mixture adaptation are not integrated.
- Memory prediction is heuristic unless matching worker observations exist.
  No broad calibration accuracy or prediction-coverage claim has been made.
- A synthetic local training run has exercised candidate training, measured
  selection, scheduler admission, split persistence, export, and adapter
  reload. CUDA/ROCm/XPU hardware runs and comparative benchmark matrices remain
  unverified.
- Fault tests cover major store, cancellation, lease, resume, and path cases,
  but do not yet cover every requested corrupted-checkpoint/manifest, worker
  crash timing, gradient failure, and exhausted-budget scenario.

See `kriya-implementation-ledger.md` for current test evidence and release
gates.
