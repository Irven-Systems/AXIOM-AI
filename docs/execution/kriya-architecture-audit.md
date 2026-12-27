# KRIYA training intelligence architecture audit

## Scope

This audit covers the bounded training and dataset intelligence work on
`codex/kriya-intelligence-implementation`. It records where behavior lives,
how shared contracts cross product surfaces, and which boundaries remain
explicit. It is not a claim that every roadmap item or hardware target is
complete.

## Existing ownership boundaries

- `kriya/core/` owns device inspection, local training state, safe workspace
  boundaries, checkpoints, and resource admission. Core helpers do not read
  arbitrary client paths or make network calls.
- `kriya/datasets/` owns bounded JSONL preparation and deterministic split
  manifests. Workspace path validation and atomic publication stay in the API,
  CLI, and MCP callers.
- `kriya/optimizer/` owns bounded caller-evaluated search and ranking logic.
  Training execution and evaluator callbacks remain application-owned.
- `kriya/evaluation/` owns aggregate evaluation statistics, including paired
  bootstrap comparisons. It accepts aligned score rows and does not run model
  inference.
- `kriya/api/`, `kriya/cli/`, and `kriya/mcp/` adapt these operations to HTTP,
  workspace-scoped commands, and default-deny tools respectively. MCP
  capabilities are declared in the central permission registry.
- `src/` and `src/api/` own Control Center forms and typed HTTP contracts.
  `sdk/python/`, `sdk/typescript/`, and `sdk/openapi/` keep programmatic
  contracts aligned with those routes.
- `tests/`, `e2e/`, and `scripts/validate_training_backend.py` cover CPU
  numerical behavior, route/CLI/MCP/SDK contracts, browser actions, and an
  explicitly selected local training backend.

## Consolidated interface decisions

1. New intelligence HTTP operations share `/api/intelligence/*` and use
   schema-versioned request/response contracts. Existing fine-tuning controls
   extend the current `/api/fine-tuning/jobs` contract additively.
2. Dataset preparation accepts a caller-selected local tokenizer. Only the
   tokenization operation writes a new workspace file, requires explicit
   submission, and uses write permission; split planning, adapter allocation,
   score comparison, and measured-trial ranking are read-only.
3. Estimators report assumptions and unknown budgets instead of claiming a
   hardware fit. Adapter-state estimates exclude base weights, activations,
   kernels, and allocator fragmentation.
4. Configuration search is bounded and receives an evaluator callback. Product
   surfaces can rank caller-measured trials but do not silently start training
   or benchmark runs.
5. Compute scheduling requires explicit per-device capacity and reservation
   inputs. The synchronous core wrapper holds the reservation through a local
   fine-tuning run; it does not infer the selected backend or actual memory use.
6. Dataset split manifests return row indexes and hashes. They do not contain
   source values or create split files. Tokenized JSONL is not yet a direct
   input format for the fine-tuning worker.

## Verification gaps

- Physical CUDA, ROCm, and Intel XPU runs remain unverified. Local M4 Pro MPS
  adapter and synthetic fine-tuning smokes are recorded in the task ledger.
- Training memory estimates have not been calibrated against measured
  allocations across model families and accelerator backends.
- Search definitions/results are in-memory and caller-evaluated; persisted
  sweeps and KRIYA-owned trial execution are not implemented.
- Split manifests are not persisted or materialized as train/validation/test
  files.
- The compute scheduler is not connected to the CLI, HTTP API, MCP, SDK,
  Control Center, or inference runners. Its queue is process-local and relies
  on caller-declared advisory budgets.
