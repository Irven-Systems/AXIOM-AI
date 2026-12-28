import assert from "node:assert/strict";
import test from "node:test";

import {
  KriyaAPIError,
  KriyaClient,
  KriyaConfigurationError,
  KriyaNetworkError,
} from "../dist/index.js";

function jsonResponse(value, status = 200, headers = {}) {
  return new Response(JSON.stringify(value), {
    status,
    headers: { "content-type": "application/json", ...headers },
  });
}

test("sends bearer, workspace and request ID headers on every request", async () => {
  const requests = [];
  const fetchImpl = async (input, init = {}) => {
    requests.push({ url: new URL(input.toString()), init, headers: new Headers(init.headers) });
    return jsonResponse({ status: "ok", version: "test" }, 200, { "x-request-id": "server-id" });
  };
  const client = new KriyaClient({
    baseUrl: "http://127.0.0.1:40507",
    token: "read-token",
    workspaceId: "ws-123",
    headers: { "X-SDK-Test": "typescript" },
    fetchImpl,
  });

  const health = await client.health();
  assert.equal(health.status, "ok");
  assert.equal(requests.length, 1);
  assert.equal(requests[0].headers.get("authorization"), "Bearer read-token");
  assert.equal(requests[0].headers.get("x-kriya-workspace-id"), "ws-123");
  assert.equal(requests[0].headers.get("x-sdk-test"), "typescript");
  assert.match(requests[0].headers.get("x-request-id"), /^[a-f0-9]{32}$/);
  assert.equal(requests[0].init.redirect, "error");
  client.close();
});

test("serializes query parameters and JSON request bodies", async () => {
  const requests = [];
  const client = new KriyaClient({
    fetchImpl: async (input, init = {}) => {
      requests.push({ url: new URL(input.toString()), init, headers: new Headers(init.headers) });
      return jsonResponse({ workspace: { id: "ws-new", name: "Restored" } }, 201);
    },
  });

  await client.models({ limit: 15, offset: 2, search: "qwen 3" });
  const modelQuery = requests[0].url.searchParams;
  assert.equal(modelQuery.get("limit"), "15");
  assert.equal(modelQuery.get("offset"), "2");
  assert.equal(modelQuery.get("search"), "qwen 3");

  await client.createWorkspace("Research workspace");
  assert.equal(requests[1].headers.get("content-type"), "application/json");
  assert.deepEqual(JSON.parse(requests[1].init.body), { name: "Research workspace" });
  client.close();
});

test("converts KRIYA error envelopes into typed errors", async () => {
  const client = new KriyaClient({
    fetchImpl: async () => jsonResponse({
      request_id: "from-body",
      error: {
        code: "workspace_not_found",
        message: "Workspace not found.",
        details: { workspace_id: "missing" },
      },
    }, 404, { "x-request-id": "from-header" }),
  });

  await assert.rejects(
    () => client.health(),
    (error) => {
      assert.ok(error instanceof KriyaAPIError);
      assert.equal(error.statusCode, 404);
      assert.equal(error.code, "workspace_not_found");
      assert.equal(error.requestId, "from-header");
      assert.deepEqual(error.details, { workspace_id: "missing" });
      return true;
    },
  );
  client.close();
});

test("restores ZIP data and downloads workspace backups as bytes", async () => {
  const requests = [];
  const archive = new Blob(["PK\x03\x04archive"], { type: "application/zip" });
  const client = new KriyaClient({
    fetchImpl: async (input, init = {}) => {
      const url = new URL(input.toString());
      requests.push({ url, init, headers: new Headers(init.headers) });
      if (url.pathname.endsWith("/backup")) return new Response(new Uint8Array([80, 75, 3, 4]));
      return jsonResponse({
        schema_version: 1,
        workspace: { id: "ws-restored", name: url.searchParams.get("name") },
        backup: { integrity: "verified" },
        scope_note: "new workspace",
      }, 201);
    },
  });

  const downloaded = await client.downloadWorkspaceBackup("ws-source");
  assert.deepEqual([...downloaded], [80, 75, 3, 4]);
  const restored = await client.restoreWorkspaceBackup(archive, "Restored workspace");
  assert.equal(restored.workspace.id, "ws-restored");
  assert.equal(requests[1].url.searchParams.get("name"), "Restored workspace");
  assert.equal(requests[1].headers.get("content-type"), "application/zip");
  assert.ok(requests[1].init.body instanceof Blob);
  assert.equal(await requests[1].init.body.text(), await archive.text());
  assert.equal(requests[1].init.signal instanceof AbortSignal, true);
  client.close();
});

test("exposes workspace backup response bodies as a streaming reader", async () => {
  const client = new KriyaClient({
    fetchImpl: async () => new Response(
      new ReadableStream({
        start(controller) {
          controller.enqueue(new Uint8Array([80, 75]));
          controller.enqueue(new Uint8Array([3, 4]));
          controller.close();
        },
      }),
      { status: 200, headers: { "content-type": "application/zip" } },
    ),
  });
  const stream = await client.downloadWorkspaceBackupStream("ws-large");
  const reader = stream.getReader();
  const chunks = [];
  while (true) {
    const item = await reader.read();
    if (item.done) break;
    chunks.push(...item.value);
  }
  assert.deepEqual(chunks, [80, 75, 3, 4]);
  client.close();
});

test("rejects insecure remote origins, invalid paths and protected custom headers", async () => {
  assert.throws(() => new KriyaClient({ baseUrl: "http://api.example.com" }), KriyaConfigurationError);
  assert.throws(() => new KriyaClient({ baseUrl: "https://user:pass@example.com" }), KriyaConfigurationError);
  assert.throws(() => new KriyaClient({ headers: { Authorization: "override" } }), KriyaConfigurationError);
  const client = new KriyaClient();
  await assert.rejects(() => client.request("GET", "https://example.invalid/api/health"), KriyaConfigurationError);
  await assert.rejects(() => client.request("GET", "/api/../openapi.json"), KriyaConfigurationError);
  client.close();
});

test("does not retry failures and converts aborted requests into network errors", async () => {
  let calls = 0;
  const client = new KriyaClient({
    timeoutMs: 10,
    fetchImpl: async (_input, init = {}) => {
      calls += 1;
      return new Promise((_resolve, reject) => {
        init.signal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        }, { once: true });
      });
    },
  });

  await assert.rejects(() => client.health(), KriyaNetworkError);
  assert.equal(calls, 1);
  client.close();
});

test("keeps request timeouts active while streaming a large backup body", async () => {
  let fetchCalls = 0;
  const client = new KriyaClient({
    timeoutMs: 25,
    fetchImpl: async (_input, init = {}) => {
      fetchCalls += 1;
      const body = new ReadableStream({
        start(controller) {
          init.signal?.addEventListener("abort", () => {
            controller.error(new DOMException("Request aborted", "AbortError"));
          }, { once: true });
        },
      });
      return new Response(body, { status: 200, headers: { "content-type": "application/zip" } });
    },
  });
  const stream = await client.downloadWorkspaceBackupStream("ws-slow");
  const reader = stream.getReader();
  await assert.rejects(
    () => reader.read(),
    (error) => {
      assert.ok(error instanceof KriyaNetworkError);
      assert.match(error.message, /timed out/);
      return true;
    },
  );
  assert.equal(fetchCalls, 1);
  client.close();
});

test("rejects control characters in workspace names and duplicate headers", () => {
  assert.throws(
    () => new KriyaClient({ workspaceId: "ws\nheader" }),
    KriyaConfigurationError,
  );
  assert.throws(
    () => new KriyaClient({ headers: { "X-SDK": "one", "x-sdk": "two" } }),
    KriyaConfigurationError,
  );
  const client = new KriyaClient();
  assert.throws(() => client.createWorkspace("bad\nname"), KriyaConfigurationError);
  client.close();
});

test("refuses calls after close", async () => {
  const client = new KriyaClient();
  client.close();
  await assert.rejects(() => client.health(), KriyaConfigurationError);
});

test("exposes typed prediction-job start, history, status, cancellation and checkpoint resume", async () => {
  const requests = [];
  const jobId = "a".repeat(32);
  const client = new KriyaClient({
    fetchImpl: async (input, init = {}) => {
      const url = new URL(input.toString());
      requests.push({ url, init });
      if (init.method === "GET" && url.pathname === "/api/prediction-jobs") {
        return jsonResponse({ schema_version: 1, jobs: [{ id: jobId, status: "interrupted", resumable: true }], limit: 20 });
      }
      if (init.method === "GET" && url.pathname === `/api/prediction-jobs/${jobId}`) {
        return jsonResponse({ schema_version: 1, job: { id: jobId, status: "interrupted", resumable: true } });
      }
      if (url.pathname.endsWith("/resume")) {
        return jsonResponse({
          schema_version: 1,
          job: { id: jobId, status: "queued", resumption_count: 1 },
          scope: {
            dataset_fingerprint_verified: true,
            model_and_adapter_fingerprints_verified: true,
            checkpoint_identity_and_digest_verified: true,
            generation_configuration_fingerprint_verified: true,
            partial_output_published: false,
            prompts_returned: false,
            predictions_returned: false,
            generation_resumed_after_restart: true,
          },
        }, 202);
      }
      if (url.pathname.endsWith("/cancel")) {
        return jsonResponse({ schema_version: 1, job: { id: jobId, status: "cancelling" }, cancellation_accepted: true, note: "Cancellation requested." });
      }
      return jsonResponse({ schema_version: 1, job: { id: jobId, status: "queued" }, limits: {}, scope: {} }, 202);
    },
  });

  const page = await client.predictionJobs(12);
  const started = await client.startPredictionJob({
    model_path: "models/tiny",
    dataset_path: "data/eval.jsonl",
    output_path: "data/predictions.jsonl",
    max_new_tokens: 16,
    device: "cpu",
  });
  const shown = await client.predictionJob(jobId);
  const resumed = await client.resumePredictionJob(jobId);
  const cancelled = await client.cancelPredictionJob(jobId);

  assert.equal(page.jobs[0].resumable, true);
  assert.equal(started.job.status, "queued");
  assert.equal(shown.job.id, jobId);
  assert.equal(resumed.job.resumption_count, 1);
  assert.equal(resumed.scope.generation_configuration_fingerprint_verified, true);
  assert.equal(resumed.scope.generation_resumed_after_restart, true);
  assert.equal(resumed.scope.partial_output_published, false);
  assert.equal(cancelled.cancellation_accepted, true);
  assert.deepEqual(requests.map((item) => [item.init.method, item.url.pathname]), [
    ["GET", "/api/prediction-jobs"],
    ["POST", "/api/prediction-jobs"],
    ["GET", `/api/prediction-jobs/${jobId}`],
    ["POST", `/api/prediction-jobs/${jobId}/resume`],
    ["POST", `/api/prediction-jobs/${jobId}/cancel`],
  ]);
  assert.deepEqual(JSON.parse(requests[1].init.body), {
    model_path: "models/tiny",
    dataset_path: "data/eval.jsonl",
    output_path: "data/predictions.jsonl",
    max_new_tokens: 16,
    device: "cpu",
  });
  assert.equal(requests[3].init.body, null);
  assert.equal(requests[4].init.body, null);
  client.close();
});

test("validates prediction job identifiers and required local start paths", () => {
  const client = new KriyaClient();
  assert.throws(() => client.resumePredictionJob("../unsafe"), KriyaConfigurationError);
  assert.throws(
    () => client.startPredictionJob({ model_path: "", dataset_path: "data/eval.jsonl", output_path: "data/out.jsonl" }),
    KriyaConfigurationError,
  );
  assert.throws(
    () => client.startPredictionJob({
      model_path: "models/tiny",
      dataset_path: "data/eval.jsonl",
      output_path: "data/out.jsonl",
      unexpected: true,
    }),
    KriyaConfigurationError,
  );
  assert.throws(
    () => client.startPredictionJob({
      model_path: "models/tiny",
      dataset_path: "data/eval.jsonl",
      output_path: "data/out.jsonl",
      device: "cloud",
    }),
    KriyaConfigurationError,
  );
  assert.throws(
    () => client.startPredictionJob({
      model_path: "models/tiny",
      dataset_path: "data/eval.jsonl",
      output_path: "data/nested/out.jsonl",
    }),
    KriyaConfigurationError,
  );
  assert.throws(
    () => client.startPredictionJob({
      model_path: "models/tiny",
      dataset_path: "data/eval.jsonl",
      output_path: "data/out.jsonl",
      prediction_field: "prompt",
    }),
    KriyaConfigurationError,
  );
  assert.throws(
    () => client.startPredictionJob({
      model_path: "models/tiny",
      dataset_path: "data/eval.jsonl",
      output_path: "data/out.jsonl",
      device: "mps",
      precision: "bf16",
    }),
    KriyaConfigurationError,
  );
  client.close();
});




test("exposes read-only diagnostics, roadmap, runtime-trace and security operations", async () => {
  const requests = [];
  const client = new KriyaClient({
    fetchImpl: async (input, init = {}) => {
      const url = new URL(input.toString());
      requests.push({ url, init });
      if (url.pathname === "/api/diagnostics/workspace") return jsonResponse({ status: "healthy", checks: [] });
      if (url.pathname === "/api/diagnostics/roadmap") return jsonResponse({ status: "verified", deliverable_count: 190 });
      if (url.pathname === "/api/diagnostics/runtime-traces") return jsonResponse({ traces: [], total: 0 });
      if (url.pathname === "/api/security/audit") return jsonResponse({ schema_version: 1, checks: [] });
      if (url.pathname === "/api/security/sbom") return jsonResponse({ spdxVersion: "SPDX-2.3", packages: [] });
      return jsonResponse({ detail: "not found" }, 404);
    },
  });

  assert.equal((await client.workspaceDiagnostics()).status, "healthy");
  assert.equal((await client.roadmapAudit()).deliverable_count, 190);
  await client.runtimeTraces({ limit: 17, offset: 4, search: "engine" });
  assert.equal((await client.securityAudit()).schema_version, 1);
  assert.equal((await client.softwareBillOfMaterials()).spdxVersion, "SPDX-2.3");
  assert.equal(requests.length, 5);
  assert.deepEqual(
    requests.map(({ url, init }) => [init.method, url.pathname]),
    [
      ["GET", "/api/diagnostics/workspace"],
      ["GET", "/api/diagnostics/roadmap"],
      ["GET", "/api/diagnostics/runtime-traces"],
      ["GET", "/api/security/audit"],
      ["GET", "/api/security/sbom"],
    ],
  );
  assert.equal(requests[2].url.searchParams.get("limit"), "17");
  assert.equal(requests[2].url.searchParams.get("offset"), "4");
  assert.equal(requests[2].url.searchParams.get("search"), "engine");
  client.close();
});

test("bounds runtime-trace SDK query arguments before network requests", () => {
  const client = new KriyaClient();
  assert.throws(() => client.runtimeTraces({ limit: 0 }), KriyaConfigurationError);
  assert.throws(() => client.runtimeTraces({ limit: 201 }), KriyaConfigurationError);
  assert.throws(() => client.runtimeTraces({ offset: -1 }), KriyaConfigurationError);
  assert.throws(() => client.runtimeTraces({ offset: 201 }), KriyaConfigurationError);
  assert.throws(() => client.runtimeTraces({ search: "x".repeat(121) }), KriyaConfigurationError);
  client.close();
});

test("exposes typed dataset, adapter, paired-score and measured-trial intelligence operations", async () => {
  const requests = [];
  const client = new KriyaClient({
    fetchImpl: async (input, init = {}) => {
      const url = new URL(input.toString());
      requests.push({ url, init });
      if (url.pathname.endsWith("/dataset/splits")) return jsonResponse({ schema_version: 1, manifest: { row_count: 10, manifest_sha256: "a".repeat(64) }, scope: { files_written: false } });
      if (url.pathname.endsWith("/dataset/tokenize")) return jsonResponse({ schema_version: 1, operation: "tokenize-local-dataset", output_path: "data/tokens.jsonl", manifest: { prepared_rows: 10 }, scope: { output_overwritten: false } }, 201);
      if (url.pathname.endsWith("/adapters/allocate")) return jsonResponse({ schema_version: 1, plan: { status: "ready", selected_rank: 8, rank_estimates: [] } });
      if (url.pathname.endsWith("/evaluation/paired-scores")) return jsonResponse({ schema_version: 1, comparison: { row_count: 2, effect: { direction: "improved" } } });
      if (url.pathname.endsWith("/optimizer/rank-measured-trials")) return jsonResponse({ schema_version: 1, ranking: { status: "completed", evaluations: [] }, scope: { new_benchmark_runs: 0 } });
      return jsonResponse({ detail: "not found" }, 404);
    },
  });

  const split = await client.datasetSplitManifest({ schema_version: 1, path: "data/train.jsonl", seed: 7 });
  const tokenized = await client.tokenizeDataset({ schema_version: 1, source_path: "data/train.jsonl", tokenizer_path: "models/tokenizer", output_path: "data/train-tokens.jsonl" });
  const allocation = await client.allocateAdapter({ schema_version: 1, targets: [{ name: "q_proj", in_features: 4096, out_features: 4096 }], remaining_memory_bytes: 10_000_000 });
  const paired = await client.pairedScores({ schema_version: 1, baseline: [{ row_id: "r1", score: 0.1 }, { row_id: "r2", score: 0.2 }], candidate: [{ row_id: "r1", score: 0.2 }, { row_id: "r2", score: 0.3 }], metric: "accuracy" });
  const ranking = await client.rankMeasuredTrials({ schema_version: 1, trials: [{ config: { batch_size: 1 }, metrics: { quality_score: 0.8 } }] });

  assert.equal(split.manifest.row_count, 10);
  assert.equal(tokenized.output_path, "data/tokens.jsonl");
  assert.equal(allocation.plan.selected_rank, 8);
  assert.equal(paired.comparison.effect.direction, "improved");
  assert.equal(ranking.scope.new_benchmark_runs, 0);
  assert.deepEqual(requests.map(({ url }) => url.pathname), [
    "/api/intelligence/dataset/splits",
    "/api/intelligence/dataset/tokenize",
    "/api/intelligence/adapters/allocate",
    "/api/intelligence/evaluation/paired-scores",
    "/api/intelligence/optimizer/rank-measured-trials",
  ]);
  assert.equal(JSON.parse(requests[1].init.body).output_path, "data/train-tokens.jsonl");
  assert.equal(JSON.parse(requests[4].init.body).max_evaluations, 64);
  client.close();
});

test("validates intelligence SDK request bounds before sending", () => {
  const client = new KriyaClient();
  assert.throws(() => client.datasetSplitManifest({ schema_version: 1, path: "data/train.csv" }), KriyaConfigurationError);
  assert.throws(() => client.tokenizeDataset({ schema_version: 1, source_path: "data/train.jsonl", tokenizer_path: "models/tokenizer", output_path: "data/train.jsonl" }), KriyaConfigurationError);
  assert.throws(() => client.allocateAdapter({ schema_version: 1, targets: [{ name: "same", in_features: 4, out_features: 4 }, { name: "same", in_features: 8, out_features: 8 }] }), KriyaConfigurationError);
  assert.throws(() => client.pairedScores({ schema_version: 1, baseline: [{ row_id: "r1", score: 0 }, { row_id: "r2", score: 0 }], candidate: [{ row_id: "r1", score: 0 }, { row_id: "r3", score: 0 }], metric: "accuracy" }), KriyaConfigurationError);
  assert.throws(() => client.rankMeasuredTrials({ schema_version: 1, trials: [{ config: {}, metrics: { quality_score: 0.8 } }] }), KriyaConfigurationError);
  assert.throws(() => client.rankMeasuredTrials({ schema_version: 1, trials: Array.from({ length: 65 }, () => ({ config: { batch_size: 1 }, metrics: { quality_score: 0.8 } })) }), KriyaConfigurationError);
  assert.throws(() => client.rankMeasuredTrials({ schema_version: 1, trials: [{ config: Object.fromEntries(Array.from({ length: 33 }, (_, index) => [`key${index}`, index])), metrics: { quality_score: 0.8 } }] }), KriyaConfigurationError);
  assert.throws(() => client.rankMeasuredTrials({ schema_version: 1, trials: [{ config: { batch_size: 1 }, metrics: { accuracy: 0.8 } }] }), KriyaConfigurationError);
  assert.throws(() => client.rankMeasuredTrials({ schema_version: 1, trials: [{ config: { batch_size: 1 }, metrics: { quality_score: 0.8 } }, { config: { batch_size: 2 }, metrics: { quality_score: 0.9 } }], max_evaluations: 1 }), KriyaConfigurationError);
  client.close();
});

test("passes adaptive learning-rate settings through a typed fine-tuning start", async () => {
  const requests = [];
  const client = new KriyaClient({
    fetchImpl: async (input, init = {}) => {
      const url = new URL(input.toString());
      requests.push({ url, init });
      return jsonResponse({
        schema_version: 1,
        id: "b".repeat(32),
        status: "queued",
        config: {
          model_path: "models/base",
          dataset_path: "data/train.jsonl",
          output_dir: "runs/adapter",
          text_field: "text",
          max_steps: 20,
          sequence_length: 512,
          learning_rate: 0.0001,
          learning_rate_policy: "loss_plateau",
          learning_rate_factor: 0.5,
          learning_rate_patience: 3,
          minimum_learning_rate: 0.00001,
          learning_rate_improvement_threshold: 0.002,
          lora_rank: 8,
          checkpoint_interval: 5,
          output_policy: "empty",
        },
        completed_steps: 0,
        loss: null,
        error: null,
      }, 202);
    },
  });

  const started = await client.startFineTuningJob({
    model_path: "models/base",
    dataset_path: "data/train.jsonl",
    output_dir: "runs/adapter",
    learning_rate_policy: "loss_plateau",
    learning_rate_factor: 0.5,
    learning_rate_patience: 3,
    minimum_learning_rate: 0.00001,
    learning_rate_improvement_threshold: 0.002,
    checkpoint_interval: 5,
    output_policy: "empty",
  });

  assert.equal(started.config.learning_rate_policy, "loss_plateau");
  assert.equal(started.config.learning_rate_patience, 3);
  assert.equal(requests[0].url.pathname, "/api/fine-tuning/jobs");
  assert.deepEqual(JSON.parse(requests[0].init.body), {
    model_path: "models/base",
    dataset_path: "data/train.jsonl",
    output_dir: "runs/adapter",
    learning_rate_policy: "loss_plateau",
    learning_rate_factor: 0.5,
    learning_rate_patience: 3,
    minimum_learning_rate: 0.00001,
    learning_rate_improvement_threshold: 0.002,
    checkpoint_interval: 5,
    output_policy: "empty",
  });
  client.close();
});

test("rejects unsafe memory budgets, trial integers and invalid adaptive rates", () => {
  const client = new KriyaClient();
  assert.throws(() => client.allocateAdapter({
    schema_version: 1,
    targets: [{ name: "q_proj", in_features: 4, out_features: 4 }],
    remaining_memory_bytes: Number.MAX_SAFE_INTEGER + 1,
  }), KriyaConfigurationError);
  assert.throws(() => client.rankMeasuredTrials({
    schema_version: 1,
    trials: [{ config: { size: Number.MAX_SAFE_INTEGER + 1 }, metrics: { quality_score: 0.8 } }],
  }), KriyaConfigurationError);
  assert.throws(() => client.startFineTuningJob({
    model_path: "models/base",
    dataset_path: "data/train.jsonl",
    output_dir: "runs/adapter",
    learning_rate: 0.0001,
    learning_rate_policy: "loss_plateau",
    learning_rate_factor: 1,
  }), KriyaConfigurationError);
  assert.throws(() => client.startFineTuningJob({
    model_path: "models/base",
    dataset_path: "data/train.jsonl",
    output_dir: "runs/adapter",
    learning_rate: 0.0001,
    minimum_learning_rate: 0.0002,
  }), KriyaConfigurationError);
  client.close();
});

test("exposes typed autonomous experiment start, status, pause and resume", async () => {
  const requests = [];
  const experimentId = "e".repeat(32);
  const client = new KriyaClient({
    fetchImpl: async (input, init = {}) => {
      const url = new URL(input.toString());
      requests.push({ url, init });
      if (url.pathname === "/api/autonomous-experiments") {
        return jsonResponse({ experiment: { id: experimentId, status: "running", version: 1, candidate_count: 0, trials: [] } }, 202);
      }
      if (url.pathname.endsWith("/cancel")) {
        return jsonResponse({ experiment: { id: experimentId, status: "paused", version: 2, candidate_count: 2, trials: [] } }, 202);
      }
      if (url.pathname.endsWith("/resume")) {
        return jsonResponse({ experiment: { id: experimentId, status: "running", version: 3, candidate_count: 2, trials: [] } }, 202);
      }
      return jsonResponse({ experiment: { id: experimentId, status: "running", version: 1, candidate_count: 0, trials: [] } });
    },
  });
  const request = {
    model_path: "models/tiny-gpt2",
    dataset_path: "data/train.jsonl",
    output_dir: "outputs/auto-run",
    objective: "quality",
    time_budget_seconds: 1800,
    memory_budget_bytes: 2 * 1024 ** 3,
    max_steps: 8,
    max_trials: 4,
    sequence_length: 128,
    text_field: "content",
    seed: 123,
    experiment_id: experimentId,
  };

  const started = await client.startAutonomousExperiment(request);
  const status = await client.autonomousExperiment(experimentId);
  const paused = await client.cancelAutonomousExperiment(experimentId);
  const resumed = await client.resumeAutonomousExperiment(experimentId);

  assert.equal(started.experiment.id, experimentId);
  assert.equal(status.experiment.version, 1);
  assert.equal(paused.experiment.status, "paused");
  assert.equal(resumed.experiment.version, 3);
  assert.deepEqual(requests.map((item) => item.url.pathname), [
    "/api/autonomous-experiments",
    `/api/autonomous-experiments/${experimentId}`,
    `/api/autonomous-experiments/${experimentId}/cancel`,
    `/api/autonomous-experiments/${experimentId}/resume`,
  ]);
  assert.deepEqual(JSON.parse(requests[0].init.body), request);
  client.close();
});

test("rejects unsafe autonomous paths, budgets and experiment identifiers", () => {
  const client = new KriyaClient();
  const base = { model_path: "models/base", dataset_path: "data/train.jsonl" };
  assert.throws(() => client.startAutonomousExperiment({ ...base, model_path: "/tmp/model" }), KriyaConfigurationError);
  assert.throws(() => client.startAutonomousExperiment({ ...base, model_path: "~/model" }), KriyaConfigurationError);
  assert.throws(() => client.startAutonomousExperiment({ ...base, model_path: "C:/model" }), KriyaConfigurationError);
  assert.throws(() => client.startAutonomousExperiment({ ...base, model_path: " models/base" }), KriyaConfigurationError);
  assert.throws(() => client.startAutonomousExperiment({ ...base, dataset_path: "data/../secret.jsonl" }), KriyaConfigurationError);
  assert.throws(() => client.startAutonomousExperiment({ ...base, max_trials: 1 }), KriyaConfigurationError);
  assert.throws(() => client.startAutonomousExperiment({ ...base, time_budget_seconds: Number.MAX_SAFE_INTEGER + 1 }), KriyaConfigurationError);
  assert.throws(() => client.autonomousExperiment("bad/id"), KriyaConfigurationError);
  assert.throws(() => client.autonomousExperiment("a".repeat(65)), KriyaConfigurationError);
  assert.throws(() => client.autonomousExperiment("bad:id"), KriyaConfigurationError);
  client.close();
});
