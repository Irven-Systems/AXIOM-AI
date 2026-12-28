import { expect, test } from "@playwright/test";
import { ensureAuthenticated } from "./helpers/auth";

test("Control Center exposes explicit dataset intelligence choices and results", async ({ page }) => {
  await ensureAuthenticated(page);
  const requests: Array<{ path: string; body: Record<string, unknown> }> = [];
  await page.route("**/api/workspace/datasets**", (route) => route.fulfill({ json: {
    datasets: [{ path: "data/train.jsonl", size_bytes: 4096 }],
    total: 1,
    limit: 500,
    offset: 0,
    has_more: false,
    truncated: false,
    scan_limit: 5000,
    filters: { path: null, search: "" },
  } }));
  await page.route("**/api/intelligence/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    const body = route.request().postDataJSON() as Record<string, unknown>;
    requests.push({ path, body });
    if (path.endsWith("/dataset/splits")) {
      await route.fulfill({ json: { schema_version: 1, manifest: {
        schema_version: 1,
        algorithm: "kriya-deterministic-split-v1",
        seed: "42",
        source_sha256: "a".repeat(64),
        source_bytes: 4096,
        row_count: 10,
        blank_lines: 0,
        group_count: 10,
        strata_count: 1,
        ratios: { train: 0.8, validation: 0.1, test: 0.1 },
        splits: { train: { row_indices: [0, 1, 2, 3, 4, 5, 6, 7], row_count: 8 }, validation: { row_indices: [8], row_count: 1 }, test: { row_indices: [9], row_count: 1 } },
        leakage_checks: { exact_duplicate_rows_kept_together: true, explicit_group_field_used: false, group_field_sha256: null, label_field_used: false, label_field_sha256: null, cross_split_group_count: 0 },
        limits: { max_bytes: 4096, max_rows: 100, max_line_bytes: 1024 },
        manifest_sha256: "b".repeat(64),
      }, scope: { files_written: false, dataset_values_returned: false, model_loaded: false } } });
      return;
    }
    await route.fulfill({ status: 201, json: { schema_version: 1, operation: "tokenize-local-dataset", source_path: "data/train.jsonl", tokenizer_path: "models/tokenizer", output_path: "data/train-tokenized.jsonl", manifest: {
      schema_version: 1, algorithm: "kriya-tokenized-jsonl-v1", source_sha256: "a".repeat(64), source_bytes: 4096,
      source_rows: 10, blank_lines: 0, prepared_rows: 10, skipped_empty_text_rows: 0, output_sha256: "c".repeat(64),
      output_bytes: 8192, tokenizer_sha256: "d".repeat(64), text_field: "text", add_special_tokens: true,
      max_sequence_length: 4096, truncated_rows: 2, tokens: { total: 1200, minimum_per_row: 20, maximum_per_row: 128, p95_per_row: 128 },
      limits: { max_bytes: 4096, max_rows: 100, max_line_bytes: 1024, max_total_tokens: 16000000, max_output_bytes: 536870912 }, manifest_sha256: "e".repeat(64),
    }, scope: { network_accessed: false, remote_code_executed: false, model_weights_loaded: false, training_started: false, source_text_returned: false, output_overwritten: false } } });
  });

  await page.goto("/?page=datasets");
  await page.getByLabel("Dataset to split").selectOption("data/train.jsonl");
  await page.getByRole("button", { name: "Create split manifest" }).click();
  await expect(page.getByText(/Manifest SHA-256 ·/)).toBeVisible();
  await expect(page.getByText("8", { exact: true })).toBeVisible();
  expect(requests[0]).toEqual({
    path: "/api/intelligence/dataset/splits",
    body: { schema_version: 1, path: "data/train.jsonl", seed: "42", ratios: { train: 0.8, validation: 0.1, test: 0.1 }, max_bytes: 67108864, max_rows: 100000, max_line_bytes: 1048576 },
  });

  await page.getByLabel("Dataset to tokenize").selectOption("data/train.jsonl");
  await page.getByLabel("Local tokenizer directory").fill("models/tokenizer");
  await page.getByLabel("Tokenized dataset output path").fill("data/train-tokenized.jsonl");
  const createButton = page.getByRole("button", { name: "Create tokenized dataset" });
  await expect(createButton).toBeDisabled();
  await page.getByLabel("Confirm tokenized dataset file creation").check();
  await createButton.click();
  await expect(page.getByText(/data\/train-tokenized\.jsonl · 10 rows · 1,200 tokens/)).toBeVisible();
  expect(requests[1]).toEqual({
    path: "/api/intelligence/dataset/tokenize",
    body: { schema_version: 1, source_path: "data/train.jsonl", tokenizer_path: "models/tokenizer", output_path: "data/train-tokenized.jsonl", text_field: "text", max_sequence_length: 4096, max_bytes: 67108864, max_rows: 100000, max_line_bytes: 1048576 },
  });
});

test("training and evaluation intelligence use only caller-supplied planning data", async ({ page }) => {
  await ensureAuthenticated(page);
  const requests: Array<{ path: string; body: Record<string, unknown> }> = [];
  await page.route("**/api/intelligence/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    const body = route.request().postDataJSON() as Record<string, unknown>;
    requests.push({ path, body });
    if (path.endsWith("/adapters/allocate")) {
      await route.fulfill({ json: { schema_version: 1, plan: { status: "ready", selected_rank: 8, minimum_rank: 1, preferred_rank: 16, remaining_memory_bytes: 2147483648, target_names: ["q_proj"], rank_estimates: [{ rank: 8, trainable_parameters: 2097152, estimated_training_state_bytes: 31457280, fits_budget: true }], assumptions: ["Training-state estimate only."] } } });
      return;
    }
    if (path.endsWith("/optimizer/rank-measured-trials")) {
      await route.fulfill({ json: { schema_version: 1, ranking: { objective: "balanced", status: "completed", selected: { config: { batch_size: 2 }, metrics: { quality_score: 0.91, tokens_per_second: 15 }, feasible: true, constraint_failures: [], error: null, elapsed_seconds: 0, objective_score: 1 }, evaluations: [], candidate_count: 1, evaluation_budget: 1, elapsed_seconds: 0, cancellation_scope: "supplied data" }, scope: { measurements_supplied_by_caller: true, new_benchmark_runs: 0, training_started: false, inference_started: false } } });
      return;
    }
    await route.fulfill({ json: { schema_version: 1, comparison: { schema_version: 1, comparison_type: "paired-bootstrap-prediction-scores", metric: "token_f1_micro", higher_is_better: true, row_count: 2, baseline_mean: 0.75, candidate_mean: 0.785, effect: { kind: "mean_paired_difference", candidate_minus_baseline: 0.035, paired_difference_standard_deviation: 0.007071, standardized_mean_difference: 4.95, status: "computed", direction: "improved" }, confidence_interval: { level: 0.95, low: 0.03, high: 0.04, method: "paired percentile bootstrap over row IDs" }, bootstrap: { seed: 42, replicates: 1000, resampling_unit: "paired row ID", with_replacement: true, maximum_operations: 20000000 }, scope_note: "Aggregate only." } } });
  });

  await page.goto("/?page=training");
  await page.getByLabel("Adapter projection targets").fill('[{"name":"q_proj","in_features":4096,"out_features":4096,"copies":32}]');
  await page.getByLabel("Adapter-state budget in GiB").fill("2");
  await page.getByRole("button", { name: "Estimate adapter ranks" }).click();
  await expect(page.getByText("Recommended rank 8", { exact: true })).toBeVisible();
  const oversizedTrialSet = Array.from({ length: 65 }, (_, index) => ({ config: { batch_size: index + 1 }, metrics: { quality_score: 0.9 } }));
  await page.getByLabel("Measured configuration trials").fill(JSON.stringify(oversizedTrialSet));
  await page.getByRole("button", { name: "Rank measured trials" }).click();
  await expect(page.getByRole("alert").filter({ hasText: "1 to 64 measured trial objects" })).toBeVisible();
  expect(requests).toHaveLength(1);
  await page.getByLabel("Measured configuration trials").fill('[{"config":{"batch_size":2},"metrics":{"quality_score":0.91,"tokens_per_second":15}}]');
  await page.getByRole("button", { name: "Rank measured trials" }).click();
  await expect(page.getByText("Top supplied configuration", { exact: true })).toBeVisible();
  expect(requests[0].path).toBe("/api/intelligence/adapters/allocate");
  expect(requests[0].body).toMatchObject({ schema_version: 1, targets: [{ name: "q_proj", in_features: 4096, out_features: 4096, copies: 32 }], remaining_memory_bytes: 2147483648 });
  expect(requests[1].path).toBe("/api/intelligence/optimizer/rank-measured-trials");

  await page.goto("/?page=evaluation");
  await page.getByLabel("Baseline paired score rows").fill('[{"row_id":"r1","score":0.7},{"row_id":"r2","score":0.8}]');
  await page.getByLabel("Candidate paired score rows").fill('[{"row_id":"r1","score":0.75},{"row_id":"r2","score":0.82}]');
  await page.getByRole("button", { name: "Compare paired scores" }).click();
  await expect(page.getByText("Paired bootstrap ready", { exact: false })).toBeVisible();
  await expect(page.getByText("0.0350", { exact: true })).toBeVisible();
  expect(requests[2].path).toBe("/api/intelligence/evaluation/paired-scores");
  expect(requests[2].body).toMatchObject({ schema_version: 1, metric: "token_f1_micro", baseline: [{ row_id: "r1", score: 0.7 }, { row_id: "r2", score: 0.8 }], candidate: [{ row_id: "r1", score: 0.75 }, { row_id: "r2", score: 0.82 }] });
});
