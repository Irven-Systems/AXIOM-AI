import { readFile } from "node:fs/promises";
import { expect, test } from "@playwright/test";
import { ensureAuthenticated } from "./helpers/auth";

const evaluationReport = {
  metric_schema_version: 1,
  evaluation_type: "offline_text_metrics",
  path: "evaluation.jsonl",
  file_name: "evaluation.jsonl",
  dataset_manifest: {
    sha256: "a".repeat(64),
    partial_sha256: null,
    bytes_hashed: 128,
    file_size_bytes: 128,
    full_content_hashed: true,
  },
  fields: { prediction: "prediction", reference: "reference", split: null, selected_split: null, slice: "cohort", slice_minimum_samples: 2 },
  counts: {
    lines_scanned: 4,
    valid_samples: 4,
    invalid_json_rows: 0,
    non_object_rows: 0,
    overlong_rows: 0,
    missing_value_rows: 0,
    non_string_value_rows: 0,
    filtered_split_rows: 0,
    slice_unavailable_rows: 0,
    slice_overflow_rows: 0,
  },
  slices: {
    enabled: true,
    field: "cohort",
    max_groups: 20,
    selection_method: "lowest_sha256_category_ids",
    minimum_group_samples: 2,
    suppressed_groups: 1,
    suppressed_group_rows: 1,
    coverage: { total_valid_rows: 4, reported_group_rows: 3, suppressed_group_rows: 1, overflow_rows: 0, unavailable_rows: 0, reported_row_coverage: 3 / 4, classified_row_coverage: 1, source_scan_complete: true, scope: "complete_file" },
    groups: [{ id: "sha256:" + "c".repeat(64), samples: 3, metrics: {
      exact_match: 0.5,
      normalized_exact_match: 0.5,
      token_precision_micro: 0.75,
      token_recall_micro: 0.75,
      token_f1_micro: 0.75,
    }, bootstrap_confidence_intervals: {
      source_rows: 3,
      sampled_rows: 3,
      sample_cap: 256,
      sample_capped: false,
      metrics: {
        exact_match: { low: 0.2, high: 0.8 },
        normalized_exact_match: { low: 0.2, high: 0.8 },
        token_precision_micro: { low: 0.3, high: 0.9 },
        token_recall_micro: { low: 0.3, high: 0.9 },
        token_f1_micro: { low: 0.3, high: 0.85 },
      },
    } }],
    identifiers_hashed: true,
    raw_values_returned: false,
  },
  metrics: {
    exact_match: 0.5,
    normalized_exact_match: 0.5,
    token_precision_micro: 0.75,
    token_recall_micro: 0.75,
    token_f1_micro: 0.75,
  },
    confidence_intervals: {
      confidence_level: 0.95,
      method: "Wilson score interval",
      exact_match: { low: 0.1, high: 0.9 },
      normalized_exact_match: { low: 0.1, high: 0.9 },
    },
  bootstrap_confidence_intervals: {
    method: "nonparametric_percentile_bootstrap",
    confidence_level: 0.95,
    replicates: 200,
    seed: "0".repeat(64),
    resampling_unit: "evaluated JSONL row",
    assumptions: "Rows are treated as independent and exchangeable within the reported population.",
    scope: "complete_file",
    aggregate: {
      source_rows: 4,
      sampled_rows: 4,
      sample_cap: 2048,
      sample_capped: false,
      metrics: {
        exact_match: { low: 0.25, high: 0.75 },
        normalized_exact_match: { low: 0.25, high: 0.75 },
        token_precision_micro: { low: 0.3, high: 0.9 },
        token_recall_micro: { low: 0.3, high: 0.9 },
        token_f1_micro: { low: 0.3, high: 0.85 },
      },
    },
  },
  truncated: false,
  truncation_reasons: [],
  limits: { max_bytes: 67108864, max_rows: 100000, max_line_bytes: 1048576 },
  privacy: { raw_values_returned: false, raw_values_persisted: false },
};

test("evaluation form submits selected fields and displays persisted aggregate results", async ({ page }) => {
  await ensureAuthenticated(page);
  let runs: Array<Record<string, unknown>> = [];
  let submitted: Record<string, unknown> | null = null;

  await page.route("**/api/workspace/datasets*", (route) =>
    route.fulfill({ json: { datasets: [{ path: "evaluation.jsonl", size_bytes: 128 }] } }),
  );
  const savedExperiments = [
    { id: "11111111111111111111111111111111", name: "Baseline snapshot", parameter_billions: 7,
      requested_method: "qlora", plan: { method: "qlora", precision: "bf16" }, hardware: { gpu_name: "Test GPU" },
      created_at: "2026-10-19T00:00:00Z", tags: [] },
    { id: "22222222222222222222222222222222", name: "Candidate snapshot", parameter_billions: 7,
      requested_method: "lora", plan: { method: "lora", precision: "bf16" }, hardware: { gpu_name: "Test GPU" },
      created_at: "2026-10-19T00:00:00Z", tags: [] },
  ];
  await page.route("**/api/workspace/experiments*", (route) =>
    route.fulfill({ json: { experiments: savedExperiments, total: savedExperiments.length, limit: 20, offset: 0, has_more: false } }),
  );
  await page.route("**/api/evaluation/runs*", async (route) => {
    if (route.request().method() === "GET") {
      await route.fulfill({ json: { runs, total: runs.length, limit: 20, offset: 0, has_more: false } });
      return;
    }
    submitted = route.request().postDataJSON() as Record<string, unknown>;
    const run = {
      schema_version: 1,
      id: "evaluation-1",
      name: "evaluation offline evaluation",
      created_at: "2026-10-19T00:00:00Z",
      model_label: null,
      baseline: false,
      comparison: null,
      status: "complete",
      execution_status: "precomputed_outputs_only",
      output_manifest: { format: "application/vnd.kriya.evaluation-report+json;version=1", sha256: "b".repeat(64), bytes: 500 },
      report: evaluationReport,
    };
    runs = [run];
    await route.fulfill({ status: 201, json: { run } });
  });

  await page.goto("/?page=evaluation");
  await expect(page.getByLabel("JSONL dataset").first()).toHaveValue("evaluation.jsonl");
  await page.getByLabel("Prediction field").fill("prediction");
  await page.getByLabel("Reference field").fill("reference");
  await page.getByLabel("Evaluation slice field").fill("cohort");
  await page.getByLabel("Minimum evaluation slice samples").fill("2");
  await page.getByLabel("Link to saved experiment").selectOption("11111111111111111111111111111111");
  await page.getByRole("button", { name: "Run offline evaluation" }).click();

  await expect.poll(() => submitted).not.toBeNull();
  expect(submitted).toMatchObject({
    path: "evaluation.jsonl",
    prediction_field: "prediction",
    reference_field: "reference",
    slice_field: "cohort",
    max_slices: 20,
    min_slice_samples: 2,
    baseline: false,
    experiment_id: "11111111111111111111111111111111",
  });
  await expect(page.getByText(/4 samples · exact 0.500/)).toBeVisible();
  await expect(page.getByText("Precomputed outputs only", { exact: true })).toBeVisible();
  await expect(page.getByText(/Slice aggregates · sha256:cccccccccccc n=3 token F1=0.750/)).toBeVisible();
  await expect(page.getByText(/1 small groups suppressed · 75.0% visible-row coverage/)).toBeVisible();
  await expect(page.getByText(/Bootstrap 95% row intervals · exact 0.250–0.750 · token F1 0.300–0.850/)).toBeVisible();

  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "Export evaluation offline evaluation report as JSON" }).click(),
  ]);
  expect(download.suggestedFilename()).toBe("kriya-evaluation-evaluation-1.json");
  const exported = JSON.parse(await readFile((await download.path()) as string, "utf8"));
  expect(exported).toMatchObject({
    id: "evaluation-1",
    report: { privacy: { raw_values_returned: false, raw_values_persisted: false } },
  });
  expect(JSON.stringify(exported)).not.toContain("PRIVATE_PREDICTION_TEXT");
});


test("calibration evaluation validates probability fields and displays aggregate calibration metrics", async ({ page }) => {
  await ensureAuthenticated(page);
  let submitted: Record<string, unknown> | null = null;
  const calibrationReport = {
    metric_schema_version: 1,
    evaluation_type: "offline_probability_calibration",
    path: "calibration.jsonl",
    file_name: "calibration.jsonl",
    dataset_manifest: {
      sha256: "e".repeat(64),
      partial_sha256: null,
      bytes_hashed: 512,
      file_size_bytes: 512,
      full_content_hashed: true,
    },
    fields: {
      example_id: "example_id",
      label: "label",
      probabilities: "probabilities",
    },
    counts: {
      lines_scanned: 3,
      examples_evaluated: 3,
      classes: 2,
      correct_predictions: 3,
    },
    metrics: {
      accuracy: 1,
      brier_score: 0.14,
      log_loss: 0.27977655,
      expected_calibration_error: 0.23333333,
    },
    calibration_bins: [
      {
        index: 0,
        lower_bound: 0,
        upper_bound: 0.5,
        upper_inclusive: false,
        count: 0,
        average_confidence: null,
        accuracy: null,
        absolute_gap: null,
      },
      {
        index: 1,
        lower_bound: 0.5,
        upper_bound: 1,
        upper_inclusive: true,
        count: 3,
        average_confidence: 0.76666667,
        accuracy: 1,
        absolute_gap: 0.23333333,
      },
    ],
    configuration: {
      bin_count: 2,
      probability_sum_tolerance: 1e-6,
      log_loss_probability_floor: 1e-15,
      brier_definition: "mean of the sum of squared one-hot multiclass probability errors",
      ece_definition: "top-label expected calibration error using equal-width confidence bins",
      tie_break: "lexicographically smallest class label",
    },
    truncated: false,
    truncation_reasons: [],
    limits: {
      max_bytes: 67108864,
      max_rows: 100000,
      max_line_bytes: 1048576,
      max_classes: 100,
      max_class_label_characters: 128,
      max_example_id_characters: 128,
    },
    privacy: {
      example_ids_returned: false,
      class_labels_returned: false,
      true_labels_returned: false,
      probability_vectors_returned: false,
      raw_values_persisted: false,
    },
    scope_note: "Calibration metrics are computed from supplied probability vectors; no classifier is executed.",
  };
  await page.route("**/api/workspace/datasets*", (route) =>
    route.fulfill({ json: { datasets: [{ path: "calibration.jsonl", size_bytes: 512 }] } }),
  );
  await page.route("**/api/workspace/experiments*", (route) =>
    route.fulfill({ json: { experiments: [], total: 0, limit: 20, offset: 0, has_more: false } }),
  );
  await page.route("**/api/evaluation/runs*", (route) =>
    route.fulfill({ json: { runs: [], total: 0, limit: 20, offset: 0, has_more: false } }),
  );
  await page.route("**/api/evaluation/calibration", async (route) => {
    submitted = route.request().postDataJSON() as Record<string, unknown>;
    await route.fulfill({ json: { report: calibrationReport } });
  });

  await page.goto("/?page=evaluation");
  await page.getByLabel("Calibration JSONL dataset").selectOption("calibration.jsonl");
  await page.getByLabel("Calibration example ID field").fill("example_id");
  await page.getByLabel("Calibration label field").fill("label");
  await page.getByLabel("Calibration probability field").fill("probabilities");
  await page.getByLabel("Calibration bin count").fill("2");
  await page.getByRole("button", { name: "Run calibration evaluation" }).click();

  await expect.poll(() => submitted).not.toBeNull();
  expect(submitted).toMatchObject({
    path: "calibration.jsonl",
    example_id_field: "example_id",
    label_field: "label",
    probabilities_field: "probabilities",
    bins: 2,
  });
  await expect(page.getByText("Calibration evaluation · 3 examples · 2 classes")).toBeVisible();
  await expect(page.getByRole("columnheader", { name: "Accuracy", exact: true })).toBeVisible();
  await expect(page.getByText("Brier score", { exact: true })).toBeVisible();
  await expect(page.getByText("Log loss", { exact: true })).toBeVisible();
  await expect(page.getByText("Top-label ECE", { exact: true })).toBeVisible();
  await expect(page.locator("table.data-table tbody tr").last()).toContainText("0.767");
  await expect(page.locator("table.data-table tbody tr").last()).toContainText("1.000");
  await expect(page.getByText(/No classifier runs/)).toBeVisible();
});


test("ranking evaluation submits graded judgments and displays Recall, MRR, MAP and nDCG", async ({ page }) => {
  await ensureAuthenticated(page);
  let submitted: Record<string, unknown> | null = null;
  const rankingReport = {
    metric_schema_version: 1,
    evaluation_type: "offline_ranking_metrics",
    path: "ranking.jsonl",
    file_name: "ranking.jsonl",
    dataset_manifest: {
      sha256: "d".repeat(64),
      partial_sha256: null,
      bytes_hashed: 512,
      file_size_bytes: 512,
      full_content_hashed: true,
    },
    fields: {
      query_id: "query_id",
      ranked_document_ids: "ranked_document_ids",
      relevance: "relevance",
    },
    counts: { lines_scanned: 2, queries_evaluated: 2 },
    cutoffs: [1, 3],
    metrics_at_k: {
      "1": { "recall@1": 0.5, "mrr@1": 0.5, "map@1": 0.5, "ndcg@1": 0.5 },
      "3": { "recall@3": 0.833, "mrr@3": 0.75, "map@3": 0.694, "ndcg@3": 0.623 },
    },
    truncated: false,
    truncation_reasons: [],
    limits: {
      max_bytes: 67108864,
      max_rows: 100000,
      max_line_bytes: 1048576,
      max_ranked_documents_per_query: 1000,
      max_relevance_documents_per_query: 1000,
      max_relevance_grade: 4,
    },
    privacy: {
      query_ids_returned: false,
      document_ids_returned: false,
      relevance_judgments_returned: false,
      raw_values_persisted: false,
    },
    scope_note: "Macro-averaged offline ranking metrics over the evaluated JSONL queries.",
  };
  await page.route("**/api/workspace/datasets*", (route) =>
    route.fulfill({ json: { datasets: [{ path: "ranking.jsonl", size_bytes: 512 }] } }),
  );
  await page.route("**/api/workspace/experiments*", (route) =>
    route.fulfill({ json: { experiments: [], total: 0, limit: 20, offset: 0, has_more: false } }),
  );
  await page.route("**/api/evaluation/runs*", (route) =>
    route.fulfill({ json: { runs: [], total: 0, limit: 20, offset: 0, has_more: false } }),
  );
  await page.route("**/api/evaluation/ranking", async (route) => {
    submitted = route.request().postDataJSON() as Record<string, unknown>;
    await route.fulfill({ json: { report: rankingReport } });
  });

  await page.goto("/?page=evaluation");
  await page.getByLabel("Ranking JSONL dataset").selectOption("ranking.jsonl");
  await page.getByLabel("Ranking query ID field").fill("query_id");
  await page.getByLabel("Ranked document IDs field").fill("ranked_document_ids");
  await page.getByLabel("Graded relevance map field").fill("relevance");
  await page.getByLabel("Ranking cutoffs").fill("1,3");
  await page.getByRole("button", { name: "Run ranking evaluation" }).click();

  await expect.poll(() => submitted).not.toBeNull();
  expect(submitted).toMatchObject({
    path: "ranking.jsonl",
    query_id_field: "query_id",
    ranked_ids_field: "ranked_document_ids",
    relevance_field: "relevance",
    ks: [1, 3],
  });
  await expect(page.getByText("Ranking evaluation · 2 queries")).toBeVisible();
  await expect(page.locator("table.data-table tbody tr").first()).toContainText("0.500");
  await expect(page.locator("table.data-table tbody tr").nth(1)).toContainText("0.833");
  await expect(page.getByText(/aggregate-only output/i)).toBeVisible();
});


test("evaluation compares repeated experiment results and reports sample-size limits", async ({ page }) => {
  await ensureAuthenticated(page);
  const experiments = [
    { id: "11111111111111111111111111111111", name: "Baseline snapshot", parameter_billions: 7,
      requested_method: "qlora", plan: { method: "qlora", precision: "bf16" }, hardware: { gpu_name: "Test GPU" },
      created_at: "2026-10-19T00:00:00Z", tags: [] },
    { id: "22222222222222222222222222222222", name: "Candidate snapshot", parameter_billions: 7,
      requested_method: "lora", plan: { method: "lora", precision: "bf16" }, hardware: { gpu_name: "Test GPU" },
      created_at: "2026-10-19T00:00:00Z", tags: [] },
  ];
  let comparisonPayload: Record<string, unknown> | null = null;
  await page.route("**/api/workspace/datasets*", (route) =>
    route.fulfill({ json: { datasets: [], total: 0, limit: 500, offset: 0, has_more: false } }),
  );
  await page.route("**/api/workspace/experiments*", (route) =>
    route.fulfill({ json: { experiments, total: 2, limit: 20, offset: 0, has_more: false } }),
  );
  await page.route("**/api/evaluation/runs*", (route) =>
    route.fulfill({ json: { runs: [], total: 0, limit: 20, offset: 0, has_more: false } }),
  );
  await page.route("**/api/evaluation/experiment-comparisons", async (route) => {
    comparisonPayload = route.request().postDataJSON() as Record<string, unknown>;
    await route.fulfill({ json: { comparison: {
      schema_version: 1,
      comparison_type: "kriya-repeated-offline-evaluation",
      metric: "exact_match",
      corpus: { comparison_corpus_sha256: "a".repeat(64), reference_field: "reference",
        split_field: null, selected_split: null, slice_field: null, sample_count: 3 },
      baseline: { experiment_id: experiments[0].id, experiment_name: experiments[0].name,
        plan_fingerprint: "b".repeat(64), replicate_count: 2, excluded_incomplete_count: 0,
        mean: 0.9, sample_standard_deviation: 0.05, minimum: 0.85, maximum: 0.95, run_ids: ["b1", "b2"] },
      candidate: { experiment_id: experiments[1].id, experiment_name: experiments[1].name,
        plan_fingerprint: "c".repeat(64), replicate_count: 2, excluded_incomplete_count: 0,
        mean: 0.8, sample_standard_deviation: 0.04, minimum: 0.76, maximum: 0.84, run_ids: ["c1", "c2"] },
      difference: { candidate_minus_baseline_mean: -0.1, direction: "regressed" },
      statistical_test: { method: "Welch two-sided unequal-variance t-test", status: "computed",
        minimum_replicates_per_group: 2, t_statistic: -2.4, degrees_of_freedom: 1.9,
        p_value: 0.048, degenerate_zero_variance: false },
      generated_at: "2026-11-21T00:00:00Z",
      scope_note: "P-values assume independent repeated evaluation runs.",
    } } });
  });

  await page.goto("/?page=evaluation");
  await expect(page.getByLabel("Baseline experiment").locator("option", { hasText: "Baseline snapshot" })).toHaveCount(1);
  await page.getByLabel("Baseline experiment").selectOption(experiments[0].id);
  await page.getByLabel("Candidate experiment").selectOption(experiments[1].id);
  await page.getByLabel("Comparison metric").selectOption("exact_match");
  await page.getByRole("button", { name: "Compare saved experiments" }).click();

  await expect.poll(() => comparisonPayload).not.toBeNull();
  expect(comparisonPayload).toMatchObject({
    baseline_experiment_id: experiments[0].id,
    candidate_experiment_id: experiments[1].id,
    metric: "exact_match",
  });
  await expect(page.getByText("REGRESSED", { exact: true })).toBeVisible();
  await expect(page.getByText(/Welch two-sided p = 0.048000/)).toBeVisible();
  await expect(page.getByText(/2 complete replicates/).first()).toBeVisible();
});

test("evaluation distinguishes undefined zero-variance Welch results from insufficient replicates", async ({ page }) => {
  await ensureAuthenticated(page);
  const experiments = [
    { id: "11111111111111111111111111111111", name: "Stable baseline", parameter_billions: 7,
      requested_method: "qlora", plan: { method: "qlora", precision: "bf16" }, hardware: { gpu_name: "Test GPU" },
      created_at: "2026-10-19T00:00:00Z", tags: [] },
    { id: "22222222222222222222222222222222", name: "Stable candidate", parameter_billions: 7,
      requested_method: "lora", plan: { method: "lora", precision: "bf16" }, hardware: { gpu_name: "Test GPU" },
      created_at: "2026-10-19T00:00:00Z", tags: [] },
  ];
  const reason = "Both groups have zero within-group variance; a finite t statistic and inferential p-value are undefined.";
  await page.route("**/api/workspace/datasets*", (route) =>
    route.fulfill({ json: { datasets: [], total: 0, limit: 500, offset: 0, has_more: false } }),
  );
  await page.route("**/api/workspace/experiments*", (route) =>
    route.fulfill({ json: { experiments, total: 2, limit: 20, offset: 0, has_more: false } }),
  );
  await page.route("**/api/evaluation/runs*", (route) =>
    route.fulfill({ json: { runs: [], total: 0, limit: 20, offset: 0, has_more: false } }),
  );
  await page.route("**/api/evaluation/experiment-comparisons", (route) =>
    route.fulfill({ json: { comparison: {
      schema_version: 1,
      comparison_type: "kriya-repeated-offline-evaluation",
      metric: "exact_match",
      corpus: { comparison_corpus_sha256: "a".repeat(64), reference_field: "reference",
        split_field: null, selected_split: null, sample_count: 4 },
      baseline: { experiment_id: experiments[0].id, experiment_name: experiments[0].name,
        plan_fingerprint: "b".repeat(64), replicate_count: 3, excluded_incomplete_count: 0,
        mean: 0.5, sample_standard_deviation: 0, minimum: 0.5, maximum: 0.5, run_ids: ["b1", "b2", "b3"] },
      candidate: { experiment_id: experiments[1].id, experiment_name: experiments[1].name,
        plan_fingerprint: "c".repeat(64), replicate_count: 3, excluded_incomplete_count: 0,
        mean: 0.75, sample_standard_deviation: 0, minimum: 0.75, maximum: 0.75, run_ids: ["c1", "c2", "c3"] },
      difference: { candidate_minus_baseline_mean: 0.25, direction: "improved" },
      statistical_test: { method: "Welch two-sided unequal-variance t-test", status: "degenerate_zero_variance",
        minimum_replicates_per_group: 2, t_statistic: null, degrees_of_freedom: null,
        p_value: null, degenerate_zero_variance: true, note: reason },
      generated_at: "2026-11-21T00:00:00Z",
      scope_note: "Welch's test assumes independent repeated evaluation runs.",
    } } }),
  );

  await page.goto("/?page=evaluation");
  await page.getByLabel("Baseline experiment").selectOption(experiments[0].id);
  await page.getByLabel("Candidate experiment").selectOption(experiments[1].id);
  await page.getByLabel("Comparison metric").selectOption("exact_match");
  await page.getByRole("button", { name: "Compare saved experiments" }).click();

  await expect(page.getByText("Welch test undefined: " + reason, { exact: true })).toBeVisible();
  await expect(page.getByText("Welch test unavailable: at least two complete replicates per experiment are required.", { exact: true })).toHaveCount(0);
});
