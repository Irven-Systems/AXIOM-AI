import { expect, test } from "@playwright/test";
import { ensureAuthenticated } from "./helpers/auth";

test("Training page starts and displays one autonomous experiment", async ({ page }) => {
  let submittedRequest: Record<string, unknown> | undefined;
  const experiment = {
    id: "auto-e2e-1",
    status: "completed",
    version: 4,
    selected_trial_id: "trial-2",
    selected_config: { lora_rank: 8, learning_rate: 0.0003 },
    selected_validation_metrics: { quality_score: 0.81 },
    held_out_test_metrics: { quality_score: 0.77, scored_tokens: 24 },
    candidate_count: 2,
    pareto_trial_ids: ["trial-2"],
    resource_budget: {
      elapsed_seconds: 40,
      measured_training_seconds: 30,
      search_and_evaluation_overhead_seconds: 10,
      memory_estimate: { estimated_peak_bytes: 512 * 1024 ** 2, calibration_status: "uncalibrated_or_unavailable" },
    },
    compute_admission: {
      mode: "durable_local_lease",
      admitted: true,
      trainer_backend: "cuda",
      device_id: "cuda:0",
      reservation_bytes: 512 * 1024 ** 2,
    },
    artifact_path: "outputs/kriya-auto/auto-e2e-1",
    artifact_sha256: { "adapter_config.json": "a".repeat(64) },
    trials: [{
      id: "trial-2",
      status: "completed",
      config: { lora_rank: 8, learning_rate: 0.0003 },
      metrics: { quality_score: 0.81, tokens_per_second: 14.2 },
      is_pareto: true,
      decision_reason: "Selected by measured validation objective and resource cost.",
      selection_status: "selected",
    }],
  };

  await ensureAuthenticated(page);
  await page.route("**/api/fine-tuning/**", async (route) => {
    const { pathname } = new URL(route.request().url());
    if (pathname.endsWith("/runtime")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({
        backend: "transformers-peft-local-lora",
        can_start: true,
        packages: { torch: true, transformers: true, peft: true, accelerate: true },
        model_loading: "local_files_only",
        scope_note: "Local model only.",
      }) });
      return;
    }
    if (pathname.endsWith("/jobs")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ jobs: [], total: 0, limit: 10, offset: 0, has_more: false }) });
      return;
    }
    await route.continue();
  });
  await page.route("**/api/autonomous-experiments", async (route) => {
    if (route.request().method() !== "POST") {
      await route.continue();
      return;
    }
    submittedRequest = route.request().postDataJSON() as Record<string, unknown>;
    await route.fulfill({ status: 202, contentType: "application/json", body: JSON.stringify({ experiment }) });
  });

  await page.goto("/?page=training");
  await expect(page.getByRole("heading", { name: "Autonomous training" })).toBeVisible();
  await page.getByLabel("Workspace model path").fill("models/qwen");
  await page.getByLabel("Workspace JSONL dataset").fill("data/train.jsonl");
  await page.getByLabel("Time budget (minutes)").fill("30");
  await page.getByLabel("Maximum steps per promoted candidate").fill("12");
  await page.getByLabel("Maximum candidate trials").fill("4");
  await page.getByLabel("Autonomous sequence length").fill("128");
  await page.getByLabel("Dataset text field").fill("text");
  await page.getByLabel("Deterministic seed").fill("1729");
  await page.getByRole("button", { name: "Start autonomous search" }).click();

  await expect.poll(() => submittedRequest).toMatchObject({
    model_path: "models/qwen",
    dataset_path: "data/train.jsonl",
    time_budget_seconds: 1800,
    max_steps: 12,
    max_trials: 4,
    sequence_length: 128,
  });
  await expect(page.getByText("Search completed · adapter outputs/kriya-auto/auto-e2e-1")).toBeVisible();
  await expect(page.getByText("durable lease active · cuda:0 · 0.50 GiB reserved")).toBeVisible();
  await expect(page.getByText("Held-out quality score")).toBeVisible();
  await expect(page.getByText("SELECTED", { exact: true })).toBeVisible();
  await expect(page.getByText("PARETO", { exact: true })).toBeVisible();
  await expect(page.getByText(/adapter_config\.json: a{64}/)).toBeVisible();
});
