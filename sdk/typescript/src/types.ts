/** JSON values accepted and returned by the KRIYA API. */
export type JSONPrimitive = string | number | boolean | null;
export type JSONValue = JSONPrimitive | JSONValue[] | { [key: string]: JSONValue };

export interface KriyaPredictionJobSummary {
  id: string;
  status: string;
  created_at?: string;
  started_at?: string | null;
  finished_at?: string | null;
  dataset_path?: string;
  output_path?: string;
  artifact_ready?: boolean;
  rows_total?: number;
  rows_completed?: number;
  resumable?: boolean;
  resumption_count?: number;
  error_code?: string | null;
  [key: string]: unknown;
}

export interface KriyaPredictionJobStartRequest {
  model_path: string;
  dataset_path: string;
  output_path: string;
  adapter_path?: string | null;
  prompt_field?: string;
  reference_field?: string;
  prediction_field?: string;
  max_new_tokens?: number;
  temperature?: number;
  seed?: number | null;
  device?: "auto" | "cpu" | "cuda" | "rocm" | "mps" | "xpu";
  precision?: "auto" | "fp32" | "fp16" | "bf16";
}

export interface KriyaPredictionJobPage {
  schema_version: 1;
  jobs: KriyaPredictionJobSummary[];
  limit: number;
  scope?: Record<string, unknown>;
}

export interface KriyaPredictionJobStatusResult {
  schema_version: 1;
  job: KriyaPredictionJobSummary;
}

export interface KriyaPredictionJobStartResult {
  schema_version: 1;
  job: KriyaPredictionJobSummary;
  limits?: Record<string, number>;
  scope?: Record<string, unknown>;
}

export interface KriyaPredictionJobCancelResult {
  schema_version: 1;
  job: KriyaPredictionJobSummary;
  cancellation_accepted: boolean;
  note?: string;
}

export interface KriyaPredictionJobResumeScope {
  dataset_fingerprint_verified: true;
  model_and_adapter_fingerprints_verified: true;
  checkpoint_identity_and_digest_verified: true;
  generation_configuration_fingerprint_verified: true;
  partial_output_published: false;
  prompts_returned: false;
  predictions_returned: false;
  generation_resumed_after_restart: true;
}

export interface KriyaPredictionJobResumeResult {
  schema_version: 1;
  job: KriyaPredictionJobSummary;
  scope: KriyaPredictionJobResumeScope;
}

export interface KriyaFineTuningStartRequest {
  model_path: string;
  dataset_path: string;
  output_dir: string;
  text_field?: string;
  max_steps?: number;
  sequence_length?: number;
  learning_rate?: number;
  learning_rate_policy?: "constant" | "loss_plateau";
  learning_rate_factor?: number;
  learning_rate_patience?: number;
  minimum_learning_rate?: number;
  learning_rate_improvement_threshold?: number;
  lora_rank?: number;
  checkpoint_interval?: number;
  output_policy?: "new" | "empty" | "resume";
}

export type KriyaFineTuningConfig = KriyaFineTuningStartRequest & {
  text_field: string;
  max_steps: number;
  sequence_length: number;
  learning_rate: number;
  learning_rate_policy: "constant" | "loss_plateau";
  learning_rate_factor: number;
  learning_rate_patience: number;
  minimum_learning_rate: number;
  learning_rate_improvement_threshold: number;
  lora_rank: number;
  checkpoint_interval: number;
  output_policy: "new" | "empty" | "resume";
};

export interface KriyaFineTuningJob {
  schema_version: 1;
  id: string;
  status: "queued" | "running" | "cancelling" | "finalizing" | "completed" | "cancelled" | "failed";
  config: KriyaFineTuningConfig;
  completed_steps: number;
  loss: number | null;
  error: string | null;
  logs?: string[];
  cancellation?: Record<string, unknown>;
  [key: string]: unknown;
}

export type KriyaAutonomousTrainingObjective = "accuracy" | "quality" | "speed" | "balanced";
export type KriyaAutonomousExperimentStatus = "created" | "queued" | "running" | "paused" | "completed" | "failed" | "cancelled";

export interface KriyaAutonomousExperimentStartRequest {
  model_path: string;
  dataset_path: string;
  output_dir?: string | null;
  objective?: KriyaAutonomousTrainingObjective;
  time_budget_seconds?: number;
  memory_budget_bytes?: number | null;
  max_steps?: number;
  max_trials?: number;
  sequence_length?: number;
  text_field?: string;
  seed?: number;
  experiment_id?: string;
}

export interface KriyaAutonomousMemoryMeasurement {
  device?: string;
  source?: string;
  peak_allocated_bytes?: number;
  peak_reserved_bytes?: number;
  device_used_bytes?: number;
  device_total_bytes?: number;
  process_peak_rss_bytes?: number;
  allocated_bytes_at_end?: number;
  driver_allocated_bytes_at_end?: number;
  device_source?: string;
}

export interface KriyaAutonomousExperimentCheckpointSummary {
  completed_steps?: number;
  device?: string;
  continued_from_existing?: boolean;
  state_sha256?: string;
}

export interface KriyaAutonomousExperimentStageSummary {
  fidelity_steps?: number;
  resumed?: boolean;
  validation_metrics?: Record<string, number>;
  training_measurements?: Record<string, number>;
  memory_measurement?: KriyaAutonomousMemoryMeasurement;
  checkpoint?: KriyaAutonomousExperimentCheckpointSummary;
}

export interface KriyaAutonomousExperimentTrialSummary {
  id?: string;
  status?: string;
  decision?: string;
  decision_reason?: string;
  is_pareto?: boolean;
  selection_status?: "selected" | "not_selected";
  search_selection?: KriyaAutonomousSearchDecisionSummary;
  config?: Record<string, string | number | boolean | null>;
  metrics?: Record<string, number>;
  fidelity_steps?: number;
  completed_steps?: number;
  artifact_path?: string;
  memory_measurement?: KriyaAutonomousMemoryMeasurement;
  stages?: KriyaAutonomousExperimentStageSummary[];
  [key: string]: unknown;
}

export interface KriyaAutonomousSearchDecisionSummary {
  trial_id?: string;
  method?: "grid_seed" | "max_distance" | "objective_ucb";
  objective?: "accuracy" | "quality" | "speed" | "balanced";
  observation_count?: number;
  predicted_utility?: number;
  predicted_uncertainty?: number;
}

export interface KriyaAutonomousExperimentSummary {
  id: string;
  status: KriyaAutonomousExperimentStatus;
  created_at?: string;
  updated_at?: string;
  started_at?: string | null;
  finished_at?: string | null;
  version: number;
  request?: Record<string, JSONValue>;
  selected_trial_id?: string | null;
  selected_config?: Record<string, JSONValue>;
  selected_validation_metrics?: Record<string, number>;
  held_out_test_metrics?: Record<string, number>;
  candidate_count?: number;
  pareto_trial_ids?: string[];
  search_decisions?: KriyaAutonomousSearchDecisionSummary[];
  compute_admission?: {
    mode?: string;
    admitted?: boolean;
    trainer_backend?: string;
    device_id?: string;
    measurement_scope?: string;
    measurement_source?: string;
    capacity_bytes?: number;
    free_bytes_at_preflight?: number;
    reservation_bytes?: number;
    lease_ttl_seconds?: number;
    reconciled_stale_leases?: number;
    shared_unified_memory?: boolean;
    stages?: Record<string, {
      admitted?: boolean;
      device_id?: string;
      reservation_bytes?: number;
      free_bytes_at_admission?: number;
      queue_position?: number;
      waited_ms?: number;
    }>;
  };
  resource_budget?: {
    time_budget_seconds?: number;
    elapsed_seconds?: number;
    measured_training_seconds?: number;
    search_and_evaluation_overhead_seconds?: number;
    memory_budget_bytes?: number;
    memory_estimate?: Record<string, string | number>;
  };
  artifact_path?: string | null;
  artifact_sha256?: Record<string, string>;
  trials?: KriyaAutonomousExperimentTrialSummary[];
  [key: string]: unknown;
}

export interface KriyaAutonomousExperimentResult {
  experiment: KriyaAutonomousExperimentSummary;
}

export interface KriyaDatasetSplitRatios {
  train: number;
  validation: number;
  test: number;
}

export interface KriyaDatasetSplitRequest {
  schema_version: 1;
  path: string;
  seed?: string | number;
  ratios?: KriyaDatasetSplitRatios;
  label_field?: string | null;
  group_field?: string | null;
  max_bytes?: number;
  max_rows?: number;
  max_line_bytes?: number;
}

export interface KriyaDatasetSplitManifest {
  schema_version: 1;
  algorithm: "kriya-deterministic-split-v1";
  seed: string;
  source_sha256: string;
  source_bytes: number;
  row_count: number;
  blank_lines: number;
  group_count: number;
  strata_count: number;
  ratios: KriyaDatasetSplitRatios;
  splits: Record<"train" | "validation" | "test", { row_indices: number[]; row_count: number }>;
  leakage_checks: {
    exact_duplicate_rows_kept_together: true;
    explicit_group_field_used: boolean;
    group_field_sha256: string | null;
    label_field_used: boolean;
    label_field_sha256: string | null;
    cross_split_group_count: 0;
  };
  limits: { max_bytes: number; max_rows: number; max_line_bytes: number };
  manifest_sha256: string;
}

export interface KriyaDatasetSplitResult {
  schema_version: 1;
  manifest: KriyaDatasetSplitManifest;
  scope: { files_written: false; dataset_values_returned: false; model_loaded: false };
}

export interface KriyaDatasetTokenizeRequest {
  schema_version: 1;
  source_path: string;
  tokenizer_path: string;
  output_path: string;
  text_field?: string;
  max_sequence_length?: number;
  max_total_tokens?: number;
  max_output_bytes?: number;
  max_bytes?: number;
  max_rows?: number;
  max_line_bytes?: number;
  add_special_tokens?: boolean;
}

export interface KriyaTokenizedDatasetManifest {
  schema_version: 1;
  algorithm: "kriya-tokenized-jsonl-v1";
  source_sha256: string;
  source_bytes: number;
  source_rows: number;
  blank_lines: number;
  prepared_rows: number;
  skipped_empty_text_rows: number;
  output_sha256: string;
  output_bytes: number;
  tokenizer_sha256: string;
  text_field: string;
  add_special_tokens: boolean;
  max_sequence_length: number;
  truncated_rows: number;
  tokens: { total: number; minimum_per_row: number; maximum_per_row: number; p95_per_row: number };
  limits: { max_bytes: number; max_rows: number; max_line_bytes: number; max_total_tokens: number; max_output_bytes: number };
  manifest_sha256: string;
}

export interface KriyaDatasetTokenizeResult {
  schema_version: 1;
  operation: "tokenize-local-dataset";
  source_path: string;
  tokenizer_path: string;
  output_path: string;
  manifest: KriyaTokenizedDatasetManifest;
  scope: {
    files_written: true;
    network_accessed: false;
    remote_code_executed: false;
    model_weights_loaded: false;
    training_started: false;
    source_text_returned: false;
    output_overwritten: false;
  };
}

export interface KriyaAdapterTarget {
  name: string;
  in_features: number;
  out_features: number;
  copies?: number;
}

export interface KriyaAdapterAllocationRequest {
  schema_version: 1;
  targets: KriyaAdapterTarget[];
  /** Non-negative JS-safe integer; budget is adapter state only. */
  remaining_memory_bytes?: number | null;
  minimum_rank?: number;
  preferred_rank?: number;
  parameter_bytes?: number;
  gradient_bytes?: number;
  optimizer_state_bytes?: number;
  safety_factor?: number;
}

export interface KriyaAdapterAllocationPlan {
  status: "ready" | "unknown_budget" | "insufficient_budget";
  selected_rank: number | null;
  minimum_rank: number;
  preferred_rank: number;
  remaining_memory_bytes: number | null;
  target_names: string[];
  rank_estimates: Array<{
    rank: number;
    trainable_parameters: number;
    estimated_training_state_bytes: number;
    fits_budget: boolean | null;
  }>;
  assumptions: string[];
}

export interface KriyaAdapterAllocationResult {
  schema_version: 1;
  plan: KriyaAdapterAllocationPlan;
  scope: { files_written: false; model_weights_loaded: false; training_started: false };
}

export interface KriyaPairedScoreRow {
  row_id: string;
  score: number;
}

export interface KriyaPairedScoresRequest {
  schema_version: 1;
  baseline: KriyaPairedScoreRow[];
  candidate: KriyaPairedScoreRow[];
  metric: string;
  seed?: number;
  replicates?: number;
  confidence_level?: number;
  higher_is_better?: boolean;
}

export interface KriyaPairedScoresComparison {
  schema_version: 1;
  comparison_type: "paired-bootstrap-prediction-scores";
  metric: string;
  higher_is_better: boolean;
  row_count: number;
  baseline_mean: number;
  candidate_mean: number;
  effect: {
    kind: "mean_paired_difference";
    candidate_minus_baseline: number;
    paired_difference_standard_deviation: number;
    standardized_mean_difference: number | null;
    status: "computed" | "degenerate_zero_variance";
    direction: "improved" | "regressed" | "unchanged";
  };
  confidence_interval: { level: number; low: number; high: number; method: string };
  bootstrap: { seed: number; replicates: number; resampling_unit: string; with_replacement: true; maximum_operations: number };
  scope_note: string;
}

export interface KriyaPairedScoresResult {
  schema_version: 1;
  comparison: KriyaPairedScoresComparison;
}

export type KriyaMeasuredConfigValue = string | number | boolean;
export interface KriyaMeasuredTrial {
  config: Record<string, KriyaMeasuredConfigValue>;
  metrics: Record<string, number>;
}

export interface KriyaRankMeasuredTrialsRequest {
  schema_version: 1;
  trials: KriyaMeasuredTrial[];
  priority?: "balanced" | "speed" | "quality" | "memory";
  target_tps?: number | null;
  max_memory_gb?: number | null;
  min_quality_score?: number | null;
  max_evaluations?: number;
}

export interface KriyaConfigurationEvaluation {
  config: Record<string, KriyaMeasuredConfigValue>;
  metrics: Record<string, number>;
  feasible: boolean;
  constraint_failures: string[];
  error: string | null;
  elapsed_seconds: number;
  objective_score: number | null;
}

export interface KriyaConfigurationSearchRanking {
  objective: string;
  status: string;
  selected: KriyaConfigurationEvaluation | null;
  evaluations: KriyaConfigurationEvaluation[];
  candidate_count: number;
  evaluation_budget: number;
  elapsed_seconds: number;
  cancellation_scope: string;
}

export interface KriyaRankMeasuredTrialsResult {
  schema_version: 1;
  ranking: KriyaConfigurationSearchRanking;
  scope: { measurements_supplied_by_caller: true; new_benchmark_runs: 0; training_started: false; inference_started: false };
}

export interface KriyaClientOptions {
  /** API origin. Defaults to the local KRIYA daemon. */
  baseUrl?: string;
  /** Optional KRIYA read or write bearer token. */
  token?: string;
  /** Optional workspace routing selector. */
  workspaceId?: string;
  /** Per-request timeout in milliseconds. */
  timeoutMs?: number;
  /** Additional non-sensitive headers. SDK security headers are managed internally. */
  headers?: Record<string, string>;
  /** Optional fetch implementation for testing or supported runtimes. */
  fetchImpl?: typeof fetch;
}

export interface KriyaRequestOptions {
  params?: Record<string, string | number | boolean | null | undefined>;
  headers?: Record<string, string>;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface KriyaHealth {
  status: string;
  version: string;
}

export interface KriyaAPIContractMetadata {
  api_contract_version: 1;
  application_version: string;
  openapi_url: string;
  compatibility_policy: string;
}

export interface KriyaWorkspaceSummary {
  id: string;
  name: string;
  created_at: string;
  updated_at: string;
  is_default: boolean;
  status: string;
  managed?: boolean;
}

export interface KriyaWorkspaceCatalog {
  schema_version: 1;
  active_workspace_id: string;
  default_workspace_id: string;
  workspaces: KriyaWorkspaceSummary[];
  scope_note: string;
}

export interface KriyaWorkspaceBackupReport {
  schema_version: 1;
  backup_id: string;
  workspace_label: string;
  file_count: number;
  total_bytes: number;
  archive_bytes?: number;
  manifest_sha256?: string;
  integrity?: "verified";
  skipped: {
    symlink_files: number;
    symlink_directories: number;
    special_files: number;
    excluded_directories: number;
  };
  scope_note: string;
}

export interface KriyaWorkspaceBackupRestoreResult {
  schema_version: 1;
  workspace: KriyaWorkspaceSummary;
  backup: KriyaWorkspaceBackupReport;
  scope_note: string;
}

export interface KriyaTelemetryHistorySettings {
  enabled: boolean;
  max_samples: number;
  max_age_days: number;
}

export interface KriyaResourceTelemetryMetrics {
  sampled_at: string;
  sample_type: "point_in_time";
  cpu: {
    logical_cores: number | null;
    system_percent: number | null;
    process_percent: number | null;
  };
  memory: {
    total_bytes: number | null;
    available_bytes: number | null;
    used_bytes: number | null;
    percent: number | null;
  };
  process: {
    rss_bytes: number | null;
    peak_rss_bytes: number | null;
    threads: number | null;
  };
  devices: Array<{
    available: boolean;
    memory_free_gib: number | null;
    memory_total_gib: number | null;
  }>;
  loaded_runtime: {
    loaded: boolean;
    device: string | null;
    memory_mode: "full" | "layer_streaming" | "disk_streaming" | null;
    precision: string | null;
    device_allocator: Record<string, string | number | boolean | null> | null;
  };
}

export interface KriyaResourceTelemetryRecord {
  id: string;
  sampled_at: string;
  fingerprint: string;
  metrics: KriyaResourceTelemetryMetrics;
}

export interface KriyaTelemetryHistory {
  schema_version: 1;
  settings: KriyaTelemetryHistorySettings;
  total: number;
  samples: KriyaResourceTelemetryRecord[];
  privacy: {
    process_ids_included: false;
    model_names_or_paths_included: false;
    prompt_or_generated_content_included: false;
    environment_values_included: false;
    credentials_included: false;
    network_identifiers_included: false;
    automatic_sampling: false;
  };
}

export interface KriyaEngineStatus {
  [key: string]: unknown;
}

export interface KriyaEngineTelemetry {
  sampled_at: string;
  sample_type: "point_in_time";
  cpu: Record<string, number | null>;
  memory: Record<string, number | null>;
  process: Record<string, number | string | null>;
  devices: Array<Record<string, boolean | number | string | null>>;
  loaded_runtime: Record<string, unknown>;
  [key: string]: unknown;
}

export interface KriyaKnowledgeBase {
  id: string;
  name: string;
  description: string;
  created_at: string;
  updated_at: string;
  [key: string]: unknown;
}

export interface KriyaPluginManifestRegistry {
  store_schema_version: 1;
  manifests: Array<{
    manifest: {
      manifest_schema_version: 1;
      id: string;
      name: string;
      version: string;
      description: string;
      tools: Array<{
        name: string;
        description: string;
        scopes: Array<"read" | "write" | "execution" | "network" | "secrets">;
      }>;
    };
    sha256: string;
    permission_status: "default_deny" | "granted" | "stale_manifest";
    granted_tools: Array<{ name: string; scopes: string[] }>;
  }>;
  maximum_manifests: number;
  maximum_tools_per_manifest: number;
  execution_note: string;
}
