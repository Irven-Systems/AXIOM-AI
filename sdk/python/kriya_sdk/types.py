"""Public structural types for the KRIYA v1 SDK."""
from __future__ import annotations

from types import NoneType
from typing import Annotated, Any, Literal, TypedDict

JSONValue = NoneType | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]
NonNegativeSigned64 = Annotated[int, "integer from 0 through 9223372036854775807"]


class APIErrorDetails(TypedDict, total=False):
    code: str
    message: str
    details: JSONValue


class APIErrorEnvelope(TypedDict, total=False):
    request_id: str
    error: APIErrorDetails
    detail: str


class APIContractMetadata(TypedDict):
    api_contract_version: Literal[1]
    application_version: str
    openapi_url: str
    compatibility_policy: str


class WorkspaceSummary(TypedDict, total=False):
    id: str
    name: str
    created_at: str
    updated_at: str
    is_default: bool
    status: str
    managed: bool


class WorkspaceCatalog(TypedDict, total=False):
    schema_version: int
    active_workspace_id: str
    default_workspace_id: str
    workspaces: list[WorkspaceSummary]
    scope_note: str


class TelemetryHistorySettings(TypedDict):
    enabled: bool
    max_samples: int
    max_age_days: int


class TelemetryHistory(TypedDict, total=False):
    schema_version: int
    settings: TelemetryHistorySettings
    total: int
    samples: list[dict[str, Any]]
    privacy: dict[str, bool]


class WorkspaceBackupRestoreResult(TypedDict, total=False):
    schema_version: int
    workspace: WorkspaceSummary
    backup: dict[str, Any]
    scope_note: str



class PredictionJobSummary(TypedDict, total=False):
    id: str
    status: str
    created_at: str
    started_at: str | None
    finished_at: str | None
    dataset_path: str
    output_path: str
    artifact_ready: bool
    rows_total: int
    rows_completed: int
    resumable: bool
    resumption_count: int
    error_code: str | None


class _PredictionJobStartRequired(TypedDict):
    model_path: str
    dataset_path: str
    output_path: str


class PredictionJobStartRequest(_PredictionJobStartRequired, total=False):
    adapter_path: str | None
    prompt_field: str
    reference_field: str
    prediction_field: str
    max_new_tokens: int
    temperature: float
    seed: int | None
    device: Literal["auto", "cpu", "cuda", "rocm", "mps", "xpu"]
    precision: Literal["auto", "fp32", "fp16", "bf16"]


class PredictionJobPage(TypedDict):
    schema_version: Literal[1]
    jobs: list[PredictionJobSummary]
    limit: int


class PredictionJobStatusResult(TypedDict):
    schema_version: Literal[1]
    job: PredictionJobSummary


class PredictionJobStartResult(TypedDict, total=False):
    schema_version: Literal[1]
    job: PredictionJobSummary
    limits: dict[str, int]
    scope: dict[str, Any]


class PredictionJobCancelResult(TypedDict, total=False):
    schema_version: Literal[1]
    job: PredictionJobSummary
    cancellation_accepted: bool
    note: str


class PredictionJobResumeScope(TypedDict):
    dataset_fingerprint_verified: Literal[True]
    model_and_adapter_fingerprints_verified: Literal[True]
    checkpoint_identity_and_digest_verified: Literal[True]
    generation_configuration_fingerprint_verified: Literal[True]
    partial_output_published: Literal[False]
    prompts_returned: Literal[False]
    predictions_returned: Literal[False]
    generation_resumed_after_restart: Literal[True]


class PredictionJobResumeResult(TypedDict):
    schema_version: Literal[1]
    job: PredictionJobSummary
    scope: PredictionJobResumeScope


class _FineTuningStartRequired(TypedDict):
    model_path: str
    dataset_path: str
    output_dir: str


class FineTuningStartRequest(_FineTuningStartRequired, total=False):
    text_field: str
    max_steps: int
    sequence_length: int
    learning_rate: float
    learning_rate_policy: Literal["constant", "loss_plateau"]
    learning_rate_factor: float
    learning_rate_patience: int
    minimum_learning_rate: float
    learning_rate_improvement_threshold: float
    lora_rank: int
    checkpoint_interval: int
    output_policy: Literal["new", "empty", "resume"]


class FineTuningJob(TypedDict, total=False):
    schema_version: Literal[1]
    id: str
    status: Literal["queued", "running", "cancelling", "finalizing", "completed", "cancelled", "failed"]
    config: FineTuningStartRequest
    completed_steps: int
    loss: float | None
    error: str | None
    logs: list[str]


AutonomousTrainingObjective = Literal["accuracy", "quality", "speed", "balanced"]
AutonomousExperimentStatus = Literal["created", "queued", "running", "paused", "completed", "failed", "cancelled"]


class _AutonomousExperimentStartRequired(TypedDict):
    model_path: str
    dataset_path: str


class AutonomousExperimentStartRequest(_AutonomousExperimentStartRequired, total=False):
    output_dir: str | None
    objective: AutonomousTrainingObjective
    time_budget_seconds: int
    memory_budget_bytes: int | None
    max_steps: int
    max_trials: int
    sequence_length: int
    text_field: str
    seed: int
    experiment_id: str


class AutonomousMemoryMeasurement(TypedDict, total=False):
    device: str
    source: str
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    device_used_bytes: int
    device_total_bytes: int
    process_peak_rss_bytes: int
    allocated_bytes_at_end: int
    driver_allocated_bytes_at_end: int
    device_source: str


class AutonomousExperimentCheckpointSummary(TypedDict, total=False):
    completed_steps: int
    device: str
    continued_from_existing: bool
    state_sha256: str


class AutonomousExperimentStageSummary(TypedDict, total=False):
    fidelity_steps: int
    resumed: bool
    validation_metrics: dict[str, float]
    training_measurements: dict[str, float]
    memory_measurement: AutonomousMemoryMeasurement
    checkpoint: AutonomousExperimentCheckpointSummary


class AutonomousSearchDecisionSummary(TypedDict, total=False):
    trial_id: str
    method: Literal["grid_seed", "max_distance", "objective_ucb"]
    objective: Literal["accuracy", "quality", "speed", "balanced"]
    observation_count: int
    predicted_utility: float
    predicted_uncertainty: float


class AutonomousExperimentTrialSummary(TypedDict, total=False):
    id: str
    status: str
    decision: str
    decision_reason: str
    is_pareto: bool
    selection_status: Literal["selected", "not_selected"]
    search_selection: AutonomousSearchDecisionSummary
    config: dict[str, JSONValue]
    metrics: dict[str, float]
    fidelity_steps: int
    completed_steps: int
    artifact_path: str
    memory_measurement: AutonomousMemoryMeasurement
    stages: list[AutonomousExperimentStageSummary]


class AutonomousExperimentSummary(TypedDict, total=False):
    id: str
    status: AutonomousExperimentStatus
    created_at: str
    updated_at: str
    started_at: str | None
    finished_at: str | None
    version: int
    request: dict[str, JSONValue]
    selected_trial_id: str | None
    selected_config: dict[str, JSONValue]
    selected_validation_metrics: dict[str, float]
    held_out_test_metrics: dict[str, float]
    candidate_count: int
    pareto_trial_ids: list[str]
    search_decisions: list[AutonomousSearchDecisionSummary]
    resource_budget: dict[str, JSONValue]
    artifact_path: str | None
    artifact_sha256: dict[str, str]
    trials: list[AutonomousExperimentTrialSummary]


class AutonomousExperimentResult(TypedDict):
    experiment: AutonomousExperimentSummary


class DatasetSplitRatios(TypedDict):
    train: float
    validation: float
    test: float


class DatasetSplitRequest(TypedDict, total=False):
    schema_version: Literal[1]
    path: str
    seed: str | int
    ratios: DatasetSplitRatios
    label_field: str | None
    group_field: str | None
    max_bytes: int
    max_rows: int
    max_line_bytes: int


class DatasetSplitManifest(TypedDict):
    schema_version: Literal[1]
    algorithm: Literal["kriya-deterministic-split-v1"]
    seed: str
    source_sha256: str
    source_bytes: int
    row_count: int
    blank_lines: int
    group_count: int
    strata_count: int
    ratios: DatasetSplitRatios
    splits: dict[Literal["train", "validation", "test"], dict[str, Any]]
    leakage_checks: dict[str, Any]
    limits: dict[str, int]
    manifest_sha256: str


class DatasetSplitResult(TypedDict):
    schema_version: Literal[1]
    manifest: DatasetSplitManifest
    scope: dict[str, bool]


class DatasetTokenizeRequest(TypedDict, total=False):
    schema_version: Literal[1]
    source_path: str
    tokenizer_path: str
    output_path: str
    text_field: str
    max_sequence_length: int
    max_total_tokens: int
    max_output_bytes: int
    max_bytes: int
    max_rows: int
    max_line_bytes: int
    add_special_tokens: bool


class TokenizedDatasetManifest(TypedDict):
    schema_version: Literal[1]
    algorithm: Literal["kriya-tokenized-jsonl-v1"]
    source_sha256: str
    source_bytes: int
    source_rows: int
    blank_lines: int
    prepared_rows: int
    skipped_empty_text_rows: int
    output_sha256: str
    output_bytes: int
    tokenizer_sha256: str
    text_field: str
    add_special_tokens: bool
    max_sequence_length: int
    truncated_rows: int
    tokens: dict[str, int]
    limits: dict[str, int]
    manifest_sha256: str


class DatasetTokenizeResult(TypedDict):
    schema_version: Literal[1]
    operation: Literal["tokenize-local-dataset"]
    source_path: str
    tokenizer_path: str
    output_path: str
    manifest: TokenizedDatasetManifest
    scope: dict[str, bool]


class AdapterTarget(TypedDict, total=False):
    name: str
    in_features: int
    out_features: int
    copies: int


class AdapterAllocationRequest(TypedDict, total=False):
    schema_version: Literal[1]
    targets: list[AdapterTarget]
    remaining_memory_bytes: NonNegativeSigned64 | None
    minimum_rank: int
    preferred_rank: int
    parameter_bytes: int
    gradient_bytes: int
    optimizer_state_bytes: int
    safety_factor: float


class AdapterAllocationPlan(TypedDict):
    status: Literal["ready", "unknown_budget", "insufficient_budget"]
    selected_rank: int | None
    minimum_rank: int
    preferred_rank: int
    remaining_memory_bytes: int | None
    target_names: list[str]
    rank_estimates: list[dict[str, int | bool | None]]
    assumptions: list[str]


class AdapterAllocationResult(TypedDict):
    schema_version: Literal[1]
    plan: AdapterAllocationPlan


class PairedScoreRow(TypedDict):
    row_id: str
    score: float


class PairedScoresRequest(TypedDict, total=False):
    schema_version: Literal[1]
    baseline: list[PairedScoreRow]
    candidate: list[PairedScoreRow]
    metric: str
    seed: int
    replicates: int
    confidence_level: float
    higher_is_better: bool


class PairedScoresComparison(TypedDict):
    schema_version: Literal[1]
    comparison_type: Literal["paired-bootstrap-prediction-scores"]
    metric: str
    higher_is_better: bool
    row_count: int
    baseline_mean: float
    candidate_mean: float
    effect: dict[str, Any]
    confidence_interval: dict[str, Any]
    bootstrap: dict[str, Any]
    scope_note: str


class PairedScoresResult(TypedDict):
    schema_version: Literal[1]
    comparison: PairedScoresComparison


MeasuredConfigValue = Annotated[str | int | float | bool, "integer values fit signed 64-bit; floats are finite"]


class MeasuredTrial(TypedDict):
    config: dict[str, MeasuredConfigValue]
    metrics: dict[str, float]


class RankMeasuredTrialsRequest(TypedDict, total=False):
    schema_version: Literal[1]
    trials: list[MeasuredTrial]
    priority: Literal["balanced", "speed", "quality", "memory"]
    target_tps: float | None
    max_memory_gb: float | None
    min_quality_score: float | None
    max_evaluations: int


class ConfigurationEvaluation(TypedDict):
    config: dict[str, str | int | float | bool]
    metrics: dict[str, float]
    feasible: bool
    constraint_failures: list[str]
    error: str | None
    elapsed_seconds: float
    objective_score: float | None


class ConfigurationSearchRanking(TypedDict):
    objective: str
    status: str
    selected: ConfigurationEvaluation | None
    evaluations: list[ConfigurationEvaluation]
    candidate_count: int
    evaluation_budget: int
    elapsed_seconds: float
    cancellation_scope: str


class RankMeasuredTrialsResult(TypedDict):
    schema_version: Literal[1]
    ranking: ConfigurationSearchRanking
    scope: dict[str, bool | int]


class KriyaClientOptions(TypedDict, total=False):
    base_url: str
    token: str | None
    workspace_id: str | None
    timeout: float
    headers: dict[str, str]
    user_agent: str
