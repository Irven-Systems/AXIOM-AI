import { useEffect, useState, type FormEvent } from "react";
import { Activity, Cpu, Play, RefreshCcw, Square } from "lucide-react";
import { kriyaApi, type AutonomousExperimentSummary, type FineTuningJob, type FineTuningRuntime } from "../api/client";

const activeStates = new Set(["queued", "running", "cancelling", "finalizing"]);
const activeExperimentStates = new Set(["created", "queued", "running"]);

function isWorkspaceRelativePath(value: string): boolean {
  return Boolean(value.trim())
    && value === value.trim()
    && !value.startsWith("/")
    && !value.startsWith("\\")
    && !value.startsWith("~")
    && !/^[A-Za-z]:/.test(value)
    && !value.includes("\\")
    && !Array.from(value).some((character) => {
      const code = character.codePointAt(0) ?? 0;
      return code < 32 || code === 127;
    })
    && value.split("/").every((part) => part && part !== "." && part !== "..");
}

export default function LocalFineTuningPanel() {
  const [runtime, setRuntime] = useState<FineTuningRuntime | null>(null);
  const [job, setJob] = useState<FineTuningJob | null>(null);
  const [jobHistory, setJobHistory] = useState<FineTuningJob[]>([]);
  const [jobHistoryTotal, setJobHistoryTotal] = useState(0);
  const [jobHistoryHasMore, setJobHistoryHasMore] = useState(false);
  const [jobHistoryLoading, setJobHistoryLoading] = useState(false);
  const [modelPath, setModelPath] = useState("");
  const [datasetPath, setDatasetPath] = useState("");
  const [outputDir, setOutputDir] = useState("");
  const [textField, setTextField] = useState("text");
  const [maxSteps, setMaxSteps] = useState("20");
  const [sequenceLength, setSequenceLength] = useState("512");
  const [learningRate, setLearningRate] = useState("0.0001");
  const [learningRatePolicy, setLearningRatePolicy] = useState<"constant" | "loss_plateau">("constant");
  const [learningRateFactor, setLearningRateFactor] = useState("0.5");
  const [learningRatePatience, setLearningRatePatience] = useState("2");
  const [minimumLearningRate, setMinimumLearningRate] = useState("0.000001");
  const [learningRateImprovementThreshold, setLearningRateImprovementThreshold] = useState("0.001");
  const [loraRank, setLoraRank] = useState("8");
  const [checkpointInterval, setCheckpointInterval] = useState("0");
  const [outputPolicy, setOutputPolicy] = useState<"new" | "empty" | "resume">("empty");
  const [experiment, setExperiment] = useState<AutonomousExperimentSummary | null>(null);
  const [autoModelPath, setAutoModelPath] = useState("models/");
  const [autoDatasetPath, setAutoDatasetPath] = useState("data/");
  const [autoOutputDir, setAutoOutputDir] = useState("");
  const [autoObjective, setAutoObjective] = useState<"accuracy" | "quality" | "speed" | "balanced">("accuracy");
  const [autoTimeMinutes, setAutoTimeMinutes] = useState("120");
  const [autoMemoryMib, setAutoMemoryMib] = useState("");
  const [autoMaxSteps, setAutoMaxSteps] = useState("12");
  const [autoMaxTrials, setAutoMaxTrials] = useState("6");
  const [autoSequenceLength, setAutoSequenceLength] = useState("128");
  const [autoTextField, setAutoTextField] = useState("text");
  const [autoSeed, setAutoSeed] = useState("1729");
  const [autoStarting, setAutoStarting] = useState(false);
  const [autoChangingState, setAutoChangingState] = useState(false);
  const [loading, setLoading] = useState(true);
  const [starting, setStarting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState("");

  const loadJobHistory = async (offset = 0, append = false) => {
    setJobHistoryLoading(true);
    try {
      const page = await kriyaApi.fineTuningJobsPage({ limit: 10, offset });
      setJobHistory((current) => append ? [...current, ...page.jobs] : page.jobs);
      setJobHistoryTotal(page.total);
      setJobHistoryHasMore(page.has_more);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Fine-tuning job history is unavailable.");
    } finally {
      setJobHistoryLoading(false);
    }
  };

  const refresh = async () => {
    setLoading(true);
    setError("");
    try {
      const [available, saved] = await Promise.all([
        kriyaApi.fineTuningRuntime(),
        kriyaApi.fineTuningJobsPage({ limit: 10 }),
      ]);
      setRuntime(available);
      setJobHistory(saved.jobs);
      setJobHistoryTotal(saved.total);
      setJobHistoryHasMore(saved.has_more);
      if (!job && saved.jobs.length) setJob(saved.jobs[0]);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Fine-tuning status is unavailable.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { void refresh(); }, []);

  useEffect(() => {
    if (!job || !activeStates.has(job.status)) return;
    const timer = window.setInterval(() => {
      kriyaApi.fineTuningJob(job.id).then((updated) => {
        setJob(updated);
        setJobHistory((current) => current.map((item) => item.id === updated.id ? updated : item));
      }).catch((cause: unknown) => {
        setError(cause instanceof Error ? cause.message : "Could not refresh the active fine-tuning job.");
      });
    }, 1800);
    return () => window.clearInterval(timer);
  }, [job?.id, job?.status]);

  useEffect(() => {
    if (!experiment || !activeExperimentStates.has(experiment.status)) return;
    const timer = window.setInterval(() => {
      kriyaApi.autonomousExperiment(experiment.id).then((result) => {
        setExperiment(result.experiment);
      }).catch((cause: unknown) => {
        setError(cause instanceof Error ? cause.message : "Could not refresh the autonomous experiment.");
      });
    }, 2000);
    return () => window.clearInterval(timer);
  }, [experiment?.id, experiment?.status]);

  const run = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setStarting(true);
    setError("");
    try {
      const created = await kriyaApi.startFineTuningJob({
        model_path: modelPath.trim(),
        dataset_path: datasetPath.trim(),
        output_dir: outputDir.trim(),
        text_field: textField.trim() || "text",
        max_steps: Number(maxSteps),
        sequence_length: Number(sequenceLength),
        learning_rate: Number(learningRate),
        learning_rate_policy: learningRatePolicy,
        learning_rate_factor: Number(learningRateFactor),
        learning_rate_patience: Number(learningRatePatience),
        minimum_learning_rate: Number(minimumLearningRate),
        learning_rate_improvement_threshold: Number(learningRateImprovementThreshold),
        lora_rank: Number(loraRank),
        checkpoint_interval: Number(checkpointInterval),
        output_policy: outputPolicy,
      });
      setJob(created);
      setJobHistory((current) => [created, ...current.filter((item) => item.id !== created.id)]);
      setJobHistoryTotal((current) => current + 1);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Fine-tuning job could not be started.");
    } finally {
      setStarting(false);
    }
  };

  const cancel = async () => {
    if (!job) return;
    setCancelling(true);
    setError("");
    try {
      const updated = await kriyaApi.cancelFineTuningJob(job.id);
      setJob(updated);
      setJobHistory((current) => current.map((item) => item.id === updated.id ? updated : item));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Cancellation could not be requested.");
    } finally {
      setCancelling(false);
    }
  };

  const runAutonomous = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setAutoStarting(true);
    setError("");
    try {
      const result = await kriyaApi.startAutonomousExperiment({
        model_path: autoModelPath.trim(),
        dataset_path: autoDatasetPath.trim(),
        output_dir: autoOutputDir.trim() || undefined,
        objective: autoObjective,
        time_budget_seconds: Number(autoTimeMinutes) * 60,
        memory_budget_bytes: autoMemoryMib.trim() ? Number(autoMemoryMib) * 1024 * 1024 : null,
        max_steps: Number(autoMaxSteps),
        max_trials: Number(autoMaxTrials),
        sequence_length: Number(autoSequenceLength),
        text_field: autoTextField.trim() || "text",
        seed: Number(autoSeed),
      });
      setExperiment(result.experiment);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Autonomous experiment could not be started.");
    } finally {
      setAutoStarting(false);
    }
  };

  const changeExperimentState = async (action: "pause" | "resume") => {
    if (!experiment) return;
    setAutoChangingState(true);
    setError("");
    try {
      const result = action === "pause"
        ? await kriyaApi.cancelAutonomousExperiment(experiment.id)
        : await kriyaApi.resumeAutonomousExperiment(experiment.id);
      setExperiment(result.experiment);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : `Experiment ${action} request failed.`);
    } finally {
      setAutoChangingState(false);
    }
  };

  const busy = Boolean(job && activeStates.has(job.status));
  const checkpointControlsValid = Number.isInteger(Number(checkpointInterval))
    && Number(checkpointInterval) >= 0
    && Number(checkpointInterval) <= 1000
    && (outputPolicy !== "resume" || Number(checkpointInterval) > 0);
  const learningRateControlsValid = Number.isFinite(Number(learningRate))
    && Number(learningRate) >= 0.000001
    && Number(learningRate) <= 0.01
    && Number.isFinite(Number(learningRateFactor))
    && Number(learningRateFactor) >= 0.1
    && Number(learningRateFactor) <= 0.9
    && Number.isInteger(Number(learningRatePatience))
    && Number(learningRatePatience) >= 1
    && Number(learningRatePatience) <= 100
    && Number.isFinite(Number(minimumLearningRate))
    && Number(minimumLearningRate) >= 0.000001
    && Number(minimumLearningRate) <= Number(learningRate)
    && Number.isFinite(Number(learningRateImprovementThreshold))
    && Number(learningRateImprovementThreshold) >= 0
    && Number(learningRateImprovementThreshold) <= 0.5;
  const canStart = Boolean(runtime?.can_start && !busy && !starting && checkpointControlsValid && learningRateControlsValid && modelPath.trim() && datasetPath.trim() && outputDir.trim());
  const autoBudgetControlsValid = Number.isInteger(Number(autoTimeMinutes))
    && Number(autoTimeMinutes) >= 1
    && Number(autoTimeMinutes) <= 10080
    && Number.isInteger(Number(autoMaxSteps))
    && Number(autoMaxSteps) >= 1
    && Number(autoMaxSteps) <= 1000
    && Number.isInteger(Number(autoMaxTrials))
    && Number(autoMaxTrials) >= 2
    && Number(autoMaxTrials) <= 12
    && Number.isInteger(Number(autoSequenceLength))
    && Number(autoSequenceLength) >= 32
    && Number(autoSequenceLength) <= 2048
    && Number.isInteger(Number(autoSeed))
    && Number(autoSeed) >= 0
    && Number(autoSeed) <= 2_147_483_647
    && /^[A-Za-z_][A-Za-z0-9_-]{0,63}$/.test(autoTextField.trim())
    && (!autoMemoryMib.trim() || (Number.isSafeInteger(Number(autoMemoryMib)) && Number(autoMemoryMib) >= 256
      && Number(autoMemoryMib) <= Math.floor(Number.MAX_SAFE_INTEGER / (1024 * 1024))));
  const autoBusy = Boolean(experiment && activeExperimentStates.has(experiment.status));
  const canStartAutonomous = Boolean(runtime?.can_start && !autoBusy && !autoStarting && autoBudgetControlsValid
    && isWorkspaceRelativePath(autoModelPath) && isWorkspaceRelativePath(autoDatasetPath)
    && (!autoOutputDir.trim() || isWorkspaceRelativePath(autoOutputDir)));

  return <section className="surface local-finetuning-panel" aria-label="Local LoRA fine-tuning">
    <div className="surface-head">
      <div><p className="surface-eyebrow">ACTUAL TRAINING · LOCAL MODEL FILES ONLY</p><h2>Local LoRA fine-tuning</h2></div>
      <button type="button" className="button secondary-button" onClick={() => void refresh()} disabled={loading || starting}><RefreshCcw size={14} /> {loading ? "Checking" : "Refresh"}</button>
    </div>
    <p>Runs real causal-language-model fine-tuning with a PEFT LoRA adapter. Base weights must already be in a local Transformers model folder; KRIYA will not download weights or execute remote model code. Training can consume substantial memory and may take time.</p>
    <div className="status-strip" aria-label="Fine-tuning dependencies">
      <div className="status-strip-item">
        <span className={`status-pill ${runtime?.can_start ? "success" : "warning"}`}><i />{loading ? "CHECKING" : runtime?.can_start ? "RUNTIME READY" : "SETUP REQUIRED"}</span>
        <div><b>Transformers + PEFT</b><span>{runtime?.can_start ? "Optional packages detected; model compatibility is checked at launch." : "Install the optional training dependencies in your active Python environment."}</span></div>
      </div>
    </div>
    {runtime && !runtime.can_start && <div className="inline-alert warning" role="status">{runtime.setup_note || <>Missing packages: {Object.entries(runtime.packages).filter(([, found]) => !found).map(([name]) => name).join(", ")}. Run <code>python3 -m pip install -e '.[training]'</code> from the repository using your active environment.</>}</div>}
    <form onSubmit={(event) => void run(event)}>
      <div className="two-column-grid">
        <label className="field"><span className="field-label-row"><span>Local base model directory</span></span><input value={modelPath} onChange={(event) => setModelPath(event.target.value)} required maxLength={4096} placeholder="/home/user/models/my-transformers-model" /><small>Folder must contain config.json and local model/tokenizer files.</small></label>
        <label className="field"><span className="field-label-row"><span>JSONL training dataset</span></span><input value={datasetPath} onChange={(event) => setDatasetPath(event.target.value)} required maxLength={4096} placeholder="/home/user/data/train.jsonl" /><small>UTF-8 JSONL, up to 50 MiB / 10,000 rows; default text field is text.</small></label>
      </div>
      <label className="field"><span className="field-label-row"><span>Adapter output directory</span></span><input value={outputDir} onChange={(event) => setOutputDir(event.target.value)} required maxLength={4096} placeholder="/home/user/runs/my-lora-adapter" /><small>Choose a new path, an empty path, or an KRIYA checkpoint-only folder to resume. Existing model/data files are never overwritten.</small></label>
      <div className="two-column-grid">
        <label className="field"><span className="field-label-row"><span>Text field</span></span><input value={textField} onChange={(event) => setTextField(event.target.value)} required maxLength={64} /><small>Can also read prompt/completion or messages records.</small></label>
        <label className="field"><span className="field-label-row"><span>Maximum optimization steps</span></span><input type="number" min={1} max={1000} step={1} value={maxSteps} onChange={(event) => setMaxSteps(event.target.value)} required /></label>
        <label className="field"><span className="field-label-row"><span>Sequence length</span></span><input type="number" min={32} max={2048} step={1} value={sequenceLength} onChange={(event) => setSequenceLength(event.target.value)} required /></label>
        <label className="field"><span className="field-label-row"><span>LoRA rank</span></span><input type="number" min={1} max={64} step={1} value={loraRank} onChange={(event) => setLoraRank(event.target.value)} required /></label>
        <label className="field"><span className="field-label-row"><span>Learning rate</span></span><input type="number" min={0.000001} max={0.01} step={0.000001} value={learningRate} onChange={(event) => setLearningRate(event.target.value)} required /></label>
        <label className="field"><span className="field-label-row"><span>Learning-rate policy</span></span><select aria-label="Learning-rate policy" value={learningRatePolicy} onChange={(event) => setLearningRatePolicy(event.target.value as typeof learningRatePolicy)}><option value="constant">Constant (default)</option><option value="loss_plateau">Reduce on loss plateau</option></select><small>The default keeps the configured learning rate constant. Adaptive controls below apply when loss plateau is selected.</small></label>
        <label className="field"><span className="field-label-row"><span>Reduction factor</span></span><input aria-label="Learning-rate reduction factor" type="number" min={0.1} max={0.9} step={0.05} value={learningRateFactor} onChange={(event) => setLearningRateFactor(event.target.value)} required disabled={learningRatePolicy === "constant"} /><small>Multiply the current rate by this value after each plateau trigger.</small></label>
        <label className="field"><span className="field-label-row"><span>Patience (training steps)</span></span><input aria-label="Learning-rate plateau patience" type="number" min={1} max={100} step={1} value={learningRatePatience} onChange={(event) => setLearningRatePatience(event.target.value)} required disabled={learningRatePolicy === "constant"} /></label>
        <label className="field"><span className="field-label-row"><span>Minimum learning rate</span></span><input aria-label="Minimum learning rate" type="number" min={0.000001} max={0.01} step={0.000001} value={minimumLearningRate} onChange={(event) => setMinimumLearningRate(event.target.value)} required disabled={learningRatePolicy === "constant"} /><small>Cannot exceed the initial learning rate.</small></label>
        <label className="field"><span className="field-label-row"><span>Minimum relative loss improvement</span></span><input aria-label="Learning-rate improvement threshold" type="number" min={0} max={0.5} step={0.001} value={learningRateImprovementThreshold} onChange={(event) => setLearningRateImprovementThreshold(event.target.value)} required disabled={learningRatePolicy === "constant"} /><small>A new best loss must improve by at least this fraction to reset patience.</small></label>
        <label className="field"><span className="field-label-row"><span>Checkpoint interval (steps)</span></span><input type="number" min={0} max={1000} step={1} value={checkpointInterval} onChange={(event) => setCheckpointInterval(event.target.value)} required /><small>0 disables checkpoints. KRIYA atomically retains the latest three checkpoints.</small></label>
        <label className="field"><span className="field-label-row"><span>Output path policy</span></span><select value={outputPolicy} onChange={(event) => setOutputPolicy(event.target.value as "new" | "empty" | "resume")}><option value="new">New path only</option><option value="empty">New or empty (default)</option><option value="resume">Resume latest checkpoint</option></select><small>Resume requires the same model, dataset, and training settings, plus a non-zero checkpoint interval.</small></label>
      </div>
      <div className="integration-form-actions">
        <button type="submit" className="button primary-button" disabled={!canStart}><Play size={15} /> {starting ? "Starting…" : busy ? "Training is active" : "Start local fine-tuning"}</button>
        {job?.cancellation.requestable && <button type="button" className="button secondary-button" onClick={() => void cancel()} disabled={cancelling}><Square size={13} /> {cancelling ? "Requesting stop…" : "Cancel training"}</button>}
        {job && <span className="quiet-note"><Activity size={14} /> {job.completed_steps}/{job.config.max_steps} steps</span>}
      </div>
    </form>
    <section className="local-autonomous-training" aria-label="Autonomous training experiment">
      <div className="surface-head">
        <div><p className="surface-eyebrow">MEASURED SEARCH · LOCAL WORKSPACE</p><h3>Autonomous training</h3></div>
        {experiment && <span className={`status-pill ${experiment.status === "completed" ? "success" : experiment.status === "failed" ? "warning" : "neutral"}`}><i />{experiment.status.toUpperCase()}</span>}
      </div>
      <p>Search a bounded set of LoRA configurations, promote measured candidates, then validate and reload the selected adapter. Use workspace-relative paths such as <code>models/base</code> and <code>data/train.jsonl</code>.</p>
      <form onSubmit={(event) => void runAutonomous(event)}>
        <div className="two-column-grid">
          <label className="field"><span className="field-label-row"><span>Workspace model path</span></span><input value={autoModelPath} onChange={(event) => setAutoModelPath(event.target.value)} required maxLength={4096} placeholder="models/my-causal-model" /><small>Local model folder inside the active workspace.</small></label>
          <label className="field"><span className="field-label-row"><span>Workspace JSONL dataset</span></span><input value={autoDatasetPath} onChange={(event) => setAutoDatasetPath(event.target.value)} required maxLength={4096} placeholder="data/train.jsonl" /></label>
          <label className="field"><span className="field-label-row"><span>Autonomous run output directory (optional)</span></span><input value={autoOutputDir} onChange={(event) => setAutoOutputDir(event.target.value)} maxLength={4096} placeholder="Default: outputs/kriya-auto/{experiment-id}" /><small>Leave blank to get a fresh directory for each experiment.</small></label>
          <label className="field"><span className="field-label-row"><span>Objective</span></span><select value={autoObjective} onChange={(event) => setAutoObjective(event.target.value as typeof autoObjective)}><option value="accuracy">Accuracy</option><option value="quality">Quality</option><option value="speed">Speed</option><option value="balanced">Balanced</option></select></label>
          <label className="field"><span className="field-label-row"><span>Time budget (minutes)</span></span><input type="number" min={1} max={10080} step={1} value={autoTimeMinutes} onChange={(event) => setAutoTimeMinutes(event.target.value)} required /></label>
          <label className="field"><span className="field-label-row"><span>Memory budget (MiB, optional)</span></span><input type="number" min={256} step={1} value={autoMemoryMib} onChange={(event) => setAutoMemoryMib(event.target.value)} placeholder="Use detected available memory" /><small>When set, this is a hard VRAM budget for accelerator-backed training.</small></label>
          <label className="field"><span className="field-label-row"><span>Maximum steps per promoted candidate</span></span><input type="number" min={1} max={1000} step={1} value={autoMaxSteps} onChange={(event) => setAutoMaxSteps(event.target.value)} required /></label>
          <label className="field"><span className="field-label-row"><span>Maximum candidate trials</span></span><input type="number" min={2} max={12} step={1} value={autoMaxTrials} onChange={(event) => setAutoMaxTrials(event.target.value)} required /></label>
          <label className="field"><span className="field-label-row"><span>Autonomous sequence length</span></span><input type="number" min={32} max={2048} step={1} value={autoSequenceLength} onChange={(event) => setAutoSequenceLength(event.target.value)} required /></label>
          <label className="field"><span className="field-label-row"><span>Dataset text field</span></span><input value={autoTextField} onChange={(event) => setAutoTextField(event.target.value)} required maxLength={64} /></label>
          <label className="field"><span className="field-label-row"><span>Deterministic seed</span></span><input type="number" min={0} max={2147483647} step={1} value={autoSeed} onChange={(event) => setAutoSeed(event.target.value)} required /></label>
        </div>
        <div className="integration-form-actions">
          <button type="submit" className="button primary-button" disabled={!canStartAutonomous}><Play size={15} /> {autoStarting ? "Starting search…" : autoBusy ? "Search is active" : "Start autonomous search"}</button>
          {experiment && activeExperimentStates.has(experiment.status) && <button type="button" className="button secondary-button" onClick={() => void changeExperimentState("pause")} disabled={autoChangingState}><Square size={13} /> {autoChangingState ? "Updating…" : "Pause search"}</button>}
          {experiment?.status === "paused" && <button type="button" className="button secondary-button" onClick={() => void changeExperimentState("resume")} disabled={autoChangingState}><Play size={13} /> {autoChangingState ? "Resuming…" : "Resume search"}</button>}
        </div>
      </form>
      {experiment && <section className="local-finetuning-job" role="region" aria-label="Autonomous experiment status">
        <div className="surface-head"><div><p className="surface-eyebrow">EXPERIMENT {experiment.id.slice(0, 12)} · VERSION {experiment.version}</p><h4>Training search</h4></div><span className="quiet-note">{experiment.candidate_count ?? experiment.trials?.length ?? 0} candidates</span></div>
        {experiment.status === "paused" && <p className="quiet-note">The experiment is paused. Resume to continue from its durable trial state.</p>}
        {experiment.status === "completed" && <p className="quiet-note"><Cpu size={14} /> Search completed{experiment.artifact_path ? ` · adapter ${experiment.artifact_path}` : ""}</p>}
        {experiment.status === "failed" && <p className="quiet-note">The experiment stopped. The service returns only a filtered status and candidate summaries.</p>}
        {experiment.selected_validation_metrics && <div className="plan-result-grid">{Object.entries(experiment.selected_validation_metrics).slice(0, 4).map(([name, value]) => <div key={name}><small>{name.replaceAll("_", " ")}</small><b>{Number.isFinite(value) ? value.toFixed(4) : "—"}</b></div>)}</div>}
        {experiment.held_out_test_metrics && <div className="plan-result-grid" aria-label="Selected adapter held-out test metrics">{Object.entries(experiment.held_out_test_metrics).slice(0, 4).map(([name, value]) => <div key={name}><small>Held-out {name.replaceAll("_", " ")}</small><b>{Number.isFinite(value) ? value.toFixed(4) : "—"}</b></div>)}</div>}
        {experiment.resource_budget && <div className="plan-result-grid" aria-label="Experiment resource consumption">
          {typeof experiment.resource_budget.elapsed_seconds === "number" && <div><small>Elapsed</small><b>{(experiment.resource_budget.elapsed_seconds / 60).toFixed(1)} min</b></div>}
          {typeof experiment.resource_budget.measured_training_seconds === "number" && <div><small>Training</small><b>{(experiment.resource_budget.measured_training_seconds / 60).toFixed(1)} min</b></div>}
          {typeof experiment.resource_budget.search_and_evaluation_overhead_seconds === "number" && <div><small>Search and evaluation overhead</small><b>{(experiment.resource_budget.search_and_evaluation_overhead_seconds / 60).toFixed(1)} min</b></div>}
          {typeof experiment.resource_budget.memory_budget_bytes === "number" && <div><small>Memory budget</small><b>{(experiment.resource_budget.memory_budget_bytes / 1024 ** 3).toFixed(2)} GiB</b></div>}
          {typeof experiment.resource_budget.memory_estimate?.estimated_peak_bytes === "number" && <div><small>Estimated peak · {String(experiment.resource_budget.memory_estimate.calibration_status ?? "uncalibrated")}</small><b>{(experiment.resource_budget.memory_estimate.estimated_peak_bytes / 1024 ** 3).toFixed(2)} GiB</b></div>}
        </div>}
        {experiment.compute_admission && <p className="quiet-note">Compute admission: {experiment.compute_admission.admitted ? "durable lease active" : "capacity unavailable"}{experiment.compute_admission.device_id ? ` · ${experiment.compute_admission.device_id}` : ""}{typeof experiment.compute_admission.reservation_bytes === "number" ? ` · ${(experiment.compute_admission.reservation_bytes / 1024 ** 3).toFixed(2)} GiB reserved` : ""}{experiment.compute_admission.shared_unified_memory ? " · shared system memory" : ""}</p>}
        {experiment.artifact_sha256 && <div className="model-studio-result-copy" aria-label="Exported adapter SHA-256 checksums">
          <small>Exported adapter SHA-256 checksums</small>
          {Object.entries(experiment.artifact_sha256).slice(0, 8).map(([name, digest]) => <small className="quiet-note" key={name}><code>{name}: {digest}</code></small>)}
        </div>}
        {experiment.selected_config && <p className="quiet-note">Selected configuration: {Object.entries(experiment.selected_config).map(([name, value]) => `${name}=${String(value)}`).join(" · ")}</p>}
        {(experiment.trials ?? []).slice(0, 12).map((trial, index) => <article className="model-studio-result" key={trial.id ?? `trial-${index}`}>
          <div className="model-studio-result-copy"><b>{trial.id ? trial.id.slice(0, 12) : `Trial ${index + 1}`} · {trial.status ?? "measured"}</b><small>{trial.metrics ? Object.entries(trial.metrics).slice(0, 3).map(([name, value]) => `${name} ${Number.isFinite(value) ? value.toFixed(4) : "—"}`).join(" · ") : "No metric summary available"}</small></div>
          {experiment.selected_trial_id === trial.id && <span className="status-pill success"><i />SELECTED</span>}
          {trial.is_pareto && <span className="status-pill neutral"><i />PARETO</span>}
          {trial.decision_reason && <small className="quiet-note">Decision: {trial.decision_reason}</small>}
          {trial.search_selection && <small className="quiet-note">Search choice: {trial.search_selection.method ?? "measured candidate"} from {trial.search_selection.observation_count ?? 0} prior observations{typeof trial.search_selection.predicted_uncertainty === "number" ? ` · uncertainty ${trial.search_selection.predicted_uncertainty.toFixed(3)}` : ""}</small>}
          {trial.memory_measurement && <small className="quiet-note">Memory: {trial.memory_measurement.source ?? "source unavailable"}{typeof trial.memory_measurement.peak_allocated_bytes === "number" ? ` · ${(trial.memory_measurement.peak_allocated_bytes / 1024 ** 3).toFixed(2)} GiB allocated peak` : typeof trial.memory_measurement.process_peak_rss_bytes === "number" ? ` · ${(trial.memory_measurement.process_peak_rss_bytes / 1024 ** 3).toFixed(2)} GiB process RSS` : ""}</small>}
          {(trial.stages ?? []).map((stage, stageIndex) => <small className="quiet-note" key={`${trial.id ?? index}-stage-${stageIndex}`}>
            Stage {stage.fidelity_steps ?? "?"} steps{stage.resumed ? " · continued checkpoint" : " · initial"}
            {stage.validation_metrics?.quality_score !== undefined ? ` · validation ${stage.validation_metrics.quality_score.toFixed(4)}` : ""}
            {stage.checkpoint?.completed_steps !== undefined ? ` · checkpoint ${stage.checkpoint.completed_steps}` : ""}
          </small>)}
        </article>)}
      </section>}
    </section>
    <section className="model-studio-history" aria-label="Fine-tuning job history">
      <div className="surface-head"><div><p className="surface-eyebrow">WORKSPACE JOBS</p><h3>Training history</h3></div><span className="quiet-note">{jobHistory.length} of {jobHistoryTotal}</span></div>
      {jobHistory.map((item) => (
        <article className="model-studio-result" key={item.id}>
          <div className="model-studio-result-copy"><b>{item.id.slice(0, 12)} · {item.config.model_path.split("/").filter(Boolean).at(-1) || item.config.model_path}</b><small>{item.completed_steps}/{item.config.max_steps} steps · {new Date(item.created_at).toLocaleString()}</small></div>
          <div className="model-studio-result-actions"><span className={`status-pill ${item.status === "completed" ? "success" : item.status === "failed" ? "warning" : "neutral"}`}><i />{item.status.toUpperCase()}</span><button type="button" className="button secondary-button small-button" aria-pressed={job?.id === item.id} onClick={() => setJob(item)}>{job?.id === item.id ? "Selected" : "Inspect"}</button></div>
        </article>
      ))}
      {jobHistory.length === 0 && !jobHistoryLoading && <p className="quiet-note">No saved fine-tuning jobs yet.</p>}
      {jobHistoryHasMore && <button type="button" className="button secondary-button" onClick={() => void loadJobHistory(jobHistory.length, true)} disabled={jobHistoryLoading}>{jobHistoryLoading ? "Loading…" : "Load more jobs"}</button>}
    </section>
    {error && <div className="inline-alert warning" role="alert">{error}</div>}
    {job && <section className="local-finetuning-job" role="region" aria-label="Fine-tuning job status">
      <div className="surface-head"><div><p className="surface-eyebrow">JOB {job.id.slice(0, 12)}</p><h3>Fine-tuning job</h3></div><span className={`status-pill ${job.status === "completed" ? "success" : job.status === "failed" ? "warning" : "neutral"}`}><i />{job.status.toUpperCase()}</span></div>
      {job.status === "cancelling" && <p className="quiet-note">Stopping at the next safe training boundary.</p>}
      {job.status === "finalizing" && <p className="quiet-note">Training steps are complete; KRIYA is writing adapter files. Cancellation is no longer available.</p>}
      {job.status === "cancelled" && <p className="quiet-note">Training stopped before adapter finalization. Any verified checkpoint can be resumed with the same inputs and settings.</p>}
      <div className="plan-result-grid"><div><small>Steps</small><b>{job.completed_steps}/{job.config.max_steps}</b></div><div><small>Latest loss</small><b>{typeof job.loss === "number" ? job.loss.toFixed(5) : "—"}</b></div><div><small>Output</small><b>{job.config.output_dir.split("/").filter(Boolean).at(-1) || job.config.output_dir}</b></div>{job.checkpoint && <div><small>Checkpoints</small><b>{job.checkpoint.latest_step ? `Step ${job.checkpoint.latest_step} · ${job.checkpoint.retained} retained` : "Not yet saved"}</b></div>}</div>
      {job.error && <div className="inline-alert warning" role="alert">{job.error}</div>}
      {job.result && <p className="quiet-note"><Cpu size={14} /> Adapter weights written · {job.result.dataset_rows} records · target modules: {job.result.target_modules.join(", ")}</p>}
      <pre className="local-finetuning-output" data-testid="fine-tuning-job-log">{job.logs.join("\n")}</pre>
    </section>}
  </section>;
}
