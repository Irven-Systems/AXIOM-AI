"""Commands for actual local LoRA fine-tuning and persisted job inspection."""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

import typer

from kriya.cli.errors import emit_error
from rich.console import Console
from rich.table import Table

from kriya.core.fine_tuning import (
    ActiveFineTuningJobError,
    FineTuningError,
    cancel_finetuning_job,
    get_job,
    list_jobs,
    list_jobs_page,
    run_finetuning_inline,
)
from kriya.core.autonomous_training import (
    AutonomousTrainingError,
    AutonomousTrainingRequest,
    cancel_autonomous_experiment,
    get_autonomous_experiment,
    run_autonomous_experiment,
)

console = Console()


def _fail(message: str) -> None:
    emit_error(message, code="fine_tuning_error")


def _parse_time_budget(value: str) -> int:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(s|m|h|d)\s*", value, flags=re.IGNORECASE)
    if not match:
        raise ValueError("Time budget must use seconds, minutes, hours, or days (for example 2h).")
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    try:
        seconds = Decimal(match.group(1)) * units[match.group(2).lower()]
    except (InvalidOperation, ValueError):
        raise ValueError("Time budget must be a finite positive duration.") from None
    if not seconds.is_finite() or seconds != seconds.to_integral_value():
        raise ValueError("Time budget must resolve to a whole number of seconds.")
    return int(seconds)


def _parse_memory_budget(value: str) -> int:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(b|kb|mb|gb|tb|kib|mib|gib|tib)\s*", value, flags=re.IGNORECASE)
    if not match:
        raise ValueError("VRAM budget must include a unit, such as 14GB or 14336MiB.")
    unit = match.group(2).lower()
    powers = {"b": (1, 1), "kb": (1000, 1), "mb": (1000, 2), "gb": (1000, 3), "tb": (1000, 4),
              "kib": (1024, 1), "mib": (1024, 2), "gib": (1024, 3), "tib": (1024, 4)}
    base, exponent = powers[unit]
    try:
        amount = Decimal(match.group(1)) * (base**exponent)
    except (InvalidOperation, ValueError):
        raise ValueError("VRAM budget must be a finite positive size.") from None
    if not amount.is_finite() or amount != amount.to_integral_value():
        raise ValueError("VRAM budget must resolve to a whole number of bytes.")
    return int(amount)


def register(train_app: typer.Typer) -> None:
    @train_app.command("auto")
    def train_auto(
        model: str = typer.Option(..., "--model", help="Local causal-LM model directory inside the workspace."),
        dataset: str = typer.Option(..., "--dataset", help="Local JSONL dataset inside the workspace."),
        vram_budget: str | None = typer.Option(None, "--vram-budget", help="Hard local memory budget, for example 14GB or 10GiB."),
        time_budget: str = typer.Option("2h", "--time-budget", help="Total wall-clock budget, for example 45m or 2h."),
        objective: Literal["accuracy", "quality", "speed", "balanced"] = typer.Option("accuracy", "--objective", help="Validation objective used for promotion and selection."),
        output_dir: str | None = typer.Option(None, "--output-dir", help="New or empty workspace output directory; defaults under outputs/kriya-auto/."),
        max_steps: int = typer.Option(12, "--max-steps", min=1, max=1000, help="Maximum optimizer steps for promoted candidates."),
        max_trials: int = typer.Option(6, "--max-trials", min=2, max=12, help="Maximum measured candidate configurations."),
        sequence_length: int = typer.Option(128, "--sequence-length", min=32, max=2048, help="Maximum tokens per training example."),
        text_field: str = typer.Option("text", "--text-field", help="Dataset JSON string field to train on."),
        seed: int = typer.Option(1729, "--seed", min=0, max=2_147_483_647, help="Deterministic seed for dataset splits and candidate search."),
        experiment_id: str | None = typer.Option(None, "--experiment-id", help="Optional durable experiment ID."),
        json_output: bool = typer.Option(False, "--json", help="Print the full reproducible experiment report as JSON."),
    ) -> None:
        """Train, evaluate, export and reload the best measured local adapter."""
        try:
            request = AutonomousTrainingRequest(
                model_path=model,
                dataset_path=dataset,
                output_dir=output_dir,
                objective=objective,
                time_budget_seconds=_parse_time_budget(time_budget),
                memory_budget_bytes=_parse_memory_budget(vram_budget) if vram_budget else None,
                max_steps=max_steps,
                max_trials=max_trials,
                sequence_length=sequence_length,
                text_field=text_field,
                seed=seed,
                experiment_id=experiment_id,
            )
            report = run_autonomous_experiment(request, workspace_root=Path.cwd().resolve())
        except (AutonomousTrainingError, FineTuningError, OSError, TimeoutError, ValueError) as exc:
            _fail(str(exc))
            return
        if json_output:
            console.print_json(json.dumps(report, ensure_ascii=False, allow_nan=False))
            return
        console.print(f"[green]Autonomous training completed.[/green] Experiment: {report['experiment_id']}")
        console.print(f"Selected configuration: {report['selected_config']} · validation quality {report['selected_validation_metrics']['quality_score']:.4f}")
        console.print(f"Adapter: {report['adapter']['path']}")
        console.print(f"Reload verification: {report['adapter']['reload_check']['status']} on {report['adapter']['reload_check']['device']}")

    @train_app.command("auto-status")
    def train_auto_status(
        experiment_id: str = typer.Argument(..., help="Durable autonomous experiment ID."),
        json_output: bool = typer.Option(False, "--json", help="Print the durable experiment record as JSON."),
    ) -> None:
        """Inspect one persisted autonomous training experiment."""
        try:
            record = get_autonomous_experiment(experiment_id, workspace_root=Path.cwd().resolve())
        except (AutonomousTrainingError, FineTuningError, OSError, ValueError) as exc:
            _fail(str(exc))
            return
        if record is None:
            _fail("Autonomous experiment was not found.")
            return
        if json_output:
            console.print_json(json.dumps(record, ensure_ascii=False, allow_nan=False))
        else:
            console.print_json(json.dumps(record, ensure_ascii=False, allow_nan=False))

    @train_app.command("auto-cancel")
    def train_auto_cancel(
        experiment_id: str = typer.Argument(..., help="Durable autonomous experiment ID."),
        json_output: bool = typer.Option(False, "--json", help="Print the updated durable experiment record as JSON."),
    ) -> None:
        """Request a safe pause for a running autonomous experiment."""
        try:
            record = cancel_autonomous_experiment(experiment_id, workspace_root=Path.cwd().resolve())
        except (AutonomousTrainingError, FineTuningError, OSError, ValueError) as exc:
            _fail(str(exc))
            return
        if record is None:
            _fail("Autonomous experiment was not found.")
            return
        if json_output:
            console.print_json(json.dumps(record, ensure_ascii=False, allow_nan=False))
        else:
            console.print(f"Experiment {experiment_id} is {record.get('status', 'unknown')}.")

    @train_app.command("auto-resume")
    def train_auto_resume(
        experiment_id: str = typer.Argument(..., help="Durable autonomous experiment ID."),
        json_output: bool = typer.Option(False, "--json", help="Print the resumed durable experiment record as JSON."),
    ) -> None:
        """Resume a paused autonomous experiment from its verified checkpoints."""
        try:
            record = get_autonomous_experiment(experiment_id, workspace_root=Path.cwd().resolve())
            if record is None:
                _fail("Autonomous experiment was not found.")
                return
            raw_request = record.get("request")
            if not isinstance(raw_request, dict):
                _fail("Persisted experiment request is unavailable; it cannot be resumed safely.")
                return
            report = run_autonomous_experiment(
                AutonomousTrainingRequest(**raw_request),
                workspace_root=Path.cwd().resolve(),
            )
        except (AutonomousTrainingError, FineTuningError, OSError, ValueError) as exc:
            _fail(str(exc))
            return
        if json_output:
            console.print_json(json.dumps(report, ensure_ascii=False, allow_nan=False))
        else:
            console.print(f"[green]Autonomous experiment {experiment_id} completed.[/green]")

    @train_app.command("run")
    def train_run(
        model_path: str = typer.Option(..., "--model-path", help="Existing local Transformers model directory."),
        dataset_path: str = typer.Option(..., "--dataset", help="Local JSONL file with training text."),
        output_dir: str = typer.Option(..., "--output-dir", help="Local adapter output directory governed by --output-policy."),
        text_field: str = typer.Option("text", "--text-field", help="JSON string field to train on; defaults to text."),
        max_steps: int = typer.Option(20, min=1, max=1000, help="Maximum optimization steps (1–1000)."),
        sequence_length: int = typer.Option(512, min=32, max=2048, help="Maximum tokens per example (32–2048)."),
        learning_rate: float = typer.Option(0.0001, min=0.000001, max=0.01, help="LoRA learning rate."),
        learning_rate_policy: Literal["constant", "loss_plateau"] = typer.Option("constant", "--learning-rate-policy", help="Schedule: constant or loss_plateau."),
        learning_rate_factor: float = typer.Option(0.5, "--learning-rate-factor", min=0.1, max=0.9, help="Multiply the learning rate by this factor after a plateau."),
        learning_rate_patience: int = typer.Option(2, "--learning-rate-patience", min=1, max=100, help="Consecutive non-improving steps before reducing the rate."),
        minimum_learning_rate: float = typer.Option(0.000001, "--minimum-learning-rate", min=0.000001, max=0.01, help="Lower bound for adaptive learning-rate reductions."),
        learning_rate_improvement_threshold: float = typer.Option(0.001, "--learning-rate-improvement-threshold", min=0, max=0.5, help="Minimum relative loss improvement that resets plateau patience."),
        lora_rank: int = typer.Option(8, min=1, max=64, help="LoRA adapter rank (1–64)."),
        checkpoint_interval: int = typer.Option(0, "--checkpoint-interval", min=0, max=1000, help="Save resumable checkpoints every N optimizer steps; 0 disables checkpoints."),
        adaptive_recovery: bool = typer.Option(False, "--adaptive-recovery/--no-adaptive-recovery", help="Retry accelerator OOMs with a shorter sequence and persist the effective length in checkpoints."),
        output_policy: str = typer.Option("empty", "--output-policy", help="Output directory policy: new, empty, or resume."),
        json_output: bool = typer.Option(False, "--json", help="Print the final job record as JSON."),
    ) -> None:
        """Actually train a local LoRA adapter. This may use substantial CPU/GPU memory."""
        config = {
            "model_path": model_path,
            "dataset_path": dataset_path,
            "output_dir": output_dir,
            "text_field": text_field,
            "max_steps": max_steps,
            "sequence_length": sequence_length,
            "learning_rate": learning_rate,
            "learning_rate_policy": learning_rate_policy,
            "learning_rate_factor": learning_rate_factor,
            "learning_rate_patience": learning_rate_patience,
            "minimum_learning_rate": minimum_learning_rate,
            "learning_rate_improvement_threshold": learning_rate_improvement_threshold,
            "lora_rank": lora_rank,
            "checkpoint_interval": checkpoint_interval,
            "adaptive_recovery": adaptive_recovery,
            "output_policy": output_policy,
        }
        def progress(job: dict[str, Any]) -> None:
            if json_output:
                return
            steps = job.get("completed_steps", 0)
            loss = job.get("loss")
            console.print(f"[cyan]Step {steps}/{job.get('config', {}).get('max_steps', max_steps)}[/cyan]" + (f" · loss {loss:.5f}" if isinstance(loss, (int, float)) else ""))
        try:
            job = run_finetuning_inline(config, on_progress=progress)
        except (ValueError, FineTuningError, ActiveFineTuningJobError) as exc:
            _fail(str(exc))
        if json_output:
            console.print_json(json.dumps(job, ensure_ascii=False))
            if job.get("status") != "completed":
                raise typer.Exit(code=1)
        elif job.get("status") == "completed":
            result = job.get("result", {})
            console.print(f"[green]Fine-tuning completed.[/green] Adapter: {result.get('output_dir', output_dir)}")
            console.print(f"Job ID: {job.get('id')} · rows: {result.get('dataset_rows')} · steps: {job.get('completed_steps')}")
        else:
            _fail(str(job.get("error") or "Fine-tuning job did not complete."))

    @train_app.command("jobs")
    def train_jobs(
        limit: int = typer.Option(20, min=1, max=100, help="Maximum saved jobs to list."),
        offset: int = typer.Option(0, min=0, max=5000, help="Number of matching jobs to skip."),
        json_output: bool = typer.Option(False, "--json", help="Print page metadata and jobs as JSON."),
    ) -> None:
        """List a bounded page of recent local fine-tuning jobs."""
        try:
            page = list_jobs_page(limit=limit, offset=offset)
            jobs = page["jobs"]
        except (ValueError, FineTuningError) as exc:
            _fail(str(exc))
        if json_output:
            console.print_json(json.dumps(page, ensure_ascii=False))
            return
        if not jobs:
            console.print("No local fine-tuning jobs on this page. Use `kriya train run --help` to start one.")
            return
        table = Table(title=f"Local fine-tuning jobs · {offset + 1}–{offset + len(jobs)} of {page['total']}")
        for column in ("ID", "Status", "Steps", "Model", "Updated"):
            table.add_column(column)
        for job in jobs:
            config = job.get("config", {})
            table.add_row(
                str(job.get("id", ""))[:12], str(job.get("status", "unknown")).upper(),
                f"{job.get('completed_steps', 0)}/{config.get('max_steps', '?')}",
                str(config.get("model_path", ""))[-32:], str(job.get("updated_at", "")),
            )
        console.print(table)
        if page["truncated"]:
            console.print(f"History scan capped at {page['scan_limit']:,} newest job records.")
        if page["has_more"]:
            next_offset = offset + len(jobs)
            console.print(f"Next page: kriya train jobs --limit {limit} --offset {next_offset}")

    @train_app.command("cancel")
    def train_cancel(
        job_id: str = typer.Argument(..., help="Full ID of the local fine-tuning job."),
        json_output: bool = typer.Option(False, "--json", help="Print the updated job and cancellation contract as JSON."),
    ) -> None:
        """Request cooperative cancellation before adapter finalization."""
        try:
            job = cancel_finetuning_job(job_id)
        except (ValueError, FineTuningError) as exc:
            _fail(str(exc))
        if job is None:
            _fail("Fine-tuning job was not found.")
        if json_output:
            console.print_json(json.dumps(job, ensure_ascii=False))
            return
        status = job.get("status")
        if status == "cancelling":
            console.print("Cancellation requested; the worker will stop at its next safe training boundary.")
        else:
            contract = job.get("cancellation")
            reason = (
                contract.get("unavailable_reason")
                if isinstance(contract, dict)
                else None
            ) or "not_cancellable"
            console.print(f"Cancellation was not started: job status is {status} ({reason}).")

    @train_app.command("status")
    def train_status(
        job_id: str | None = typer.Argument(None, help="A full job ID; omit to show the recent jobs."),
        json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
    ) -> None:
        """Inspect one saved job or list recent jobs."""
        try:
            job = get_job(job_id) if job_id else None
            jobs = list_jobs(20) if not job_id else []
        except (ValueError, FineTuningError) as exc:
            _fail(str(exc))
        if job_id and job is None:
            _fail("Fine-tuning job was not found.")
        if json_output:
            console.print_json(json.dumps(job if job_id else {"jobs": jobs}, ensure_ascii=False))
        elif job_id and job:
            console.print_json(json.dumps(job, ensure_ascii=False))
        else:
            console.print("No job ID supplied; showing recent jobs. Use `kriya train jobs` for a table.")
            console.print_json(json.dumps({"jobs": jobs}, ensure_ascii=False))
