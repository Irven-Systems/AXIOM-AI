"""Commands for evaluating precomputed JSONL predictions locally."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import typer

from axiom.cli.errors import emit_error

from axiom.cli.interactive import confirm as safe_confirm
from rich.console import Console
from rich.table import Table

from axiom.evaluation.jsonl import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_LINE_BYTES,
    DEFAULT_MAX_ROWS,
    DEFAULT_MIN_EVALUATION_SLICE_SAMPLES,
    MAX_EVALUATION_SLICE_MIN_SAMPLES,
    evaluate_jsonl_stream,
)
from axiom.evaluation.calibration import (
    DEFAULT_CALIBRATION_BINS,
    DEFAULT_CALIBRATION_MAX_BYTES,
    DEFAULT_CALIBRATION_MAX_LINE_BYTES,
    DEFAULT_CALIBRATION_MAX_ROWS,
    evaluate_calibration_jsonl_stream,
)
from axiom.evaluation.ranking import (
    DEFAULT_RANKING_KS,
    DEFAULT_RANKING_MAX_BYTES,
    DEFAULT_RANKING_MAX_LINE_BYTES,
    DEFAULT_RANKING_MAX_ROWS,
    evaluate_ranking_jsonl_stream,
)
from axiom.evaluation.service import persist_evaluation_run
from axiom.evaluation.experiments import compare_experiment_evaluations
from axiom.evaluation.store import EvaluationStore
from axiom.path_safety import open_regular_file

console = Console()


def register_evaluation_cli(app: typer.Typer) -> None:
    @app.command("run")
    def evaluation_run(
        path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
        prediction_field: str = typer.Option(..., "--prediction-field"),
        reference_field: str = typer.Option(..., "--reference-field"),
        split_field: str | None = typer.Option(None, "--split-field"),
        split_value: str | None = typer.Option(None, "--split-value"),
        slice_field: str | None = typer.Option(None, "--slice-field", help="Aggregate metrics by a categorical field without returning its value."),
        max_slices: int = typer.Option(20, "--max-slices", min=1, max=100, help="Maximum distinct aggregate-only slices (1–100)."),
        min_slice_samples: int = typer.Option(DEFAULT_MIN_EVALUATION_SLICE_SAMPLES, "--min-slice-samples", min=1, max=MAX_EVALUATION_SLICE_MIN_SAMPLES, help="Minimum rows required before a slice group is disclosed (1–10000)."),
        name: str | None = typer.Option(None, "--name"),
        model_label: str | None = typer.Option(None, "--model-label"),
        baseline: bool = typer.Option(False, "--baseline", help="Mark this immutable run as a comparison baseline."),
        baseline_run_id: str | None = typer.Option(None, "--baseline-run-id"),
        experiment_id: str | None = typer.Option(None, "--experiment-id", help="Link this evaluation to a saved experiment snapshot."),
        metric: str = typer.Option("token_f1_micro", "--regression-metric"),
        tolerance: float = typer.Option(0.05, "--regression-tolerance", min=0, max=1),
        max_bytes: int = typer.Option(DEFAULT_MAX_BYTES, min=1, max=256 * 1024 * 1024),
        max_rows: int = typer.Option(DEFAULT_MAX_ROWS, min=1, max=500_000),
        max_line_bytes: int = typer.Option(DEFAULT_MAX_LINE_BYTES, min=1, max=8 * 1024 * 1024),
        json_output: bool = typer.Option(False, "--json", help="Emit the complete report as JSON."),
    ) -> None:
        """Score existing predictions against references; no model is executed."""
        if name is not None and (not name.strip() or len(name) > 120):
            _error("Evaluation names must contain 1 to 120 characters.")
        if model_label is not None and len(model_label) > 256:
            _error("Model labels cannot exceed 256 characters.")
        if baseline_run_id is not None and (not baseline_run_id or len(baseline_run_id) > 64):
            _error("Baseline run IDs must contain 1 to 64 characters.")
        if slice_field is not None and (
            not slice_field.strip()
            or len(slice_field) > 160
            or slice_field in {prediction_field, reference_field}
        ):
            _error("Slice field must be a distinct non-empty field name no longer than 160 characters.")
        if metric not in {"exact_match", "normalized_exact_match", "token_f1_micro"}:
            _error("Choose exact_match, normalized_exact_match, or token_f1_micro as the regression metric.")
        if not math.isfinite(tolerance) or not 0 <= tolerance <= 1:
            _error("Regression tolerance must be a finite number between 0 and 1.")
        try:
            source = path.expanduser().resolve(strict=True)
            if not source.is_file() or source.suffix.casefold() != ".jsonl":
                _error("Evaluation input must be a regular .jsonl file.")
            try:
                data_root = (Path.cwd() / "data").resolve(strict=True)
                report_path = source.relative_to(data_root).as_posix()
            except (FileNotFoundError, ValueError):
                report_path = str(source)

            with open_regular_file(source) as stream:
                before = os.fstat(stream.fileno())
                report = evaluate_jsonl_stream(
                    stream,
                    path=report_path,
                    file_name=source.name,
                    file_size_bytes=before.st_size,
                    prediction_field=prediction_field,
                    reference_field=reference_field,
                    split_field=split_field,
                    split_value=split_value,
                    slice_field=slice_field,
                    max_slices=max_slices,
                    min_slice_samples=min_slice_samples,
                    max_bytes=max_bytes,
                    max_rows=max_rows,
                    max_line_bytes=max_line_bytes,
                )
                after = os.fstat(stream.fileno())
                if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                    after.st_size, after.st_mtime_ns, after.st_ino
                ):
                    _error("Dataset changed during evaluation; retry against a stable file.")

        except (OSError, TimeoutError, ValueError) as exc:
            _error(str(exc))

        try:
            record = persist_evaluation_run(
                report,
                name=name or f"{source.stem} offline evaluation",
                model_label=model_label,
                baseline=baseline,
                baseline_run_id=baseline_run_id,
                regression_metric=metric,
                regression_tolerance=tolerance,
                experiment_id=experiment_id,
            )
        except (OSError, TimeoutError, ValueError, RuntimeError) as exc:
            _error(f"Evaluation report could not be saved: {exc}")
        comparison = record.get("comparison")
        if json_output:
            console.print_json(json.dumps({"run": record}, ensure_ascii=False, allow_nan=False))
            return
        console.print(f"Saved offline evaluation [cyan]{record['id']}[/cyan] · {record['status']}")
        console.print(f"Samples: {report['counts']['valid_samples']:,}")
        for metric_name, score in report["metrics"].items():
            console.print(f"{metric_name}: {score:.4f}")
        bootstrap = report["bootstrap_confidence_intervals"]
        aggregate_intervals = bootstrap["aggregate"]
        exact_interval = aggregate_intervals["metrics"]["exact_match"]
        f1_interval = aggregate_intervals["metrics"]["token_f1_micro"]
        console.print(
            f"Bootstrap 95% row intervals ({bootstrap['replicates']} resamples): "
            f"exact match {exact_interval['low']:.4f}–{exact_interval['high']:.4f} · "
            f"token F1 {f1_interval['low']:.4f}–{f1_interval['high']:.4f} · "
            f"{aggregate_intervals['sampled_rows']:,}/{aggregate_intervals['source_rows']:,} "
            f"aggregate rows sampled ({bootstrap['scope'].replace('_', ' ')})"
        )
        if report.get("slices", {}).get("enabled"):
            slices = report["slices"]
            console.print(
                f"Aggregate slices: {len(slices['groups'])}/{slices['max_groups']} groups · "
                f"{slices['suppressed_groups']} suppressed small groups · "
                f"{slices['coverage']['reported_row_coverage']:.1%} row coverage · "
                f"{report['counts']['slice_unavailable_rows']} rows without a usable category · "
                f"{report['counts']['slice_overflow_rows']} rows beyond the group limit"
            )
            for group in slices["groups"]:
                console.print(
                    f"  {group['id']} · n={group['samples']} · "
                    f"exact={group['metrics']['exact_match']:.4f} · "
                    f"token-F1={group['metrics']['token_f1_micro']:.4f} · "
                    f"bootstrap-F1-95%="
                    f"{group['bootstrap_confidence_intervals']['metrics']['token_f1_micro']['low']:.4f}–"
                    f"{group['bootstrap_confidence_intervals']['metrics']['token_f1_micro']['high']:.4f}"
                )
        if comparison:
            if comparison["status"] == "unavailable":
                console.print(f"Baseline gate: unavailable ({comparison['reason']})")
            else:
                console.print(f"Baseline gate: {comparison['status']} ({comparison['delta']:+.4f})")
        console.print("No model inference was run; only precomputed outputs were scored.")

    @app.command("calibration")
    def evaluation_calibration(
        path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
        example_id_field: str = typer.Option("example_id", "--example-id-field"),
        label_field: str = typer.Option("label", "--label-field"),
        probabilities_field: str = typer.Option("probabilities", "--probabilities-field"),
        bins: int = typer.Option(DEFAULT_CALIBRATION_BINS, "--bins", min=2, max=50),
        max_bytes: int = typer.Option(DEFAULT_CALIBRATION_MAX_BYTES, "--max-bytes", min=1, max=256 * 1024 * 1024),
        max_rows: int = typer.Option(DEFAULT_CALIBRATION_MAX_ROWS, "--max-rows", min=1, max=500_000),
        max_line_bytes: int = typer.Option(DEFAULT_CALIBRATION_MAX_LINE_BYTES, "--max-line-bytes", min=1, max=8 * 1024 * 1024),
        json_output: bool = typer.Option(False, "--json", help="Emit aggregate calibration metrics as JSON."),
    ) -> None:
        """Evaluate multiclass probability calibration from precomputed outputs."""
        try:
            source = path.expanduser().resolve(strict=True)
            if not source.is_file() or source.suffix.casefold() != ".jsonl":
                _error("Calibration evaluation input must be a regular .jsonl file.")
            try:
                data_root = (Path.cwd() / "data").resolve(strict=True)
                report_path = source.relative_to(data_root).as_posix()
            except (FileNotFoundError, ValueError):
                report_path = str(source)
            with open_regular_file(source) as stream:
                before = os.fstat(stream.fileno())
                report = evaluate_calibration_jsonl_stream(
                    stream,
                    path=report_path,
                    file_name=source.name,
                    file_size_bytes=before.st_size,
                    example_id_field=example_id_field,
                    label_field=label_field,
                    probabilities_field=probabilities_field,
                    bins=bins,
                    max_bytes=max_bytes,
                    max_rows=max_rows,
                    max_line_bytes=max_line_bytes,
                )
                after = os.fstat(stream.fileno())
                if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                    after.st_size, after.st_mtime_ns, after.st_ino
                ):
                    _error("Calibration dataset changed during evaluation; retry against a stable file.")
        except (OSError, TimeoutError, ValueError) as exc:
            _error(str(exc))
        if json_output:
            console.print_json(json.dumps({"report": report}, ensure_ascii=False, allow_nan=False))
            return
        metrics = report["metrics"]
        console.print(
            f"Calibrated {report['counts']['examples_evaluated']:,} examples · "
            f"{report['counts']['classes']} classes · "
            f"{'partial scan' if report['truncated'] else 'complete scan'}"
        )
        table = Table(title="Probability calibration")
        table.add_column("Metric")
        table.add_column("Score", justify="right")
        table.add_row("Accuracy", f"{metrics['accuracy']:.4f}")
        table.add_row("Multiclass Brier score", f"{metrics['brier_score']:.4f}")
        table.add_row("Log loss", f"{metrics['log_loss']:.4f}")
        table.add_row("Top-label ECE", f"{metrics['expected_calibration_error']:.4f}")
        console.print(table)
        console.print(
            f"Expected calibration error uses {report['configuration']['bin_count']} "
            "equal-width confidence bins. No classifier was executed."
        )


    @app.command("ranking")
    def evaluation_ranking(
        path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
        query_id_field: str = typer.Option("query_id", "--query-id-field"),
        ranked_ids_field: str = typer.Option("ranked_document_ids", "--ranked-ids-field"),
        relevance_field: str = typer.Option("relevance", "--relevance-field"),
        ks: list[int] = typer.Option(list(DEFAULT_RANKING_KS), "--k", min=1, max=100, help="Ranking cutoff; repeat to add values, e.g. --k 1 --k 5 --k 10."),
        max_bytes: int = typer.Option(DEFAULT_RANKING_MAX_BYTES, "--max-bytes", min=1, max=256 * 1024 * 1024),
        max_rows: int = typer.Option(DEFAULT_RANKING_MAX_ROWS, "--max-rows", min=1, max=500_000),
        max_line_bytes: int = typer.Option(DEFAULT_RANKING_MAX_LINE_BYTES, "--max-line-bytes", min=1, max=8 * 1024 * 1024),
        json_output: bool = typer.Option(False, "--json", help="Emit the aggregate ranking report as JSON."),
    ) -> None:
        """Evaluate ranked retrieval outputs against graded relevance labels."""
        try:
            source = path.expanduser().resolve(strict=True)
            if not source.is_file() or source.suffix.casefold() != ".jsonl":
                _error("Ranking evaluation input must be a regular .jsonl file.")
            try:
                data_root = (Path.cwd() / "data").resolve(strict=True)
                report_path = source.relative_to(data_root).as_posix()
            except (FileNotFoundError, ValueError):
                report_path = str(source)
            with open_regular_file(source) as stream:
                before = os.fstat(stream.fileno())
                report = evaluate_ranking_jsonl_stream(
                    stream,
                    path=report_path,
                    file_name=source.name,
                    file_size_bytes=before.st_size,
                    query_id_field=query_id_field,
                    ranked_ids_field=ranked_ids_field,
                    relevance_field=relevance_field,
                    ks=ks,
                    max_bytes=max_bytes,
                    max_rows=max_rows,
                    max_line_bytes=max_line_bytes,
                )
                after = os.fstat(stream.fileno())
                if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                    after.st_size, after.st_mtime_ns, after.st_ino
                ):
                    _error("Ranking dataset changed during evaluation; retry against a stable file.")
        except (OSError, TimeoutError, ValueError) as exc:
            _error(str(exc))
        if json_output:
            console.print_json(json.dumps({"report": report}, ensure_ascii=False, allow_nan=False))
            return
        console.print(
            f"Ranked {report['counts']['queries_evaluated']:,} queries · "
            f"{'partial scan' if report['truncated'] else 'complete scan'} · "
            f"cutoffs {', '.join(str(value) for value in report['cutoffs'])}"
        )
        table = Table(title="Offline ranking metrics")
        table.add_column("Cutoff", justify="right")
        table.add_column("Recall", justify="right")
        table.add_column("MRR", justify="right")
        table.add_column("MAP", justify="right")
        table.add_column("nDCG", justify="right")
        for cutoff in report["cutoffs"]:
            values = report["metrics_at_k"][str(cutoff)]
            table.add_row(
                str(cutoff),
                f"{values[f'recall@{cutoff}']:.4f}",
                f"{values[f'mrr@{cutoff}']:.4f}",
                f"{values[f'map@{cutoff}']:.4f}",
                f"{values[f'ndcg@{cutoff}']:.4f}",
            )
        console.print(table)
        console.print(report["scope_note"])


    @app.command("compare-experiments")
    def evaluation_compare_experiments(
        baseline_experiment_id: str,
        candidate_experiment_id: str,
        metric: str = typer.Option("token_f1_micro", "--metric"),
        json_output: bool = typer.Option(False, "--json", help="Emit the complete statistical comparison as JSON."),
    ) -> None:
        """Statistically compare repeated offline evaluation runs linked to two saved experiments."""
        try:
            report = compare_experiment_evaluations(
                baseline_experiment_id,
                candidate_experiment_id,
                metric=metric,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            _error(str(exc))
        if json_output:
            console.print_json(json.dumps(report, ensure_ascii=False, allow_nan=False))
            return
        table = Table(title=f"Experiment comparison · {report['metric']}")
        table.add_column("Group")
        table.add_column("Replicates", justify="right")
        table.add_column("Mean", justify="right")
        table.add_column("Std dev", justify="right")
        table.add_column("Range")
        for label, entry in (("Baseline", report["baseline"]), ("Candidate", report["candidate"])):
            deviation = "n/a" if entry["sample_standard_deviation"] is None else f"{entry['sample_standard_deviation']:.6f}"
            table.add_row(
                label,
                str(entry["replicate_count"]),
                f"{entry['mean']:.6f}",
                deviation,
                f"{entry['minimum']:.4f}–{entry['maximum']:.4f}",
            )
        console.print(table)
        difference = report["difference"]
        console.print(f"Candidate − baseline mean: {difference['candidate_minus_baseline_mean']:+.6f} ({difference['direction']}).")
        test = report["statistical_test"]
        if test["status"] == "degenerate_zero_variance":
            note = test.get("note") or (
                "Both groups have zero within-group variance; an inferential p-value is undefined."
            )
            console.print(f"Statistical test undefined: {note}")
        elif test["status"] == "insufficient_replicates":
            console.print("Statistical test unavailable: at least two complete replicates per group are required.")
        elif test["p_value"] is None:
            console.print("Statistical test unavailable: no inferential p-value is available.")
        else:
            console.print(f"Welch two-sided p-value: {test['p_value']:.6g}")
        console.print(report["scope_note"])

    @app.command("list")
    def evaluation_list(
        limit: int = typer.Option(20, min=1, max=1000),
        offset: int = typer.Option(0, min=0, max=1_000_000),
        json_output: bool = typer.Option(False, "--json"),
    ) -> None:
        """List saved offline evaluation reports."""
        try:
            page = EvaluationStore().list_page(limit=limit, offset=offset)
        except (OSError, ValueError) as exc:
            _error(f"Evaluation history is invalid: {exc}")
        runs = page["runs"]
        if json_output:
            console.print_json(json.dumps(page, ensure_ascii=False))
            return
        if not runs:
            console.print("No saved evaluation reports.")
            return
        table = Table(title="Offline evaluation reports")
        table.add_column("ID", style="cyan")
        table.add_column("Name")
        table.add_column("Samples", justify="right")
        table.add_column("Token F1", justify="right")
        table.add_column("Status")
        for run in runs:
            report = run.get("report", {})
            comparison = run.get("comparison")
            if run.get("baseline"):
                status = "baseline"
            elif run.get("status") == "partial":
                status = "partial · gate unavailable" if isinstance(comparison, dict) else "partial"
            elif isinstance(comparison, dict) and comparison.get("status") == "unavailable":
                status = f"gate unavailable: {comparison.get('reason', 'unknown reason')}"
            elif isinstance(comparison, dict):
                status = str(comparison.get("status", run.get("status", "unknown")))
            else:
                status = str(run.get("status", "unknown"))
            table.add_row(
                str(run.get("id", ""))[:12],
                str(run.get("name", "Unnamed")),
                str(report.get("counts", {}).get("valid_samples", 0)),
                f"{report.get('metrics', {}).get('token_f1_micro', 0):.4f}",
                status,
            )
        console.print(table)

    @app.command("show")
    def evaluation_show(run_id: str) -> None:
        """Show an immutable evaluation report by its ID."""
        try:
            run = EvaluationStore().get(run_id)
        except (OSError, ValueError) as exc:
            _error(f"Evaluation history is invalid: {exc}")
        if run is None:
            _error(f"Evaluation run not found: {run_id}")
        console.print_json(json.dumps(run, ensure_ascii=False))

    @app.command("delete")
    def evaluation_delete(
        run_id: str,
        yes: bool = typer.Option(False, "--yes", help="Delete without an interactive confirmation."),
    ) -> None:
        """Delete one saved evaluation report."""
        if not yes and not safe_confirm(f"Delete evaluation report {run_id}?", default=False):
            console.print("Cancelled.")
            return
        try:
            deleted = EvaluationStore().delete(run_id)
        except (OSError, TimeoutError, ValueError) as exc:
            _error(f"Evaluation history could not be updated: {exc}")
        if deleted is None:
            _error(f"Evaluation run not found: {run_id}")
        console.print_json(json.dumps({"deleted": deleted}, ensure_ascii=False))


def _error(message: str) -> Any:
    emit_error(message, code="evaluation_error")