from __future__ import annotations

from typer.testing import CliRunner
from typer.main import get_command

from kriya.cli.main import app


def test_train_help_exposes_real_fine_tuning_commands():
    runner = CliRunner()
    help_result = runner.invoke(app, ["--no-banner", "train", "--help"])
    assert help_result.exit_code == 0, help_result.output
    assert "run" in help_result.output
    assert "jobs" in help_result.output
    assert "status" in help_result.output
    assert "cancel" in help_result.output
    assert "auto" in help_result.output
    assert "auto-status" in help_result.output
    assert "auto-cancel" in help_result.output
    assert "auto-resume" in help_result.output


def test_train_auto_parses_budgets_and_calls_shared_engine(monkeypatch):
    import json
    from kriya.cli import fine_tuning as cli_fine_tuning

    observed = {}
    expected = {
        "experiment_id": "engine-test", "status": "completed",
        "selected_config": {"lora_rank": 8},
        "selected_validation_metrics": {"quality_score": 0.81},
        "adapter": {"path": "outputs/adapter", "reload_check": {"status": "passed", "device": "cpu"}},
    }

    def fake_run(request, *, workspace_root):
        observed["request"] = request
        observed["workspace_root"] = workspace_root
        return expected

    monkeypatch.setattr(cli_fine_tuning, "run_autonomous_experiment", fake_run)
    result = CliRunner().invoke(app, [
        "--no-banner", "train", "auto", "--model", "models/qwen",
        "--dataset", "data/train.jsonl", "--vram-budget", "14GB",
        "--time-budget", "2h", "--objective", "accuracy", "--max-steps", "3",
        "--max-trials", "2", "--seed", "42", "--json",
    ])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == expected
    assert observed["request"].memory_budget_bytes == 14_000_000_000
    assert observed["request"].time_budget_seconds == 7200
    assert observed["request"].objective == "accuracy"
    assert observed["request"].seed == 42
    assert observed["workspace_root"].is_absolute()


def test_train_auto_lifecycle_commands_use_shared_durable_helpers(monkeypatch):
    import json
    from kriya.cli import fine_tuning as cli_fine_tuning

    calls = []
    record = {
        "id": "experiment-123",
        "status": "paused",
        "request": {
            "model_path": "models/base", "dataset_path": "data/train.jsonl",
            "objective": "accuracy", "time_budget_seconds": 60, "max_steps": 2,
            "max_trials": 2, "sequence_length": 32, "text_field": "text", "seed": 1729,
            "experiment_id": "experiment-123",
        },
    }
    monkeypatch.setattr(
        cli_fine_tuning,
        "get_autonomous_experiment",
        lambda experiment_id, *, workspace_root: calls.append(("status", experiment_id, workspace_root)) or record,
    )
    monkeypatch.setattr(
        cli_fine_tuning,
        "cancel_autonomous_experiment",
        lambda experiment_id, *, workspace_root: calls.append(("cancel", experiment_id, workspace_root)) or record,
    )
    monkeypatch.setattr(
        cli_fine_tuning,
        "run_autonomous_experiment",
        lambda request, *, workspace_root: calls.append(("resume", request.experiment_id, workspace_root)) or {"experiment_id": request.experiment_id, "status": "completed"},
    )

    runner = CliRunner()
    status = runner.invoke(app, ["--no-banner", "train", "auto-status", "experiment-123", "--json"])
    cancel = runner.invoke(app, ["--no-banner", "train", "auto-cancel", "experiment-123", "--json"])
    resume = runner.invoke(app, ["--no-banner", "train", "auto-resume", "experiment-123", "--json"])
    assert status.exit_code == 0, status.output
    assert cancel.exit_code == 0, cancel.output
    assert resume.exit_code == 0, resume.output
    assert json.loads(status.stdout) == record
    assert json.loads(cancel.stdout) == record
    assert json.loads(resume.stdout)["status"] == "completed"
    assert [call[0] for call in calls] == ["status", "cancel", "status", "resume"]


def test_train_run_exposes_required_input_options():
    command = get_command(app).commands["train"].commands["run"]
    options = {
        option
        for parameter in command.params
        for option in getattr(parameter, "opts", ())
    }
    assert {"--model-path", "--dataset", "--output-dir"} <= options


def test_train_jobs_supports_offset_and_page_json(monkeypatch):
    import json
    from kriya.cli import fine_tuning as cli_fine_tuning

    expected = {
        "jobs": [{"id": "a" * 32, "status": "completed"}],
        "total": 8, "limit": 2, "offset": 4, "has_more": True,
        "truncated": False, "scan_limit": 5000,
    }
    observed = {}
    def fake_page(*, limit, offset):
        observed.update(limit=limit, offset=offset)
        return expected
    monkeypatch.setattr(cli_fine_tuning, "list_jobs_page", fake_page)
    result = CliRunner().invoke(app, ["--no-banner", "train", "jobs", "--limit", "2", "--offset", "4", "--json"])
    assert result.exit_code == 0, result.output
    assert observed == {"limit": 2, "offset": 4}
    assert json.loads(result.stdout) == expected

def test_train_cancel_requests_cooperative_stop_and_can_print_json(monkeypatch):
    import json
    from kriya.cli import fine_tuning as cli_fine_tuning

    expected = {
        "id": "a" * 32,
        "status": "cancelling",
        "cancellation": {
            "supported": True,
            "requested": True,
            "requestable": False,
            "mode": "cooperative",
            "boundary": "between training steps",
            "unavailable_reason": "already_requested",
        },
    }
    observed = []
    monkeypatch.setattr(cli_fine_tuning, "cancel_finetuning_job", lambda job_id: observed.append(job_id) or expected)
    result = CliRunner().invoke(app, ["--no-banner", "train", "cancel", "a" * 32, "--json"])
    assert result.exit_code == 0, result.output
    assert observed == ["a" * 32]
    assert json.loads(result.stdout) == expected


def test_train_cancel_reports_when_job_is_already_finalizing(monkeypatch):
    from kriya.cli import fine_tuning as cli_fine_tuning

    expected = {
        "id": "b" * 32,
        "status": "finalizing",
        "cancellation": {"unavailable_reason": "finalization_started"},
    }
    monkeypatch.setattr(cli_fine_tuning, "cancel_finetuning_job", lambda _job_id: expected)
    result = CliRunner().invoke(app, ["--no-banner", "train", "cancel", "b" * 32])
    assert result.exit_code == 0, result.output
    assert "finalization_started" in result.output


def test_train_run_exposes_checkpoint_and_output_policy_options():
    command = get_command(app).commands["train"].commands["run"]
    options = {
        option
        for parameter in command.params
        for option in getattr(parameter, "opts", ())
    }
    assert {"--checkpoint-interval", "--adaptive-recovery", "--output-policy"} <= options
