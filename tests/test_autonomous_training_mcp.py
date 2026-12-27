from __future__ import annotations

from dataclasses import asdict

import pytest

from kriya.core.tool_permissions import TOOL_DESCRIPTIONS, TOOL_SCOPES, ToolPermissionStore
from kriya.mcp import server as mcp_server


def _workspace(tmp_path, monkeypatch, grants=()):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models" / "base").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train.jsonl").write_text('{"text":"local"}\n', encoding="utf-8")
    store = ToolPermissionStore(tmp_path / ".kriya")
    if grants:
        store.save_profile("autonomous", list(grants))
        store.set_active("autonomous")
    monkeypatch.setattr(mcp_server, "ToolPermissionStore", lambda: store)
    return tmp_path, store


def test_autonomous_mcp_tools_are_registered_default_deny_and_correctly_scoped(tmp_path, monkeypatch):
    _root, store = _workspace(tmp_path, monkeypatch)
    names = {
        "kriya_autonomous_experiment_start",
        "kriya_autonomous_experiment_status",
        "kriya_autonomous_experiment_cancel",
        "kriya_autonomous_experiment_resume",
    }
    assert names <= set(TOOL_DESCRIPTIONS)
    assert TOOL_SCOPES["kriya_autonomous_experiment_start"] == ("execution", "write", "read")
    assert TOOL_SCOPES["kriya_autonomous_experiment_status"] == ("read",)
    assert TOOL_SCOPES["kriya_autonomous_experiment_cancel"] == ("write",)
    assert TOOL_SCOPES["kriya_autonomous_experiment_resume"] == ("execution", "write", "read")
    assert all(store.allows(name) is False for name in names)

    with pytest.raises(PermissionError):
        mcp_server.kriya_autonomous_experiment_status("experiment-1")


def test_autonomous_mcp_start_uses_core_boundary_and_returns_redacted_summary(tmp_path, monkeypatch):
    from kriya.core import autonomous_training as autonomous_core

    root, _store = _workspace(tmp_path, monkeypatch, {"kriya_autonomous_experiment_start"})
    submitted = {}

    def fake_start(request, *, workspace_root):
        submitted["request"] = request
        submitted["root"] = workspace_root
        return {
            "id": "experiment-1",
            "status": "running",
            "request": asdict(request),
            "report": {
                "candidate_count": 1,
                "selected_config": {"lora_rank": 4, "learning_rate": 0.0003, "sensitive": "omitted"},
                "selected_validation_metrics": {"quality_score": 0.7, "sensitive_text": "omitted"},
                "adapter": {"path": str(root / "outputs" / "adapter")},
                "trial_records": [{
                    "id": "trial-1",
                    "status": "completed",
                    "metrics": {"quality_score": 0.7, "sensitive_text": "omitted"},
                    "adapter_path": str(root / "outputs" / "adapter"),
                }],
                "private_report": "omitted",
            },
        }

    monkeypatch.setattr(autonomous_core, "start_autonomous_experiment", fake_start, raising=False)
    result = mcp_server.kriya_autonomous_experiment_start(
        "models/base", "data/train.jsonl", objective="quality", max_steps=8, max_trials=4,
    )

    assert result["experiment"]["status"] == "running"
    assert result["experiment"]["artifact_path"] == "outputs/adapter"
    assert result["experiment"]["trials"][0]["metrics"] == {"quality_score": 0.7}
    assert result["scope"]["workspace_scoped"] is True
    assert "sensitive" not in str(result)
    assert str(root) not in str(result)
    assert submitted["root"] == root
    assert submitted["request"].objective == "quality"
    assert submitted["request"].max_steps == 8


def test_autonomous_mcp_start_rejects_validation_and_workspace_path_errors_before_core(tmp_path, monkeypatch):
    from kriya.core import autonomous_training as autonomous_core

    _workspace(tmp_path, monkeypatch, {"kriya_autonomous_experiment_start"})
    calls = []
    monkeypatch.setattr(autonomous_core, "start_autonomous_experiment", lambda *_args, **_kwargs: calls.append(True), raising=False)

    with pytest.raises(ValueError, match="arguments are invalid"):
        mcp_server.kriya_autonomous_experiment_start("models/base", "data/train.jsonl", max_trials=13)
    with pytest.raises(ValueError, match="arguments are invalid"):
        mcp_server.kriya_autonomous_experiment_start("../outside", "data/train.jsonl")
    assert calls == []


@pytest.mark.parametrize(
    ("tool_name", "helper_name", "expected_status"),
    [
        ("kriya_autonomous_experiment_status", "get_autonomous_experiment", "running"),
        ("kriya_autonomous_experiment_cancel", "cancel_autonomous_experiment", "paused"),
        ("kriya_autonomous_experiment_resume", "resume_autonomous_experiment", "queued"),
    ],
)
def test_autonomous_mcp_lifecycle_helpers_are_workspace_scoped(
    tmp_path, monkeypatch, tool_name, helper_name, expected_status,
):
    from kriya.core import autonomous_training as autonomous_core

    root, _store = _workspace(tmp_path, monkeypatch, {tool_name})
    calls = []

    def fake_operation(experiment_id, *, workspace_root):
        calls.append((experiment_id, workspace_root))
        return {"id": experiment_id, "status": expected_status, "objective": "quality"}

    monkeypatch.setattr(autonomous_core, helper_name, fake_operation, raising=False)
    result = getattr(mcp_server, tool_name)("experiment-7")

    assert result["experiment"]["status"] == expected_status
    assert result["scope"]["workspace_scoped"] is True
    assert calls == [("experiment-7", root)]


def test_autonomous_mcp_cancel_does_not_read_or_change_another_workspace(tmp_path, monkeypatch):
    from kriya.core import autonomous_training as autonomous_core

    root, _store = _workspace(tmp_path, monkeypatch, {"kriya_autonomous_experiment_cancel"})
    calls = []

    def fake_cancel(experiment_id, *, workspace_root):
        calls.append((experiment_id, workspace_root))
        return None

    monkeypatch.setattr(autonomous_core, "cancel_autonomous_experiment", fake_cancel, raising=False)
    result = mcp_server.kriya_autonomous_experiment_cancel("experiment-in-other-workspace")

    assert result["not_found"] is True
    assert result["pause_requested"] is False
    assert calls == [("experiment-in-other-workspace", root)]


def test_autonomous_mcp_cancel_reports_pending_pause_request(tmp_path, monkeypatch):
    from kriya.core import autonomous_training as autonomous_core

    _workspace(tmp_path, monkeypatch, {"kriya_autonomous_experiment_cancel"})
    monkeypatch.setattr(
        autonomous_core,
        "cancel_autonomous_experiment",
        lambda experiment_id, *, workspace_root: {
            "id": experiment_id, "status": "running", "pause_requested": True,
        },
        raising=False,
    )
    result = mcp_server.kriya_autonomous_experiment_cancel("experiment-8")
    assert result["pause_requested"] is True


def test_autonomous_mcp_resume_missing_experiment_is_not_found(tmp_path, monkeypatch):
    from kriya.core import autonomous_training as autonomous_core

    _workspace(tmp_path, monkeypatch, {"kriya_autonomous_experiment_resume"})

    def missing(*_args, **_kwargs):
        raise KeyError("missing")

    monkeypatch.setattr(autonomous_core, "resume_autonomous_experiment", missing, raising=False)
    result = mcp_server.kriya_autonomous_experiment_resume("missing")
    assert result["not_found"] is True
    assert "resume_unavailable" not in result
