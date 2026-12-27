from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sdk" / "python"))

from kriya_sdk import (  # noqa: E402
    KriyaAPIError,
    KriyaClient,
    KriyaConfigurationError,
    KriyaNetworkError,
)


class _Handler(BaseHTTPRequestHandler):
    requests: list[dict] = []
    redirect_target: str | None = None

    def log_message(self, _format, *_args):
        return

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        return self.rfile.read(length) if length else b""

    def do_GET(self):
        parsed = urlsplit(self.path)
        body = self._read_body()
        type(self).requests.append({
            "method": "GET",
            "path": parsed.path,
            "query": parse_qs(parsed.query),
            "headers": dict(self.headers.items()),
            "body": body,
        })
        if parsed.path == "/api/health":
            self._send(200, {"status": "ok", "version": "test"})
        elif parsed.path == "/api/meta":
            self._send(200, {
                "api_contract_version": 1,
                "application_version": "test",
                "openapi_url": "/api/openapi.json",
                "compatibility_policy": "Additive v1.",
            })
        elif parsed.path == "/api/diagnostics/workspace":
            self._send(200, {"status": "healthy", "checks": []})
        elif parsed.path == "/api/diagnostics/roadmap":
            self._send(200, {"status": "verified", "deliverable_count": 191})
        elif parsed.path == "/api/diagnostics/runtime-traces":
            self._send(200, {"traces": [], "total": 0, "limit": int(parse_qs(parsed.query).get("limit", ["50"])[0])})
        elif parsed.path == "/api/security/audit":
            self._send(200, {"schema_version": 1, "checks": []})
        elif parsed.path == "/api/security/sbom":
            self._send(200, {"spdxVersion": "SPDX-2.3", "packages": []})
        elif parsed.path == "/api/workspace/models":
            self._send(200, {"models": [], "total": 0})
        elif parsed.path == "/api/prediction-jobs":
            self._send(200, {"schema_version": 1, "jobs": [{"id": "a" * 32, "status": "interrupted", "resumable": True}], "limit": 20})
        elif parsed.path == f"/api/prediction-jobs/{'a' * 32}":
            self._send(200, {"schema_version": 1, "job": {"id": "a" * 32, "status": "interrupted", "resumable": True}})
        elif parsed.path == f"/api/autonomous-experiments/{'e' * 32}":
            self._send(200, {"experiment": {"id": "e" * 32, "status": "running", "version": 2, "candidate_count": 2, "trials": []}})
        elif parsed.path == "/api/workspaces/ws-1/backup":
            self._send_raw(200, b"PK\x03\x04backup", "application/zip")
        elif parsed.path == "/api/redirect":
            self.send_response(302)
            self.send_header("Location", type(self).redirect_target or "/api/health")
            self.end_headers()
        elif parsed.path == "/api/error":
            self._send(404, {
                "request_id": "body-request-id",
                "error": {
                    "code": "workspace_not_found",
                    "message": "Workspace not found.",
                    "details": {"workspace_id": "missing"},
                },
            })
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self):
        parsed = urlsplit(self.path)
        body = self._read_body()
        type(self).requests.append({
            "method": "POST",
            "path": parsed.path,
            "query": parse_qs(parsed.query),
            "headers": dict(self.headers.items()),
            "body": body,
        })
        if parsed.path == "/api/fine-tuning/jobs":
            request = json.loads(body)
            self._send(202, {
                "schema_version": 1,
                "id": "b" * 32,
                "status": "queued",
                "config": {
                    **request,
                    "text_field": request.get("text_field", "text"),
                    "max_steps": request.get("max_steps", 20),
                    "sequence_length": request.get("sequence_length", 512),
                    "learning_rate": request.get("learning_rate", 0.0001),
                    "learning_rate_policy": request.get("learning_rate_policy", "constant"),
                    "learning_rate_factor": request.get("learning_rate_factor", 0.5),
                    "learning_rate_patience": request.get("learning_rate_patience", 2),
                    "minimum_learning_rate": request.get("minimum_learning_rate", 0.000001),
                    "learning_rate_improvement_threshold": request.get("learning_rate_improvement_threshold", 0.001),
                    "lora_rank": request.get("lora_rank", 8),
                    "checkpoint_interval": request.get("checkpoint_interval", 0),
                    "output_policy": request.get("output_policy", "empty"),
                },
                "completed_steps": 0,
                "loss": None,
                "error": None,
            })
            return
        if parsed.path == "/api/autonomous-experiments":
            request = json.loads(body)
            self._send(202, {"experiment": {
                "id": request.get("experiment_id", "e" * 32),
                "status": "running",
                "version": 1,
                "request": {key: value for key, value in request.items() if key != "experiment_id"},
                "candidate_count": 0,
                "pareto_trial_ids": [],
                "trials": [],
            }})
            return
        if parsed.path in {f"/api/autonomous-experiments/{'e' * 32}/resume", f"/api/autonomous-experiments/{'e' * 32}/cancel"}:
            self._send(202, {"experiment": {"id": "e" * 32, "status": "paused", "version": 3, "candidate_count": 2, "trials": []}})
            return
        if parsed.path == "/api/intelligence/dataset/splits":
            self._send(200, {"schema_version": 1, "manifest": {"row_count": 10, "manifest_sha256": "a" * 64}, "scope": {"files_written": False}})
            return
        if parsed.path == "/api/intelligence/dataset/tokenize":
            self._send(201, {"schema_version": 1, "operation": "tokenize-local-dataset", "output_path": "data/tokens.jsonl", "manifest": {"prepared_rows": 10}, "scope": {"output_overwritten": False}})
            return
        if parsed.path == "/api/intelligence/adapters/allocate":
            self._send(200, {"schema_version": 1, "plan": {"status": "ready", "selected_rank": 8, "rank_estimates": []}})
            return
        if parsed.path == "/api/intelligence/evaluation/paired-scores":
            self._send(200, {"schema_version": 1, "comparison": {"row_count": 2, "effect": {"direction": "improved"}}})
            return
        if parsed.path == "/api/intelligence/optimizer/rank-measured-trials":
            self._send(200, {"schema_version": 1, "ranking": {"status": "completed", "evaluations": []}, "scope": {"new_benchmark_runs": 0}})
            return
        if parsed.path == "/api/prediction-jobs":
            self._send(202, {"schema_version": 1, "job": {"id": "a" * 32, "status": "queued", "resumable": False}, "limits": {}, "scope": {}})
        elif parsed.path == f"/api/prediction-jobs/{'a' * 32}/resume":
            self._send(202, {"schema_version": 1, "job": {"id": "a" * 32, "status": "queued", "resumption_count": 1}, "scope": {"checkpoint_identity_and_digest_verified": True, "generation_configuration_fingerprint_verified": True, "generation_resumed_after_restart": True}})
        elif parsed.path == f"/api/prediction-jobs/{'a' * 32}/cancel":
            self._send(200, {"schema_version": 1, "job": {"id": "a" * 32, "status": "cancelling"}, "cancellation_accepted": True, "note": "Cancellation requested."})
        if parsed.path == "/api/workspaces/backup/restore":
            self._send(201, {
                "schema_version": 1,
                "workspace": {"id": "ws-restored", "name": parse_qs(parsed.query).get("name", [""])[0]},
                "backup": {"integrity": "verified"},
            })
        elif parsed.path == "/api/engine/telemetry-history":
            self._send(409, {"detail": "Persistent telemetry is disabled."})
        elif parsed.path == "/api/workspaces":
            self._send(201, {"workspace": {"id": "ws-new", "name": "Test"}})
        else:
            self._send(404, {"detail": "not found"})

    def _send(self, status: int, payload: dict):
        self._send_raw(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _send_raw(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-ID", "response-request-id")
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def api_server():
    _Handler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _Handler.redirect_target = None
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_python_sdk_sends_request_id_auth_and_workspace_headers(api_server):
    with KriyaClient(
        api_server,
        token="read-token",
        workspace_id="ws-123",
        headers={"X-Client-Name": "sdk-test"},
    ) as client:
        assert client.health()["status"] == "ok"
        assert client.meta()["api_contract_version"] == 1
        client.models(limit=12, offset=3, search="llama")

    health, meta, models = _Handler.requests
    for record in (health, meta, models):
        headers = {name.casefold(): value for name, value in record["headers"].items()}
        assert len(headers["x-request-id"]) == 32
        assert headers["authorization"] == "Bearer read-token"
        assert headers["x-kriya-workspace-id"] == "ws-123"
        assert headers["x-client-name"] == "sdk-test"
    assert models["query"] == {"limit": ["12"], "offset": ["3"], "search": ["llama"]}


def test_python_sdk_parses_structured_api_errors(api_server):
    with KriyaClient(api_server) as client:
        with pytest.raises(KriyaAPIError) as raised:
            client.request_json("GET", "/api/error")
    error = raised.value
    assert error.status_code == 404
    assert error.code == "workspace_not_found"
    assert error.request_id == "response-request-id"
    assert error.details == {"workspace_id": "missing"}


def test_python_sdk_streams_large_workspace_backups_without_full_buffering(api_server):
    import io

    output = io.BytesIO()
    with KriyaClient(api_server) as client:
        written = client.download_workspace_backup_to("ws-1", output, chunk_size=4096)
    assert written == len(output.getvalue())
    assert output.getvalue().startswith(b"PK")

def test_python_sdk_uploads_and_downloads_workspace_backups(api_server):
    archive = b"PK\x03\x04uploaded"
    with KriyaClient(api_server) as client:
        downloaded = client.download_workspace_backup("ws-1")
        restored = client.restore_workspace_backup(archive, "Restored / test")
    assert downloaded.startswith(b"PK")
    assert restored["workspace"]["id"] == "ws-restored"
    request = _Handler.requests[-1]
    assert request["method"] == "POST"
    assert request["path"] == "/api/workspaces/backup/restore"
    assert request["query"] == {"name": ["Restored / test"]}
    assert {key.casefold(): value for key, value in request["headers"].items()}["content-type"] == "application/zip"
    assert request["body"] == archive


def test_python_sdk_stops_redirects_before_credentials_can_escape(api_server):
    _Handler.redirect_target = "https://example.invalid/collect"
    with KriyaClient(api_server, token="secret") as client:
        with pytest.raises(KriyaAPIError) as raised:
            client.request_json("GET", "/api/redirect")
    assert raised.value.status_code == 302
    assert len(_Handler.requests) == 1


def test_python_sdk_exposes_typed_intelligence_methods(api_server):
    with KriyaClient(api_server) as client:
        split = client.dataset_split_manifest({"schema_version": 1, "path": "data/train.jsonl", "seed": 7})
        tokenized = client.tokenize_dataset({
            "schema_version": 1,
            "source_path": "data/train.jsonl",
            "tokenizer_path": "models/tokenizer",
            "output_path": "data/train-tokens.jsonl",
        })
        allocation = client.allocate_adapter({
            "schema_version": 1,
            "targets": [{"name": "q_proj", "in_features": 4096, "out_features": 4096}],
            "remaining_memory_bytes": 10_000_000,
        })
        paired = client.paired_scores({
            "schema_version": 1,
            "baseline": [{"row_id": "r1", "score": 0.1}, {"row_id": "r2", "score": 0.2}],
            "candidate": [{"row_id": "r1", "score": 0.2}, {"row_id": "r2", "score": 0.3}],
            "metric": "accuracy",
        })
        ranking = client.rank_measured_trials({
            "schema_version": 1,
            "trials": [{"config": {"batch_size": 1}, "metrics": {"quality_score": 0.8}}],
        })

    assert split["manifest"]["row_count"] == 10
    assert tokenized["output_path"] == "data/tokens.jsonl"
    assert allocation["plan"]["selected_rank"] == 8
    assert paired["comparison"]["effect"]["direction"] == "improved"
    assert ranking["scope"]["new_benchmark_runs"] == 0
    assert json.loads(_Handler.requests[1]["body"])["output_path"] == "data/train-tokens.jsonl"
    assert json.loads(_Handler.requests[4]["body"])["max_evaluations"] == 64
    assert [record["path"] for record in _Handler.requests] == [
        "/api/intelligence/dataset/splits",
        "/api/intelligence/dataset/tokenize",
        "/api/intelligence/adapters/allocate",
        "/api/intelligence/evaluation/paired-scores",
        "/api/intelligence/optimizer/rank-measured-trials",
    ]


def test_python_sdk_exposes_safe_autonomous_experiment_lifecycle(api_server):
    request = {
        "model_path": "models/tiny-gpt2",
        "dataset_path": "data/train.jsonl",
        "output_dir": "outputs/auto-run",
        "objective": "quality",
        "time_budget_seconds": 1800,
        "memory_budget_bytes": 2 * 1024**3,
        "max_steps": 8,
        "max_trials": 4,
        "sequence_length": 128,
        "text_field": "content",
        "seed": 123,
        "experiment_id": "e" * 32,
    }
    with KriyaClient(api_server) as client:
        started = client.start_autonomous_experiment(request)
        status = client.autonomous_experiment("e" * 32)
        paused = client.cancel_autonomous_experiment("e" * 32)
        resumed = client.resume_autonomous_experiment("e" * 32)

    assert started["experiment"]["id"] == "e" * 32
    assert status["experiment"]["status"] == "running"
    assert paused["experiment"]["status"] == "paused"
    assert resumed["experiment"]["version"] == 3
    records = _Handler.requests
    assert [record["path"] for record in records] == [
        "/api/autonomous-experiments",
        f"/api/autonomous-experiments/{'e' * 32}",
        f"/api/autonomous-experiments/{'e' * 32}/cancel",
        f"/api/autonomous-experiments/{'e' * 32}/resume",
    ]
    assert json.loads(records[0]["body"]) == request


def test_python_sdk_rejects_unsafe_autonomous_paths_budgets_and_ids(api_server):
    base = {"model_path": "models/tiny", "dataset_path": "data/train.jsonl"}
    with KriyaClient(api_server) as client:
        for update in (
            {"model_path": "/tmp/model"},
            {"model_path": "~/model"},
            {"model_path": "C:/model"},
            {"model_path": " models/base"},
            {"dataset_path": "data/../secret.jsonl"},
            {"output_dir": "outputs//bad"},
            {"max_trials": 1},
            {"memory_budget_bytes": 1024},
        ):
            with pytest.raises(KriyaConfigurationError):
                client.start_autonomous_experiment({**base, **update})
        with pytest.raises(KriyaConfigurationError):
            client.autonomous_experiment("bad/id")
        with pytest.raises(KriyaConfigurationError):
            client.autonomous_experiment("a" * 65)
        with pytest.raises(KriyaConfigurationError):
            client.autonomous_experiment("bad:id")


def test_python_sdk_validates_intelligence_request_bounds():
    with KriyaClient() as client:
        with pytest.raises(KriyaConfigurationError):
            client.dataset_split_manifest({"schema_version": 1, "path": "data/train.csv"})
        with pytest.raises(KriyaConfigurationError):
            client.tokenize_dataset({"schema_version": 1, "source_path": "data/train.jsonl", "tokenizer_path": "models/tokenizer", "output_path": "data/train.jsonl"})
        with pytest.raises(KriyaConfigurationError):
            client.allocate_adapter({"schema_version": 1, "targets": [{"name": "same", "in_features": 4, "out_features": 4}, {"name": "same", "in_features": 8, "out_features": 8}]})
        with pytest.raises(KriyaConfigurationError):
            client.paired_scores({"schema_version": 1, "baseline": [{"row_id": "r1", "score": 0}, {"row_id": "r2", "score": 0}], "candidate": [{"row_id": "r1", "score": 0}, {"row_id": "r3", "score": 0}], "metric": "accuracy"})
        with pytest.raises(KriyaConfigurationError):
            client.rank_measured_trials({"schema_version": 1, "trials": [{"config": {}, "metrics": {"quality_score": 0.8}}]})
        with pytest.raises(KriyaConfigurationError):
            client.rank_measured_trials({"schema_version": 1, "trials": [{"config": {"batch_size": 1}, "metrics": {"accuracy": 0.8}}]})
        with pytest.raises(KriyaConfigurationError):
            client.rank_measured_trials({"schema_version": 1, "trials": [{"config": {f"key{index}": index for index in range(33)}, "metrics": {"quality_score": 0.8}}]})
        with pytest.raises(KriyaConfigurationError):
            client.rank_measured_trials({"schema_version": 1, "trials": [{"config": {"batch_size": 1}, "metrics": {"quality_score": 0.8}}, {"config": {"batch_size": 2}, "metrics": {"quality_score": 0.9}}], "max_evaluations": 1})
        with pytest.raises(KriyaConfigurationError):
            client.rank_measured_trials({"schema_version": 1, "trials": [{"config": {"batch_size": 1}, "metrics": {"quality_score": 0.8}} for _ in range(65)]})


def test_python_sdk_passes_adaptive_learning_rate_settings_and_keeps_defaults(api_server):
    with KriyaClient(api_server) as client:
        started = client.start_fine_tuning_job({
            "model_path": "models/base",
            "dataset_path": "data/train.jsonl",
            "output_dir": "runs/adapter",
            "learning_rate_policy": "loss_plateau",
            "learning_rate_factor": 0.5,
            "learning_rate_patience": 3,
            "minimum_learning_rate": 0.00001,
            "learning_rate_improvement_threshold": 0.002,
            "checkpoint_interval": 5,
            "output_policy": "empty",
        })

    assert started["config"]["learning_rate_policy"] == "loss_plateau"
    assert started["config"]["learning_rate_factor"] == 0.5
    sent = json.loads(_Handler.requests[-1]["body"])
    assert sent == {
        "model_path": "models/base",
        "dataset_path": "data/train.jsonl",
        "output_dir": "runs/adapter",
        "learning_rate_policy": "loss_plateau",
        "learning_rate_factor": 0.5,
        "learning_rate_patience": 3,
        "minimum_learning_rate": 0.00001,
        "learning_rate_improvement_threshold": 0.002,
        "checkpoint_interval": 5,
        "output_policy": "empty",
    }


def test_python_sdk_keeps_adaptive_learning_rate_defaults_when_omitted(api_server):
    with KriyaClient(api_server) as client:
        started = client.start_fine_tuning_job({
            "model_path": "models/base",
            "dataset_path": "data/train.jsonl",
            "output_dir": "runs/adapter",
        })
    assert started["config"]["learning_rate_policy"] == "constant"
    assert started["config"]["learning_rate_factor"] == 0.5
    assert started["config"]["learning_rate_patience"] == 2
    assert started["config"]["minimum_learning_rate"] == 0.000001
    assert started["config"]["learning_rate_improvement_threshold"] == 0.001
    assert json.loads(_Handler.requests[-1]["body"]) == {
        "model_path": "models/base",
        "dataset_path": "data/train.jsonl",
        "output_dir": "runs/adapter",
    }


def test_python_sdk_rejects_oversized_numeric_sdk_inputs_before_sending():
    with KriyaClient() as client:
        with pytest.raises(KriyaConfigurationError):
            client.allocate_adapter({
                "schema_version": 1,
                "targets": [{"name": "q_proj", "in_features": 4, "out_features": 4}],
                "remaining_memory_bytes": 2**63,
            })
        with pytest.raises(KriyaConfigurationError):
            client.rank_measured_trials({
                "schema_version": 1,
                "trials": [{"config": {"size": 2**63}, "metrics": {"quality_score": 0.8}}],
            })
        with pytest.raises(KriyaConfigurationError):
            client.rank_measured_trials({
                "schema_version": 1,
                "trials": [{"config": {"size": 1}, "metrics": {"quality_score": 10**400}}],
            })
        with pytest.raises(KriyaConfigurationError):
            client.paired_scores({
                "schema_version": 1,
                "baseline": [{"row_id": "r1", "score": 0}, {"row_id": "r2", "score": 10**400}],
                "candidate": [{"row_id": "r1", "score": 0}, {"row_id": "r2", "score": 1}],
                "metric": "accuracy",
            })
        with pytest.raises(KriyaConfigurationError):
            client.start_fine_tuning_job({
                "model_path": "models/base",
                "dataset_path": "data/train.jsonl",
                "output_dir": "runs/adapter",
                "learning_rate": 10**400,
            })


def test_python_sdk_rejects_insecure_remote_origins_and_invalid_paths():
    with pytest.raises(KriyaConfigurationError, match="HTTPS"):
        KriyaClient("http://api.example.com")
    with pytest.raises(KriyaConfigurationError):
        KriyaClient("http://user:password@127.0.0.1:40507")
    with KriyaClient() as client:
        with pytest.raises(KriyaConfigurationError):
            client.request_json("GET", "https://example.invalid/api/health")
        with pytest.raises(KriyaConfigurationError):
            client.request_json("GET", "/api/../openapi.json")


def test_python_sdk_rejects_invalid_ports_credentials_and_duplicate_headers():
    for origin in (
        "http://127.0.0.1:70000",
        "https://user:password@example.com",
    ):
        with pytest.raises(KriyaConfigurationError):
            KriyaClient(origin)

    with pytest.raises(KriyaConfigurationError, match="control"):
        KriyaClient(token="secret\r\nX-Evil: true")
    with pytest.raises(KriyaConfigurationError, match="more than once"):
        KriyaClient(headers={"X-Client": "one", "x-client": "two"})
    with pytest.raises(KriyaConfigurationError, match="printable"):
        KriyaClient(workspace_id="workspace\nheader")


def test_python_sdk_closes_cleanly(api_server):
    client = KriyaClient(api_server)
    client.close()
    with pytest.raises(KriyaConfigurationError, match="closed"):
        client.health()


def test_python_sdk_models_no_implicit_retries_or_network_fallback(api_server):
    with KriyaClient(api_server) as client:
        with pytest.raises(KriyaAPIError) as raised:
            client.record_telemetry_sample()
    assert raised.value.status_code == 409
    request = _Handler.requests[-1]
    assert request["body"] == b""
    assert len(_Handler.requests) == 1

def test_python_sdk_prediction_jobs_support_start_history_status_resume_and_cancel(api_server):
    request = {
        "model_path": "models/tiny",
        "dataset_path": "data/eval.jsonl",
        "output_path": "data/predictions.jsonl",
        "max_new_tokens": 16,
        "device": "cpu",
    }
    job_id = "a" * 32
    with KriyaClient(api_server) as client:
        page = client.prediction_jobs(limit=12)
        started = client.start_prediction_job(request)
        shown = client.prediction_job(job_id)
        resumed = client.resume_prediction_job(job_id)
        cancelled = client.cancel_prediction_job(job_id)

    assert page["jobs"][0]["resumable"] is True
    assert started["job"]["status"] == "queued"
    assert shown["job"]["id"] == job_id
    assert resumed["job"]["resumption_count"] == 1
    assert resumed["scope"]["generation_configuration_fingerprint_verified"] is True
    assert resumed["scope"]["generation_resumed_after_restart"] is True
    assert cancelled["cancellation_accepted"] is True
    records = _Handler.requests
    assert [item["path"] for item in records] == [
        "/api/prediction-jobs",
        "/api/prediction-jobs",
        f"/api/prediction-jobs/{job_id}",
        f"/api/prediction-jobs/{job_id}/resume",
        f"/api/prediction-jobs/{job_id}/cancel",
    ]
    assert records[0]["query"] == {"limit": ["12"]}
    assert json.loads(records[1]["body"]) == request
    assert records[3]["body"] == b""
    assert records[4]["body"] == b""


def test_python_sdk_prediction_job_methods_reject_unsafe_ids_and_invalid_inputs():
    with KriyaClient() as client:
        with pytest.raises(KriyaConfigurationError, match="32 lowercase hexadecimal"):
            client.resume_prediction_job("../unsafe")
        with pytest.raises(KriyaConfigurationError, match="model_path"):
            client.start_prediction_job({"dataset_path": "data/eval.jsonl", "output_path": "data/out.jsonl"})
        with pytest.raises(KriyaConfigurationError, match="temperature"):
            client.start_prediction_job({
                "model_path": "models/tiny",
                "dataset_path": "data/eval.jsonl",
                "output_path": "data/out.jsonl",
                "temperature": float("nan"),
            })

        base = {
            "model_path": "models/tiny",
            "dataset_path": "data/eval.jsonl",
            "output_path": "data/out.jsonl",
        }
        with pytest.raises(KriyaConfigurationError, match="direct-child"):
            client.start_prediction_job({**base, "output_path": "data/nested/out.jsonl"})
        with pytest.raises(KriyaConfigurationError, match="different"):
            client.start_prediction_job({**base, "prediction_field": "prompt"})
        with pytest.raises(KriyaConfigurationError, match="JSON field name"):
            client.start_prediction_job({**base, "prompt_field": "not a field"})
        with pytest.raises(KriyaConfigurationError, match="Metal/MPS"):
            client.start_prediction_job({**base, "device": "mps", "precision": "bf16"})




def test_python_sdk_exposes_read_only_diagnostics_and_security_operations(api_server):
    with KriyaClient(api_server) as client:
        assert client.workspace_diagnostics()["status"] == "healthy"
        assert client.roadmap_audit()["deliverable_count"] == 191
        assert client.runtime_traces(limit=17, offset=4, search="engine")["limit"] == 17
        assert client.security_audit()["schema_version"] == 1
        assert client.software_bill_of_materials()["spdxVersion"] == "SPDX-2.3"

    records = _Handler.requests
    assert [item["path"] for item in records] == [
        "/api/diagnostics/workspace",
        "/api/diagnostics/roadmap",
        "/api/diagnostics/runtime-traces",
        "/api/security/audit",
        "/api/security/sbom",
    ]
    assert records[2]["query"] == {"limit": ["17"], "offset": ["4"], "search": ["engine"]}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"limit": 0}, "limit"),
        ({"limit": 201}, "limit"),
        ({"offset": -1}, "offset"),
        ({"offset": 201}, "offset"),
        ({"search": "x" * 121}, "search"),
    ],
)
def test_python_sdk_rejects_out_of_bounds_runtime_trace_queries(kwargs, message):
    client = KriyaClient()
    with pytest.raises(KriyaConfigurationError, match=message):
        client.runtime_traces(**kwargs)
    client.close()
