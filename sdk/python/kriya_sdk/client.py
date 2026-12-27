"""Synchronous, dependency-free HTTP client for KRIYA API v1."""
from __future__ import annotations

import json
import math
import re
import secrets
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, BinaryIO, Mapping
from urllib.parse import quote

from .errors import KriyaAPIError, KriyaConfigurationError, KriyaNetworkError
from .types import (
    AutonomousExperimentResult,
    AutonomousExperimentStartRequest,
    APIContractMetadata,
    AdapterAllocationRequest,
    AdapterAllocationResult,
    DatasetSplitRequest,
    DatasetSplitResult,
    DatasetTokenizeRequest,
    DatasetTokenizeResult,
    FineTuningJob,
    FineTuningStartRequest,
    PairedScoresRequest,
    PairedScoresResult,
    PredictionJobCancelResult,
    PredictionJobPage,
    PredictionJobStartRequest,
    PredictionJobStartResult,
    PredictionJobResumeResult,
    PredictionJobStatusResult,
    RankMeasuredTrialsRequest,
    RankMeasuredTrialsResult,
    TelemetryHistory,
    WorkspaceBackupRestoreResult,
    WorkspaceCatalog,
)

DEFAULT_BASE_URL = "http://127.0.0.1:40507"
API_CONTRACT_VERSION = 1
MAX_SIGNED_64 = 2**63 - 1


def _is_finite_number(value: object) -> bool:
    """Check JSON numeric inputs without allowing huge integers to raise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject every redirect before urllib can contact another origin."""

    def _reject_redirect(self, request, response, code, message, headers):
        raise urllib.error.HTTPError(
            request.full_url,
            code,
            "KRIYA SDK redirects are disabled.",
            headers,
            response,
        )

    http_error_300 = _reject_redirect
    http_error_301 = _reject_redirect
    http_error_302 = _reject_redirect
    http_error_303 = _reject_redirect
    http_error_305 = _reject_redirect
    http_error_307 = _reject_redirect
    http_error_308 = _reject_redirect

    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


class KriyaClient:
    """Synchronous client for a local or securely hosted KRIYA API v1 service."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        token: str | None = None,
        workspace_id: str | None = None,
        timeout: float = 30.0,
        headers: Mapping[str, str] | None = None,
        user_agent: str = "kriya-ai-sdk-python/1.0.0",
    ) -> None:
        self._base_url = self._validate_base_url(base_url)
        if token is not None and (
            not isinstance(token, str)
            or not token.strip()
            or any(ord(character) < 32 or ord(character) == 127 for character in token)
        ):
            raise KriyaConfigurationError("Bearer token must be a non-empty string without control characters.")
        if workspace_id is not None and (
            not isinstance(workspace_id, str)
            or not workspace_id.strip()
            or len(workspace_id) > 128
            or any(ord(character) < 32 or ord(character) == 127 for character in workspace_id)
        ):
            raise KriyaConfigurationError("Workspace ID must be a non-empty printable string of at most 128 characters.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 900:
            raise KriyaConfigurationError("Request timeout must be greater than 0 and at most 900 seconds.")
        if (
            not isinstance(user_agent, str)
            or not user_agent.strip()
            or len(user_agent) > 256
            or any(ord(character) < 32 or ord(character) == 127 for character in user_agent)
        ):
            raise KriyaConfigurationError("User-Agent must contain 1 to 256 printable characters.")
        self.token = token.strip() if token is not None else None
        self.workspace_id = workspace_id.strip() if workspace_id is not None else None
        self.timeout = float(timeout)
        self.user_agent = user_agent.strip()
        self.headers = self._validate_extra_headers(headers if headers is not None else {})
        self._closed = False
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    @property
    def base_url(self) -> str:
        """Return the validated API origin; callers cannot replace it in-place."""
        return self._base_url

    @staticmethod
    def _validate_base_url(value: str) -> str:
        if not isinstance(value, str) or not value.strip() or len(value) > 2048:
            raise KriyaConfigurationError("base_url must be a non-empty HTTP(S) origin.")
        parsed = urllib.parse.urlsplit(value.strip())
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise KriyaConfigurationError("base_url must be an HTTP(S) origin without credentials, path, query, or fragment.")
        try:
            port = parsed.port
        except ValueError:
            raise KriyaConfigurationError("base_url contains an invalid port.") from None
        if port is not None and not 1 <= port <= 65535:
            raise KriyaConfigurationError("base_url port must be between 1 and 65535.")
        local = parsed.hostname.casefold().rstrip(".") in {"localhost", "127.0.0.1", "::1"}
        if parsed.scheme != "https" and not local:
            raise KriyaConfigurationError("Non-loopback KRIYA services must use HTTPS.")
        return f"{parsed.scheme}://{parsed.netloc}"

    @staticmethod
    def _validate_extra_headers(headers: Mapping[str, str]) -> dict[str, str]:
        if not isinstance(headers, Mapping):
            raise KriyaConfigurationError("headers must be a mapping of string names and values.")
        normalized: dict[str, str] = {}
        seen_names: set[str] = set()
        protected = {"authorization", "x-request-id", "x-kriya-workspace-id", "host", "content-length"}
        for key, value in headers.items():
            if not isinstance(key, str) or not isinstance(value, str) or not key.strip():
                raise KriyaConfigurationError("Additional headers must have non-empty string names and string values.")
            folded_name = key.casefold()
            if folded_name in protected:
                raise KriyaConfigurationError(f"The {key} header is managed by KriyaClient.")
            if folded_name in seen_names:
                raise KriyaConfigurationError(f"The {key} header was supplied more than once.")
            seen_names.add(folded_name)
            if any(ord(character) < 32 or ord(character) == 127 for character in key + value):
                raise KriyaConfigurationError("Additional headers must not contain control characters.")
            normalized[key] = value
        return normalized

    def _url(self, path: str, params: Mapping[str, Any] | None = None) -> str:
        if (
            not isinstance(path, str)
            or not path.startswith("/api/")
            or path.startswith("//")
            or "\\" in path
            or "#" in path
        ):
            raise KriyaConfigurationError("SDK paths must be relative KRIYA /api/ routes.")
        if any(part in {".", ".."} for part in path.split("/")):
            raise KriyaConfigurationError("SDK paths must not contain dot segments.")
        url = self.base_url + path
        if params:
            flattened: list[tuple[str, str]] = []
            for key, value in params.items():
                if value is None:
                    continue
                if isinstance(value, (list, tuple)):
                    flattened.extend((str(key), str(item)) for item in value)
                else:
                    flattened.append((str(key), str(value)))
            query = urllib.parse.urlencode(flattened, doseq=True)
            if query:
                url += ("&" if "?" in url else "?") + query
        return url

    @staticmethod
    def _decode_payload(raw: bytes) -> Any:
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return raw.decode("utf-8", errors="replace")

    @staticmethod
    def _api_error(status: int, headers: Mapping[str, str], payload: Any) -> KriyaAPIError:
        request_id = headers.get("X-Request-ID") if hasattr(headers, "get") else None
        body = payload if isinstance(payload, dict) else {}
        error = body.get("error") if isinstance(body.get("error"), dict) else {}
        code = error.get("code") if isinstance(error.get("code"), str) else None
        message = (
            error.get("message") if isinstance(error.get("message"), str)
            else body.get("detail") if isinstance(body.get("detail"), str)
            else body.get("message") if isinstance(body.get("message"), str)
            else f"KRIYA API request failed with HTTP {status}."
        )
        if not request_id and isinstance(body.get("request_id"), str):
            request_id = body["request_id"]
        return KriyaAPIError(
            message,
            status_code=status,
            code=code,
            request_id=request_id,
            details=body.get("details", error.get("details")),
        )

    def _send(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        body: bytes | None = None,
        content_type: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, Mapping[str, str], bytes]:
        if self._closed:
            raise KriyaConfigurationError("KriyaClient is closed.")
        if not isinstance(method, str) or method.upper() not in {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"}:
            raise KriyaConfigurationError("HTTP method is not supported by the KRIYA SDK.")
        method = method.upper()
        if json_body is not None and body is not None:
            raise KriyaConfigurationError("Supply json_body or body, not both.")
        request_headers = {
            "Accept": "application/json",
            "User-Agent": self.user_agent,
            **self.headers,
            **dict(headers or {}),
        }
        request_id = secrets.token_hex(16)
        request_headers["X-Request-ID"] = request_id
        if self.workspace_id:
            request_headers["X-KRIYA-Workspace-ID"] = self.workspace_id
        if self.token:
            request_headers["Authorization"] = f"Bearer {self.token}"
        data = body
        if json_body is not None:
            try:
                data = json.dumps(json_body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            except (TypeError, ValueError):
                raise KriyaConfigurationError("Request body must contain finite JSON-compatible values.") from None
            request_headers["Content-Type"] = "application/json"
        elif body is not None and content_type:
            request_headers["Content-Type"] = content_type
        selected_timeout = self.timeout if timeout is None else timeout
        if isinstance(selected_timeout, bool) or not isinstance(selected_timeout, (int, float)) or not 0 < selected_timeout <= 900:
            raise KriyaConfigurationError("Request timeout must be greater than 0 and at most 900 seconds.")
        request = urllib.request.Request(
            self._url(path, params),
            data=data,
            headers=request_headers,
            method=method,
        )
        try:
            response = self._opener.open(request, timeout=float(selected_timeout))
            with response:
                response_status = int(response.status)
                response_headers = response.headers
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            raise self._api_error(exc.code, exc.headers or {}, self._decode_payload(raw)) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            message = "KRIYA request timed out." if isinstance(reason, TimeoutError) else "KRIYA service could not be reached."
            raise KriyaNetworkError(message, request_id=request_id) from None
        if not 200 <= response_status < 300:
            raise self._api_error(response_status, response_headers, self._decode_payload(raw))
        return response_status, response_headers, raw

    def request_json(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        timeout: float | None = None,
    ) -> Any:
        _status, _headers, raw = self._send(
            method, path, params=params, json_body=json_body, timeout=timeout
        )
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            raise KriyaNetworkError("KRIYA returned a successful response that was not valid JSON.") from None

    def request_bytes(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: bytes | None = None,
        content_type: str | None = None,
        timeout: float | None = None,
    ) -> bytes:
        _status, _headers, raw = self._send(
            method, path, params=params, body=body, content_type=content_type, timeout=timeout
        )
        return raw

    def health(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/health")

    def meta(self) -> APIContractMetadata:
        return self.request_json("GET", "/api/meta")

    def openapi(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/openapi.json")

    def runtime(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/workspace/runtime")

    def models(self, *, limit: int = 100, offset: int = 0, search: str | None = None) -> dict[str, Any]:
        return self.request_json("GET", "/api/workspace/models", params={"limit": limit, "offset": offset, "search": search})

    def datasets(self, *, limit: int = 100, offset: int = 0, search: str | None = None) -> dict[str, Any]:
        return self.request_json("GET", "/api/workspace/datasets", params={"limit": limit, "offset": offset, "search": search})

    def workspaces(self) -> WorkspaceCatalog:
        return self.request_json("GET", "/api/workspaces")

    def create_workspace(self, name: str) -> dict[str, Any]:
        return self.request_json("POST", "/api/workspaces", json_body={"name": name})

    def rename_workspace(self, workspace_id: str, name: str) -> dict[str, Any]:
        return self.request_json("PATCH", f"/api/workspaces/{quote(workspace_id, safe='')}", json_body={"name": name})

    def download_workspace_backup(self, workspace_id: str, *, timeout: float | None = None) -> bytes:
        selected_timeout = 900 if timeout is None else timeout
        return self.request_bytes(
            "GET", f"/api/workspaces/{quote(workspace_id, safe='')}/backup", timeout=selected_timeout
        )

    def download_workspace_backup_to(
        self,
        workspace_id: str,
        output: BinaryIO,
        *,
        timeout: float = 900,
        chunk_size: int = 1024 * 1024,
    ) -> int:
        if (
            not isinstance(workspace_id, str)
            or not workspace_id.strip()
            or len(workspace_id) > 128
            or any(ord(character) < 32 or ord(character) == 127 for character in workspace_id)
        ):
            raise KriyaConfigurationError("Workspace ID must contain 1 to 128 printable characters.")
        """Stream a workspace archive into a caller-owned binary file-like object.

        Unlike download_workspace_backup(), this method does not buffer the
        full archive in memory. The caller controls the output's lifecycle and
        should use a new/private file or a temporary file where appropriate.
        """
        if not callable(getattr(output, "write", None)):
            raise KriyaConfigurationError("output must be a writable binary stream.")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or not 4096 <= chunk_size <= 8 * 1024 * 1024:
            raise KriyaConfigurationError("chunk_size must be between 4 KiB and 8 MiB.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 900:
            raise KriyaConfigurationError("Request timeout must be greater than 0 and at most 900 seconds.")
        if self._closed:
            raise KriyaConfigurationError("KriyaClient is closed.")
        request_id = secrets.token_hex(16)
        headers = {
            "Accept": "application/zip",
            "User-Agent": self.user_agent,
            **self.headers,
            "X-Request-ID": request_id,
        }
        if self.workspace_id:
            headers["X-KRIYA-Workspace-ID"] = self.workspace_id
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(
            self._url(f"/api/workspaces/{quote(workspace_id, safe='')}/backup"),
            headers=headers,
            method="GET",
        )
        written = 0
        try:
            with self._opener.open(request, timeout=float(timeout)) as response:
                if not 200 <= int(response.status) < 300:
                    raise self._api_error(int(response.status), response.headers, self._decode_payload(response.read()))
                while True:
                    block = response.read(chunk_size)
                    if not block:
                        break
                    result = output.write(block)
                    if result is not None and result != len(block):
                        raise KriyaNetworkError("The backup output stream accepted only part of a response chunk.", request_id=request_id)
                    written += len(block)
        except urllib.error.HTTPError as exc:
            raise self._api_error(exc.code, exc.headers or {}, self._decode_payload(exc.read())) from None
        except KriyaAPIError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            message = "KRIYA backup download timed out." if isinstance(reason, TimeoutError) else "KRIYA backup could not be downloaded."
            raise KriyaNetworkError(message, request_id=request_id) from None
        return written

    def restore_workspace_backup(
        self, archive: bytes, name: str, *, timeout: float = 900
    ) -> WorkspaceBackupRestoreResult:
        if not isinstance(archive, bytes) or not archive:
            raise KriyaConfigurationError("Backup archive must be a non-empty bytes object.")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 64 or any(
            ord(character) < 32 or ord(character) == 127 for character in name
        ):
            raise KriyaConfigurationError("Restored workspace name must contain 1 to 64 printable characters.")
        _status, _headers, raw = self._send(
            "POST",
            "/api/workspaces/backup/restore",
            params={"name": name},
            body=archive,
            content_type="application/zip",
            timeout=timeout,
        )
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            raise KriyaNetworkError("KRIYA returned an invalid workspace restore response.") from None

    def engine_status(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/engine/status")

    def engine_telemetry(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/engine/telemetry")

    def telemetry_history(self, *, limit: int = 500) -> TelemetryHistory:
        return self.request_json("GET", "/api/engine/telemetry-history", params={"limit": limit})

    def configure_telemetry_history(
        self, *, enabled: bool, max_samples: int = 120, max_age_days: int = 30
    ) -> TelemetryHistory:
        return self.request_json(
            "PUT", "/api/engine/telemetry-history/settings",
            json_body={"enabled": enabled, "max_samples": max_samples, "max_age_days": max_age_days},
        )

    def record_telemetry_sample(self) -> dict[str, Any]:
        return self.request_json("POST", "/api/engine/telemetry-history")

    def clear_telemetry_history(self) -> TelemetryHistory:
        return self.request_json("DELETE", "/api/engine/telemetry-history")

    def knowledge_bases(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/workspace/knowledge-bases")

    def create_knowledge_base(self, name: str, description: str = "") -> dict[str, Any]:
        return self.request_json("POST", "/api/workspace/knowledge-bases", json_body={"name": name, "description": description})

    def search_knowledge_base(self, base_id: str, query: str, **options: Any) -> dict[str, Any]:
        return self.request_json(
            "POST", f"/api/workspace/knowledge-bases/{quote(base_id, safe='')}/search",
            json_body={"query": query, **options},
        )

    def dataset_split_manifest(self, request: DatasetSplitRequest) -> DatasetSplitResult:
        """Create a deterministic, value-free train/validation/test split manifest."""
        if not isinstance(request, Mapping):
            raise KriyaConfigurationError("Dataset split request must be a mapping.")
        payload = dict(request)
        allowed = {"schema_version", "path", "seed", "ratios", "label_field", "group_field", "max_bytes", "max_rows", "max_line_bytes"}
        if set(payload) - allowed:
            raise KriyaConfigurationError("Dataset split request contains unsupported fields.")
        path = payload.get("path")
        if payload.get("schema_version") != 1 or not isinstance(path, str) or not path.strip() or len(path) > 512 or not path.lower().endswith(".jsonl"):
            raise KriyaConfigurationError("Dataset split request needs schema_version 1 and a .jsonl path of at most 512 characters.")
        seed = payload.get("seed", 0)
        if type(seed) not in {str, int} or len(str(seed)) > 128:
            raise KriyaConfigurationError("Dataset split seed must be a short string or integer.")
        ratios = payload.get("ratios")
        if ratios is not None:
            if not isinstance(ratios, Mapping) or set(ratios) != {"train", "validation", "test"}:
                raise KriyaConfigurationError("Dataset split ratios need train, validation, and test values.")
            values = [ratios[name] for name in ("train", "validation", "test")]
            if any(not _is_finite_number(value) or not 0 <= value <= 1 for value in values) or abs(sum(values) - 1.0) > 1e-9 or values[0] <= 0:
                raise KriyaConfigurationError("Dataset split ratios must be finite, sum to 1, and allocate rows to training.")
        for field, maximum in (("max_bytes", 1024 * 1024 * 1024), ("max_rows", 1_000_000), ("max_line_bytes", 16 * 1024 * 1024)):
            value = payload.get(field, {"max_bytes": 256 * 1024 * 1024, "max_rows": 100_000, "max_line_bytes": 1024 * 1024}[field])
            if type(value) is not int or not 1 <= value <= maximum:
                raise KriyaConfigurationError(f"{field} must be an integer between 1 and {maximum}.")
        if payload.get("max_bytes", 256 * 1024 * 1024) < payload.get("max_line_bytes", 1024 * 1024):
            raise KriyaConfigurationError("max_line_bytes cannot exceed max_bytes.")
        for field in ("label_field", "group_field"):
            value = payload.get(field)
            if value is not None and (not isinstance(value, str) or not value.strip() or len(value) > 160):
                raise KriyaConfigurationError(f"{field} must contain 1 to 160 characters when supplied.")
        return self.request_json("POST", "/api/intelligence/dataset/splits", json_body=payload)

    def tokenize_dataset(self, request: DatasetTokenizeRequest) -> DatasetTokenizeResult:
        """Create a new tokenized JSONL file from a local tokenizer and chosen paths."""
        if not isinstance(request, Mapping):
            raise KriyaConfigurationError("Dataset tokenization request must be a mapping.")
        payload = dict(request)
        allowed = {"schema_version", "source_path", "tokenizer_path", "output_path", "text_field", "max_sequence_length", "max_total_tokens", "max_output_bytes", "max_bytes", "max_rows", "max_line_bytes", "add_special_tokens"}
        if set(payload) - allowed:
            raise KriyaConfigurationError("Dataset tokenization request contains unsupported fields.")
        if payload.get("schema_version") != 1:
            raise KriyaConfigurationError("Dataset tokenization request needs schema_version 1.")
        for field in ("source_path", "tokenizer_path", "output_path"):
            value = payload.get(field)
            if not isinstance(value, str) or not value.strip() or len(value) > 512:
                raise KriyaConfigurationError(f"{field} must contain 1 to 512 characters.")
        if not payload["source_path"].lower().endswith(".jsonl") or not payload["output_path"].lower().endswith(".jsonl"):
            raise KriyaConfigurationError("Dataset source and output paths must end in .jsonl.")
        if payload["source_path"] == payload["output_path"]:
            raise KriyaConfigurationError("Tokenized output path must differ from the source dataset.")
        text_field = payload.get("text_field", "text")
        if not isinstance(text_field, str) or not text_field.strip() or len(text_field) > 160:
            raise KriyaConfigurationError("text_field must contain 1 to 160 characters.")
        for field, maximum in (("max_sequence_length", 131_072), ("max_total_tokens", 100_000_000), ("max_output_bytes", 4 * 1024 * 1024 * 1024), ("max_bytes", 1024 * 1024 * 1024), ("max_rows", 1_000_000), ("max_line_bytes", 16 * 1024 * 1024)):
            defaults = {"max_sequence_length": 4096, "max_total_tokens": 16_000_000, "max_output_bytes": 512 * 1024 * 1024, "max_bytes": 256 * 1024 * 1024, "max_rows": 100_000, "max_line_bytes": 1024 * 1024}
            value = payload.get(field, defaults[field])
            if type(value) is not int or not 1 <= value <= maximum:
                raise KriyaConfigurationError(f"{field} must be an integer between 1 and {maximum}.")
        if payload.get("max_bytes", 256 * 1024 * 1024) < payload.get("max_line_bytes", 1024 * 1024):
            raise KriyaConfigurationError("max_line_bytes cannot exceed max_bytes.")
        if "add_special_tokens" in payload and type(payload["add_special_tokens"]) is not bool:
            raise KriyaConfigurationError("add_special_tokens must be a boolean.")
        return self.request_json("POST", "/api/intelligence/dataset/tokenize", json_body=payload)

    def allocate_adapter(self, request: AdapterAllocationRequest) -> AdapterAllocationResult:
        """Estimate a bounded LoRA rank from explicit projection shapes and a budget."""
        if not isinstance(request, Mapping):
            raise KriyaConfigurationError("Adapter allocation request must be a mapping.")
        payload = dict(request)
        allowed = {"schema_version", "targets", "remaining_memory_bytes", "minimum_rank", "preferred_rank", "parameter_bytes", "gradient_bytes", "optimizer_state_bytes", "safety_factor"}
        if set(payload) - allowed:
            raise KriyaConfigurationError("Adapter allocation request contains unsupported fields.")
        targets = payload.get("targets")
        if payload.get("schema_version") != 1 or not isinstance(targets, list) or not 1 <= len(targets) <= 256:
            raise KriyaConfigurationError("Adapter allocation needs schema_version 1 and between 1 and 256 targets.")
        seen: set[str] = set()
        for target in targets:
            if not isinstance(target, Mapping):
                raise KriyaConfigurationError("Each adapter target must be a mapping.")
            name = target.get("name")
            if not isinstance(name, str) or not name.strip() or len(name) > 128 or name.strip() in seen:
                raise KriyaConfigurationError("Adapter target names must be unique and contain 1 to 128 characters.")
            seen.add(name.strip())
            for field, maximum in (("in_features", 1_000_000), ("out_features", 1_000_000), ("copies", 100_000)):
                value = target.get(field, 1) if field == "copies" else target.get(field)
                if type(value) is not int or not 1 <= value <= maximum:
                    raise KriyaConfigurationError(f"Adapter target {field} must be an integer from 1 to {maximum}.")
        for field, maximum in (("minimum_rank", 64), ("preferred_rank", 64), ("parameter_bytes", 64), ("gradient_bytes", 64), ("optimizer_state_bytes", 64)):
            defaults = {"minimum_rank": 1, "preferred_rank": 16, "parameter_bytes": 4, "gradient_bytes": 4, "optimizer_state_bytes": 8}
            value = payload.get(field, defaults[field])
            if type(value) is not int or not 1 <= value <= maximum:
                raise KriyaConfigurationError(f"{field} must be an integer from 1 to {maximum}.")
        if payload.get("minimum_rank", 1) > payload.get("preferred_rank", 16):
            raise KriyaConfigurationError("minimum_rank cannot exceed preferred_rank.")
        budget = payload.get("remaining_memory_bytes")
        if budget is not None and (type(budget) is not int or not 0 <= budget <= MAX_SIGNED_64):
            raise KriyaConfigurationError("remaining_memory_bytes must be a non-negative signed-64 integer or None.")
        safety = payload.get("safety_factor", 1.25)
        if not _is_finite_number(safety) or not 1 <= safety <= 4:
            raise KriyaConfigurationError("safety_factor must be finite and between 1 and 4.")
        return self.request_json("POST", "/api/intelligence/adapters/allocate", json_body=payload)

    def paired_scores(self, request: PairedScoresRequest) -> PairedScoresResult:
        """Compare paired, precomputed score rows with a seeded bootstrap."""
        if not isinstance(request, Mapping):
            raise KriyaConfigurationError("Paired score request must be a mapping.")
        payload = dict(request)
        allowed = {"schema_version", "baseline", "candidate", "metric", "seed", "replicates", "confidence_level", "higher_is_better"}
        if set(payload) - allowed:
            raise KriyaConfigurationError("Paired score request contains unsupported fields.")
        baseline = payload.get("baseline")
        candidate = payload.get("candidate")
        metric = payload.get("metric")
        if payload.get("schema_version") != 1 or not isinstance(metric, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,63}", metric):
            raise KriyaConfigurationError("Paired score request needs schema_version 1 and a valid metric name.")
        if not isinstance(baseline, list) or not isinstance(candidate, list) or not 2 <= len(baseline) <= 10_000 or len(baseline) != len(candidate):
            raise KriyaConfigurationError("Paired scores require matching baseline and candidate rows between 2 and 10000.")
        id_sets: list[set[str]] = []
        for label, rows in (("Baseline", baseline), ("Candidate", candidate)):
            ids: set[str] = set()
            for row in rows:
                if not isinstance(row, Mapping):
                    raise KriyaConfigurationError(f"{label} score rows must be mappings.")
                row_id, score = row.get("row_id"), row.get("score")
                if not isinstance(row_id, str) or not row_id.strip() or row_id != row_id.strip() or len(row_id) > 256 or row_id in ids or not _is_finite_number(score) or abs(score) > 1_000_000:
                    raise KriyaConfigurationError(f"{label} score rows require unique IDs and finite scores within ±1000000.")
                ids.add(row_id)
            id_sets.append(ids)
        if id_sets[0] != id_sets[1]:
            raise KriyaConfigurationError("Baseline and candidate score rows must have identical row IDs.")
        seed = payload.get("seed", 0)
        replicates = payload.get("replicates", 1_000)
        confidence = payload.get("confidence_level", 0.95)
        if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
            raise KriyaConfigurationError("Paired bootstrap seed must be an integer between 0 and 2^63-1.")
        if type(replicates) is not int or not 100 <= replicates <= 5_000:
            raise KriyaConfigurationError("Paired bootstrap replicates must be an integer between 100 and 5000.")
        if not _is_finite_number(confidence) or not 0.5 <= confidence <= 0.999:
            raise KriyaConfigurationError("confidence_level must be finite and between 0.5 and 0.999.")
        if "higher_is_better" in payload and type(payload["higher_is_better"]) is not bool:
            raise KriyaConfigurationError("higher_is_better must be a boolean.")
        return self.request_json("POST", "/api/intelligence/evaluation/paired-scores", json_body=payload)

    def rank_measured_trials(self, request: RankMeasuredTrialsRequest) -> RankMeasuredTrialsResult:
        """Rank caller-supplied measurements without starting a benchmark or model run."""
        if not isinstance(request, Mapping):
            raise KriyaConfigurationError("Measured trial ranking request must be a mapping.")
        payload = dict(request)
        allowed = {"schema_version", "trials", "priority", "target_tps", "max_memory_gb", "min_quality_score", "max_evaluations"}
        if set(payload) - allowed:
            raise KriyaConfigurationError("Measured trial ranking request contains unsupported fields.")
        trials = payload.get("trials")
        if payload.get("schema_version") != 1 or not isinstance(trials, list) or not 1 <= len(trials) <= 64:
            raise KriyaConfigurationError("Measured trial ranking needs schema_version 1 and between 1 and 64 trials.")
        for trial in trials:
            if not isinstance(trial, Mapping) or not isinstance(trial.get("config"), Mapping) or not trial["config"]:
                raise KriyaConfigurationError("Each measured trial needs a non-empty configuration mapping.")
            config = trial["config"]
            if len(config) > 32:
                raise KriyaConfigurationError("Measured trial configurations cannot contain more than 32 fields.")
            if any(not isinstance(key, str) or not key or len(key) > 100 for key in config):
                raise KriyaConfigurationError("Measured trial configuration keys must contain 1 to 100 characters.")
            if any(
                isinstance(value, int) and not isinstance(value, bool) and not -(2**63) <= value <= MAX_SIGNED_64
                or isinstance(value, float) and not _is_finite_number(value)
                or isinstance(value, str) and len(value) > 256
                or not isinstance(value, (str, int, float, bool))
                for value in config.values()
            ):
                raise KriyaConfigurationError("Measured trial configurations must use finite JSON scalar values.")
            metrics = trial.get("metrics")
            supported_metrics = {"tokens_per_second", "peak_memory_gb", "quality_score"}
            if not isinstance(metrics, Mapping) or not metrics or len(metrics) > 3 or set(metrics) - supported_metrics:
                raise KriyaConfigurationError("Measured trial metrics must use one or more supported metric names.")
            for name, value in metrics.items():
                if not _is_finite_number(value) or value < 0 or (name == "peak_memory_gb" and value == 0) or (name == "quality_score" and value > 1):
                    raise KriyaConfigurationError("Measured trial metrics are outside the supported ranges.")
        priority = payload.get("priority", "balanced")
        if not isinstance(priority, str) or priority not in {"balanced", "speed", "quality", "memory"}:
            raise KriyaConfigurationError("Measured trial priority must be balanced, speed, quality or memory.")
        for field, minimum, maximum in (("target_tps", 0.0, 100_000.0), ("max_memory_gb", 0.0, 1_000_000.0), ("min_quality_score", 0.0, 1.0)):
            value = payload.get(field)
            if value is None:
                continue
            if not _is_finite_number(value):
                raise KriyaConfigurationError(f"{field} must be a finite number.")
            in_range = 0 <= value <= maximum if field == "min_quality_score" else minimum < value <= maximum
            if not in_range:
                raise KriyaConfigurationError(f"{field} is outside the supported range.")
        max_evaluations = payload.get("max_evaluations", 64)
        if type(max_evaluations) is not int or not 1 <= max_evaluations <= 64:
            raise KriyaConfigurationError("max_evaluations must be an integer between 1 and 64.")
        if max_evaluations < len(trials):
            raise KriyaConfigurationError("max_evaluations must be at least the number of supplied trials.")
        payload.setdefault("max_evaluations", 64)
        return self.request_json("POST", "/api/intelligence/optimizer/rank-measured-trials", json_body=payload)

    def start_fine_tuning_job(self, request: FineTuningStartRequest) -> FineTuningJob:
        """Start a bounded local LoRA job with optional adaptive learning-rate controls."""
        if not isinstance(request, Mapping):
            raise KriyaConfigurationError("Fine-tuning request must be a mapping.")
        payload = dict(request)
        allowed = {
            "model_path", "dataset_path", "output_dir", "text_field", "max_steps",
            "sequence_length", "learning_rate", "learning_rate_policy", "learning_rate_factor",
            "learning_rate_patience", "minimum_learning_rate", "learning_rate_improvement_threshold",
            "lora_rank", "checkpoint_interval", "output_policy",
        }
        if set(payload) - allowed:
            raise KriyaConfigurationError("Fine-tuning request contains unsupported fields.")
        for field in ("model_path", "dataset_path", "output_dir"):
            value = payload.get(field)
            if not isinstance(value, str) or not value.strip() or len(value) > 4096:
                raise KriyaConfigurationError(f"{field} must contain 1 to 4096 characters.")
        text_field = payload.get("text_field", "text")
        if not isinstance(text_field, str) or not text_field.strip() or len(text_field) > 64:
            raise KriyaConfigurationError("text_field must contain 1 to 64 characters.")
        max_steps = payload.get("max_steps", 20)
        sequence_length = payload.get("sequence_length", 512)
        lora_rank = payload.get("lora_rank", 8)
        checkpoint_interval = payload.get("checkpoint_interval", 0)
        for field, value, minimum, maximum in (
            ("max_steps", max_steps, 1, 1000),
            ("sequence_length", sequence_length, 32, 2048),
            ("lora_rank", lora_rank, 1, 64),
            ("checkpoint_interval", checkpoint_interval, 0, 1000),
        ):
            if type(value) is not int or not minimum <= value <= maximum:
                raise KriyaConfigurationError(f"{field} must be an integer between {minimum} and {maximum}.")
        learning_rate = payload.get("learning_rate", 0.0001)
        if not _is_finite_number(learning_rate) or not 0.000001 <= learning_rate <= 0.01:
            raise KriyaConfigurationError("learning_rate must be finite and between 0.000001 and 0.01.")
        policy = payload.get("learning_rate_policy", "constant")
        if not isinstance(policy, str) or policy not in {"constant", "loss_plateau"}:
            raise KriyaConfigurationError("learning_rate_policy must be constant or loss_plateau.")
        factor = payload.get("learning_rate_factor", 0.5)
        if not _is_finite_number(factor) or not 0.1 <= factor <= 0.9:
            raise KriyaConfigurationError("learning_rate_factor must be finite and between 0.1 and 0.9.")
        patience = payload.get("learning_rate_patience", 2)
        if type(patience) is not int or not 1 <= patience <= 100:
            raise KriyaConfigurationError("learning_rate_patience must be an integer between 1 and 100.")
        minimum_rate = payload.get("minimum_learning_rate", 0.000001)
        if not _is_finite_number(minimum_rate) or not 0.000001 <= minimum_rate <= learning_rate:
            raise KriyaConfigurationError("minimum_learning_rate must be at least 0.000001 and no greater than learning_rate.")
        improvement_threshold = payload.get("learning_rate_improvement_threshold", 0.001)
        if not _is_finite_number(improvement_threshold) or not 0 <= improvement_threshold <= 0.5:
            raise KriyaConfigurationError("learning_rate_improvement_threshold must be finite and between 0 and 0.5.")
        output_policy = payload.get("output_policy", "empty")
        if not isinstance(output_policy, str) or output_policy not in {"new", "empty", "resume"}:
            raise KriyaConfigurationError("output_policy must be new, empty, or resume.")
        if output_policy == "resume" and checkpoint_interval == 0:
            raise KriyaConfigurationError("Resume policy requires a non-zero checkpoint interval.")
        return self.request_json("POST", "/api/fine-tuning/jobs", json_body=payload)

    @staticmethod
    def _validate_autonomous_experiment_id(experiment_id: str) -> None:
        if (
            not isinstance(experiment_id, str)
            or not 1 <= len(experiment_id) <= 64
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", experiment_id) is None
        ):
            raise KriyaConfigurationError("Autonomous experiment ID must contain 1 to 64 safe identifier characters.")

    @staticmethod
    def _validate_workspace_relative_path(value: object, field: str) -> None:
        if (
            not isinstance(value, str)
            or not value
            or len(value) > 4096
            or value != value.strip()
            or value.startswith(("/", "\\"))
            or value.startswith("~")
            or "\\" in value
            or "\x00" in value
            or re.match(r"^[A-Za-z]:", value) is not None
            or any(ord(character) < 32 or ord(character) == 127 for character in value)
            or any(part in {"", ".", ".."} for part in value.split("/"))
        ):
            raise KriyaConfigurationError(f"{field} must be a safe workspace-relative path.")

    def start_autonomous_experiment(
        self, request: AutonomousExperimentStartRequest
    ) -> AutonomousExperimentResult:
        """Start a bounded local autonomous training experiment."""
        if not isinstance(request, Mapping):
            raise KriyaConfigurationError("Autonomous experiment request must be a mapping.")
        payload = dict(request)
        allowed = {
            "model_path", "dataset_path", "output_dir", "objective", "time_budget_seconds",
            "memory_budget_bytes", "max_steps", "max_trials", "sequence_length", "text_field",
            "seed", "experiment_id",
        }
        if set(payload) - allowed:
            raise KriyaConfigurationError("Autonomous experiment request contains unsupported fields.")
        for field in ("model_path", "dataset_path"):
            self._validate_workspace_relative_path(payload.get(field), field)
        if payload.get("output_dir") is not None:
            self._validate_workspace_relative_path(payload["output_dir"], "output_dir")
        objective = payload.get("objective", "accuracy")
        if not isinstance(objective, str) or objective not in {"accuracy", "quality", "speed", "balanced"}:
            raise KriyaConfigurationError("objective must be accuracy, quality, speed or balanced.")
        integer_bounds = (
            ("time_budget_seconds", payload.get("time_budget_seconds", 3600), 15, 604800),
            ("max_steps", payload.get("max_steps", 12), 1, 1000),
            ("max_trials", payload.get("max_trials", 6), 2, 12),
            ("sequence_length", payload.get("sequence_length", 128), 32, 2048),
            ("seed", payload.get("seed", 1729), 0, 2**31 - 1),
        )
        for field, value, minimum, maximum in integer_bounds:
            if type(value) is not int or not minimum <= value <= maximum:
                raise KriyaConfigurationError(f"{field} must be an integer between {minimum} and {maximum}.")
        memory_budget = payload.get("memory_budget_bytes")
        if memory_budget is not None and (
            type(memory_budget) is not int or not 256 * 1024 * 1024 <= memory_budget <= MAX_SIGNED_64
        ):
            raise KriyaConfigurationError("memory_budget_bytes must be an integer of at least 256 MiB within signed 64-bit bytes.")
        text_field = payload.get("text_field", "text")
        if not isinstance(text_field, str) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", text_field) is None:
            raise KriyaConfigurationError("text_field must be a valid JSON field name of at most 64 characters.")
        if payload.get("experiment_id") is not None:
            self._validate_autonomous_experiment_id(payload["experiment_id"])
        return self.request_json("POST", "/api/autonomous-experiments", json_body=payload)

    def autonomous_experiment(self, experiment_id: str) -> AutonomousExperimentResult:
        """Read one safe workspace-local autonomous experiment summary."""
        self._validate_autonomous_experiment_id(experiment_id)
        return self.request_json(
            "GET", f"/api/autonomous-experiments/{quote(experiment_id, safe='')}"
        )

    def resume_autonomous_experiment(self, experiment_id: str) -> AutonomousExperimentResult:
        """Resume a paused autonomous experiment after server-side validation."""
        self._validate_autonomous_experiment_id(experiment_id)
        return self.request_json(
            "POST", f"/api/autonomous-experiments/{quote(experiment_id, safe='')}/resume"
        )

    def cancel_autonomous_experiment(self, experiment_id: str) -> AutonomousExperimentResult:
        """Pause a running autonomous experiment at a safe trial boundary."""
        self._validate_autonomous_experiment_id(experiment_id)
        return self.request_json(
            "POST", f"/api/autonomous-experiments/{quote(experiment_id, safe='')}/cancel"
        )


    @staticmethod
    def _validate_prediction_job_id(job_id: str) -> None:
        if (
            not isinstance(job_id, str)
            or len(job_id) != 32
            or any(character not in "0123456789abcdef" for character in job_id)
        ):
            raise KriyaConfigurationError("Prediction job ID must be 32 lowercase hexadecimal characters.")

    def prediction_jobs(self, *, limit: int = 20) -> PredictionJobPage:
        """List workspace-local prediction-job summaries without returning generated text."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
            raise KriyaConfigurationError("Prediction job list limit must be between 1 and 50.")
        return self.request_json("GET", "/api/prediction-jobs", params={"limit": limit})

    def start_prediction_job(self, request: PredictionJobStartRequest) -> PredictionJobStartResult:
        """Start a bounded local JSONL prediction job; this consumes local compute."""
        if not isinstance(request, Mapping):
            raise KriyaConfigurationError("Prediction job start request must be a mapping.")
        payload = dict(request)
        allowed = {
            "model_path", "adapter_path", "dataset_path", "output_path",
            "prompt_field", "reference_field", "prediction_field",
            "max_new_tokens", "temperature", "seed", "device", "precision",
        }
        if set(payload) - allowed:
            raise KriyaConfigurationError("Prediction job start request contains unsupported fields.")
        for field, maximum in (("model_path", 4096), ("dataset_path", 512), ("output_path", 512)):
            value = payload.get(field)
            if not isinstance(value, str) or not value.strip() or len(value) > maximum:
                raise KriyaConfigurationError(f"Prediction job start requires a non-empty {field} of at most {maximum} characters.")
        defaults = {"prompt_field": "prompt", "reference_field": "reference", "prediction_field": "prediction"}
        field_values = []
        field_pattern = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,159}$")
        for field, default in defaults.items():
            value = payload.get(field, default)
            if not isinstance(value, str) or not field_pattern.fullmatch(value):
                raise KriyaConfigurationError(f"Prediction job {field} must be a valid JSON field name of at most 160 characters.")
            field_values.append(value)
        if len(set(field_values)) != len(field_values):
            raise KriyaConfigurationError("Prompt, reference, and prediction fields must be different.")
        if not payload["dataset_path"].startswith("data/"):
            raise KriyaConfigurationError("Prediction input must be a workspace-relative path under data/.")
        output_path = payload["output_path"]
        if (
            not output_path.startswith("data/")
            or output_path.count("/") != 1
            or not output_path.lower().endswith(".jsonl")
        ):
            raise KriyaConfigurationError("Prediction output must be a direct-child data/NAME.jsonl path.")
        if output_path == payload["dataset_path"]:
            raise KriyaConfigurationError("Prediction output must differ from the source dataset.")
        if "max_new_tokens" in payload and (
            isinstance(payload["max_new_tokens"], bool)
            or not isinstance(payload["max_new_tokens"], int)
            or not 1 <= payload["max_new_tokens"] <= 64
        ):
            raise KriyaConfigurationError("max_new_tokens must be an integer between 1 and 64.")
        if "temperature" in payload and (
            isinstance(payload["temperature"], bool)
            or not isinstance(payload["temperature"], (int, float))
            or not _is_finite_number(payload["temperature"])
            or not 0 <= payload["temperature"] <= 2
        ):
            raise KriyaConfigurationError("temperature must be a finite number between 0 and 2.")
        if "seed" in payload and payload["seed"] is not None and (
            isinstance(payload["seed"], bool)
            or not isinstance(payload["seed"], int)
            or not 0 <= payload["seed"] <= 2**63 - 1
        ):
            raise KriyaConfigurationError("seed must be an integer between 0 and 2^63-1.")
        adapter = payload.get("adapter_path")
        if adapter is not None and (
            not isinstance(adapter, str) or not adapter.strip() or len(adapter) > 4096
        ):
            raise KriyaConfigurationError("adapter_path must be omitted or contain 1 to 4096 characters.")
        device = payload.get("device", "auto")
        precision = payload.get("precision", "auto")
        if not isinstance(device, str) or device not in {"auto", "cpu", "cuda", "rocm", "mps", "xpu"}:
            raise KriyaConfigurationError("device is not a supported local prediction device.")
        if not isinstance(precision, str) or precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise KriyaConfigurationError("precision is not a supported local prediction precision.")
        if device == "mps" and precision == "bf16":
            raise KriyaConfigurationError("BF16 precision is not supported on Metal/MPS.")
        return self.request_json("POST", "/api/prediction-jobs", json_body=payload)

    def prediction_job(self, job_id: str) -> PredictionJobStatusResult:
        """Read a single workspace-local prediction job summary."""
        self._validate_prediction_job_id(job_id)
        return self.request_json("GET", f"/api/prediction-jobs/{quote(job_id, safe='')}")

    def resume_prediction_job(self, job_id: str) -> PredictionJobResumeResult:
        """Resume an interrupted job after KRIYA verifies its saved inputs and checkpoint."""
        self._validate_prediction_job_id(job_id)
        return self.request_json("POST", f"/api/prediction-jobs/{quote(job_id, safe='')}/resume")

    def cancel_prediction_job(self, job_id: str) -> PredictionJobCancelResult:
        """Request cooperative cancellation of a workspace-local prediction job."""
        self._validate_prediction_job_id(job_id)
        return self.request_json("POST", f"/api/prediction-jobs/{quote(job_id, safe='')}/cancel")

    def plugin_manifests(self) -> dict[str, Any]:
        return self.request_json("GET", "/api/security/plugins")

    def workspace_diagnostics(self) -> dict[str, Any]:
        """Return read-only workspace configuration, dependency, path, and storage diagnostics."""
        return self.request_json("GET", "/api/diagnostics/workspace")

    def roadmap_audit(self) -> dict[str, Any]:
        """Return the local scoped-roadmap status audit without accepting arbitrary paths."""
        return self.request_json("GET", "/api/diagnostics/roadmap")

    def runtime_traces(
        self, *, limit: int = 50, offset: int = 0, search: str = ""
    ) -> dict[str, Any]:
        """Read a bounded page of privacy-filtered in-memory runtime trace metadata."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
            raise KriyaConfigurationError("Runtime trace limit must be between 1 and 200.")
        if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset <= 200:
            raise KriyaConfigurationError("Runtime trace offset must be between 0 and 200.")
        if not isinstance(search, str) or len(search) > 120:
            raise KriyaConfigurationError("Runtime trace search must contain at most 120 characters.")
        return self.request_json(
            "GET", "/api/diagnostics/runtime-traces",
            params={"limit": limit, "offset": offset, "search": search},
        )

    def security_audit(self) -> dict[str, Any]:
        """Return read-only, credential-redacted local security posture findings."""
        return self.request_json("GET", "/api/security/audit")

    def software_bill_of_materials(self) -> dict[str, Any]:
        """Return the bounded SPDX 2.3 inventory of installed Python distributions."""
        return self.request_json("GET", "/api/security/sbom")

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> "KriyaClient":
        if self._closed:
            raise KriyaConfigurationError("KriyaClient is closed.")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
