import { KriyaAPIError, KriyaConfigurationError, KriyaNetworkError, type KriyaErrorEnvelope } from "./errors.js";
import type {
  KriyaAPIContractMetadata,
  KriyaAutonomousExperimentResult,
  KriyaAutonomousExperimentStartRequest,
  KriyaAdapterAllocationRequest,
  KriyaAdapterAllocationResult,
  KriyaClientOptions,
  KriyaDatasetSplitRequest,
  KriyaDatasetSplitResult,
  KriyaDatasetTokenizeRequest,
  KriyaDatasetTokenizeResult,
  KriyaEngineStatus,
  KriyaEngineTelemetry,
  KriyaFineTuningJob,
  KriyaFineTuningStartRequest,
  KriyaHealth,
  KriyaKnowledgeBase,
  KriyaPairedScoresRequest,
  KriyaPairedScoresResult,
  KriyaPluginManifestRegistry,
  KriyaRankMeasuredTrialsRequest,
  KriyaRankMeasuredTrialsResult,
  KriyaPredictionJobCancelResult,
  KriyaPredictionJobPage,
  KriyaPredictionJobStartRequest,
  KriyaPredictionJobStartResult,
  KriyaPredictionJobResumeResult,
  KriyaPredictionJobStatusResult,
  KriyaRequestOptions,
  KriyaTelemetryHistory,
  KriyaTelemetryHistorySettings,
  KriyaWorkspaceBackupRestoreResult,
  KriyaWorkspaceCatalog,
  KriyaWorkspaceSummary,
} from "./types.js";

export const API_CONTRACT_VERSION = 1 as const;
export const DEFAULT_BASE_URL = "http://127.0.0.1:40507";

type HTTPMethod = "GET" | "HEAD" | "POST" | "PUT" | "PATCH" | "DELETE";

interface PendingResponse {
  response: Response;
  requestId: string;
  cleanup: () => void;
  timedOut: () => boolean;
  externallyAborted: () => boolean;
}

function hasControlCharacters(value: string): boolean {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
}

function parseErrorEnvelope(text: string): KriyaErrorEnvelope {
  if (!text) return {};
  try {
    const value: unknown = JSON.parse(text);
    return typeof value === "object" && value !== null && !Array.isArray(value)
      ? value as KriyaErrorEnvelope
      : {};
  } catch {
    return {};
  }
}

function requestId(): string {
  const cryptoApi = globalThis.crypto;
  if (cryptoApi && typeof cryptoApi.randomUUID === "function") {
    return cryptoApi.randomUUID().replaceAll("-", "");
  }
  if (cryptoApi && typeof cryptoApi.getRandomValues === "function") {
    const bytes = cryptoApi.getRandomValues(new Uint8Array(16));
    return Array.from(bytes, (value) => value.toString(16).padStart(2, "0")).join("");
  }
  throw new KriyaConfigurationError("A cryptographically secure random source is required for request IDs.");
}

function validateHeaders(headers: Record<string, string> | undefined): Record<string, string> {
  const result: Record<string, string> = {};
  const seenNames = new Set<string>();
  const protectedHeaders = new Set([
    "authorization",
    "x-request-id",
    "x-kriya-workspace-id",
    "host",
    "content-length",
  ]);
  for (const [name, value] of Object.entries(headers ?? {})) {
    if (!name.trim() || typeof value !== "string") {
      throw new KriyaConfigurationError("Additional headers need non-empty names and string values.");
    }
    const lower = name.toLowerCase();
    if (protectedHeaders.has(lower)) {
      throw new KriyaConfigurationError(`The ${name} header is managed by KriyaClient.`);
    }
    if (seenNames.has(lower)) {
      throw new KriyaConfigurationError(`The ${name} header was supplied more than once.`);
    }
    seenNames.add(lower);
    if (hasControlCharacters(name + value)) {
      throw new KriyaConfigurationError("Additional headers must not contain control characters.");
    }
    result[name] = value;
  }
  return result;
}

export class KriyaClient {
  readonly baseUrl: string;
  readonly timeoutMs: number;
  private readonly token: string | undefined;
  private readonly workspaceId: string | undefined;
  private readonly additionalHeaders: Record<string, string>;
  private readonly fetchImpl: typeof fetch;
  private closed = false;

  constructor(options: KriyaClientOptions = {}) {
    const baseUrl = options.baseUrl ?? DEFAULT_BASE_URL;
    let parsed: URL;
    try {
      parsed = new URL(baseUrl);
    } catch {
      throw new KriyaConfigurationError("baseUrl must be a valid HTTP(S) origin.");
    }
    if (
      !["http:", "https:"].includes(parsed.protocol)
      || !parsed.hostname
      || parsed.username
      || parsed.password
      || parsed.pathname !== "/"
      || parsed.search
      || parsed.hash
    ) {
      throw new KriyaConfigurationError("baseUrl must be an HTTP(S) origin without credentials, path, query or fragment.");
    }
    const localHostname = parsed.hostname.toLowerCase().replace(/\.$/, "");
    const local = ["localhost", "127.0.0.1", "[::1]", "::1"].includes(localHostname);
    if (parsed.protocol !== "https:" && !local) {
      throw new KriyaConfigurationError("Non-loopback KRIYA services must use HTTPS.");
    }
    if (
      options.token !== undefined
      && (!options.token.trim() || hasControlCharacters(options.token))
    ) {
      throw new KriyaConfigurationError("Bearer token must be a non-empty printable single-line string.");
    }
    if (
      options.workspaceId !== undefined
      && (
        !options.workspaceId.trim()
        || options.workspaceId.length > 128
        || hasControlCharacters(options.workspaceId)
      )
    ) {
      throw new KriyaConfigurationError("Workspace ID must contain 1 to 128 printable characters.");
    }
    const timeout = options.timeoutMs ?? 30_000;
    if (!Number.isSafeInteger(timeout) || timeout < 1 || timeout > 900_000) {
      throw new KriyaConfigurationError("timeoutMs must be an integer between 1 and 900000.");
    }
    this.baseUrl = parsed.origin;
    this.timeoutMs = timeout;
    this.token = options.token;
    this.workspaceId = options.workspaceId;
    this.additionalHeaders = validateHeaders(options.headers);
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  }

  private url(path: string, params?: KriyaRequestOptions["params"]): URL {
    if (!path.startsWith("/api/") || path.startsWith("//") || path.includes("\\") || path.includes("#")) {
      throw new KriyaConfigurationError("SDK paths must be relative KRIYA /api/ routes.");
    }
    if (path.split("/").some((part) => part === "." || part === "..")) {
      throw new KriyaConfigurationError("SDK paths must not contain dot segments.");
    }
    const url = new URL(path, this.baseUrl);
    for (const [key, value] of Object.entries(params ?? {})) {
      if (value !== undefined && value !== null) url.searchParams.set(key, String(value));
    }
    return url;
  }

  private async send(
    method: HTTPMethod,
    path: string,
    options: KriyaRequestOptions & { body?: BodyInit | null; jsonBody?: unknown; contentType?: string } = {},
  ): Promise<PendingResponse> {
    if (this.closed) throw new KriyaConfigurationError("KriyaClient is closed.");
    if (options.body != null && options.jsonBody !== undefined) {
      throw new KriyaConfigurationError("Supply body or jsonBody, not both.");
    }
    const id = requestId();
    const headers = new Headers({
      Accept: "application/json",
      ...this.additionalHeaders,
    });
    const requestHeaderNames = new Set<string>();
    for (const [name, value] of Object.entries(options.headers ?? {})) {
      const lower = name.toLowerCase();
      if (["authorization", "x-request-id", "x-kriya-workspace-id", "host", "content-length"].includes(lower)) {
        throw new KriyaConfigurationError(`The ${name} header is managed by KriyaClient.`);
      }
      if (!name.trim() || hasControlCharacters(name + value)) {
        throw new KriyaConfigurationError("Per-request headers must use printable names and values.");
      }
      if (requestHeaderNames.has(lower)) {
        throw new KriyaConfigurationError(`The ${name} header was supplied more than once.`);
      }
      requestHeaderNames.add(lower);
      headers.set(name, value);
    }
    headers.set("X-Request-ID", id);
    if (this.workspaceId) headers.set("X-KRIYA-Workspace-ID", this.workspaceId);
    if (this.token) headers.set("Authorization", `Bearer ${this.token}`);
    let body = options.body ?? null;
    if (options.jsonBody !== undefined) {
      try {
        body = JSON.stringify(options.jsonBody, (_key, value) => {
          if (typeof value === "number" && !Number.isFinite(value)) {
            throw new TypeError("Non-finite JSON numbers are not supported.");
          }
          return value;
        });
      } catch {
        throw new KriyaConfigurationError("Request body must contain finite JSON-compatible values.");
      }
      headers.set("Content-Type", "application/json");
    } else if (body !== null && options.contentType) {
      headers.set("Content-Type", options.contentType);
    }
    const timeoutMs = options.timeoutMs ?? this.timeoutMs;
    if (!Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 900_000) {
      throw new KriyaConfigurationError("timeoutMs must be an integer between 1 and 900000.");
    }
    const url = this.url(path, options.params);
    const controller = new AbortController();
    let didTimeOut = false;
    let cleaned = false;
    const timer = setTimeout(() => {
      didTimeOut = true;
      controller.abort();
    }, timeoutMs);
    const externalSignal = options.signal;
    const abortExternal = () => controller.abort(externalSignal?.reason);
    if (externalSignal?.aborted) abortExternal();
    else externalSignal?.addEventListener("abort", abortExternal, { once: true });
    const cleanup = () => {
      if (cleaned) return;
      cleaned = true;
      clearTimeout(timer);
      externalSignal?.removeEventListener("abort", abortExternal);
    };
    try {
      const response = await this.fetchImpl(url, {
        method,
        headers,
        body,
        redirect: "error",
        signal: controller.signal,
      });
      return {
        response,
        requestId: id,
        cleanup,
        timedOut: () => didTimeOut,
        externallyAborted: () => Boolean(externalSignal?.aborted),
      };
    } catch (cause) {
      cleanup();
      const message = didTimeOut
        ? "KRIYA request timed out."
        : externalSignal?.aborted
          ? "KRIYA request was cancelled."
          : "KRIYA service could not be reached.";
      throw new KriyaNetworkError(message, id, { cause });
    }
  }

  private responseReadError(pending: PendingResponse, cause: unknown): KriyaNetworkError {
    const message = pending.timedOut()
      ? "KRIYA request timed out while reading the response."
      : pending.externallyAborted()
        ? "KRIYA request was cancelled while reading the response."
        : "KRIYA response body could not be read.";
    return new KriyaNetworkError(message, pending.requestId, { cause });
  }

  private async checkedResponse(
    method: HTTPMethod,
    path: string,
    options: KriyaRequestOptions & { body?: BodyInit | null; jsonBody?: unknown; contentType?: string } = {},
  ): Promise<PendingResponse> {
    const pending = await this.send(method, path, options);
    const response = pending.response;
    if (!response.ok) {
      let text: string;
      try {
        text = await response.text();
      } catch (cause) {
        pending.cleanup();
        throw this.responseReadError(pending, cause);
      }
      pending.cleanup();
      const payload = parseErrorEnvelope(text);
      const error = payload.error ?? {};
      const message = error.message ?? payload.detail ?? `KRIYA API request failed with HTTP ${response.status}.`;
      throw new KriyaAPIError(
        message,
        response.status,
        error.code ?? null,
        response.headers.get("X-Request-ID") ?? payload.request_id ?? pending.requestId,
        error.details,
      );
    }
    return pending;
  }

  async request<TResponse>(
    method: HTTPMethod,
    path: string,
    options: KriyaRequestOptions & { jsonBody?: unknown; body?: BodyInit | null; contentType?: string } = {},
  ): Promise<TResponse> {
    const pending = await this.checkedResponse(method, path, options);
    const response = pending.response;
    if (response.status === 204) {
      pending.cleanup();
      return undefined as TResponse;
    }
    let text: string;
    try {
      text = await response.text();
    } catch (cause) {
      pending.cleanup();
      throw this.responseReadError(pending, cause);
    }
    pending.cleanup();
    if (!text) return undefined as TResponse;
    try {
      return JSON.parse(text) as TResponse;
    } catch {
      throw new KriyaNetworkError(
        "KRIYA returned a successful response that was not valid JSON.",
        response.headers.get("X-Request-ID") ?? pending.requestId,
      );
    }
  }

  private async requestBytes(method: HTTPMethod, path: string, options: KriyaRequestOptions = {}): Promise<Uint8Array> {
    const pending = await this.checkedResponse(method, path, options);
    try {
      return new Uint8Array(await pending.response.arrayBuffer());
    } catch (cause) {
      throw this.responseReadError(pending, cause);
    } finally {
      pending.cleanup();
    }
  }

  health(): Promise<KriyaHealth> {
    return this.request("GET", "/api/health");
  }

  meta(): Promise<KriyaAPIContractMetadata> {
    return this.request("GET", "/api/meta");
  }

  openapi(): Promise<Record<string, unknown>> {
    return this.request("GET", "/api/openapi.json");
  }

  runtime(): Promise<Record<string, unknown>> {
    return this.request("GET", "/api/workspace/runtime");
  }

  models(options: { limit?: number; offset?: number; search?: string } = {}): Promise<Record<string, unknown>> {
    return this.request("GET", "/api/workspace/models", { params: options });
  }

  datasets(options: { limit?: number; offset?: number; search?: string } = {}): Promise<Record<string, unknown>> {
    return this.request("GET", "/api/workspace/datasets", { params: options });
  }

  workspaces(): Promise<KriyaWorkspaceCatalog> {
    return this.request("GET", "/api/workspaces");
  }

  createWorkspace(name: string): Promise<{ workspace: KriyaWorkspaceSummary }> {
    if (!name.trim() || name.length > 64 || hasControlCharacters(name)) {
      throw new KriyaConfigurationError("Workspace name must contain 1 to 64 printable characters.");
    }
    return this.request("POST", "/api/workspaces", { jsonBody: { name } });
  }

  renameWorkspace(workspaceId: string, name: string): Promise<{ workspace: KriyaWorkspaceSummary }> {
    if (!workspaceId.trim() || workspaceId.length > 128 || hasControlCharacters(workspaceId)) {
      throw new KriyaConfigurationError("Workspace ID must contain 1 to 128 printable characters.");
    }
    if (!name.trim() || name.length > 64 || hasControlCharacters(name)) {
      throw new KriyaConfigurationError("Workspace name must contain 1 to 64 printable characters.");
    }
    return this.request("PATCH", `/api/workspaces/${encodeURIComponent(workspaceId)}`, {
      jsonBody: { name },
    });
  }

  downloadWorkspaceBackup(workspaceId: string, options: { timeoutMs?: number; signal?: AbortSignal } = {}): Promise<Uint8Array> {
    return this.requestBytes("GET", `/api/workspaces/${encodeURIComponent(workspaceId)}/backup`, {
      ...options,
      timeoutMs: options.timeoutMs ?? this.timeoutMs,
    });
  }

  async downloadWorkspaceBackupStream(
    workspaceId: string,
    options: { timeoutMs?: number; signal?: AbortSignal } = {},
  ): Promise<ReadableStream<Uint8Array>> {
    const pending = await this.checkedResponse(
      "GET",
      `/api/workspaces/${encodeURIComponent(workspaceId)}/backup`,
      { ...options, timeoutMs: options.timeoutMs ?? this.timeoutMs },
    );
    const body = pending.response.body;
    if (!body) {
      pending.cleanup();
      throw new KriyaNetworkError("KRIYA returned an empty backup stream.", pending.requestId);
    }
    const reader = body.getReader();
    return new ReadableStream<Uint8Array>({
      async pull(controller) {
        try {
          const chunk = await reader.read();
          if (chunk.done) {
            pending.cleanup();
            controller.close();
          } else {
            controller.enqueue(chunk.value);
          }
        } catch (cause) {
          pending.cleanup();
          controller.error(new KriyaNetworkError(
            pending.timedOut()
              ? "KRIYA backup download timed out."
              : "KRIYA backup stream failed.",
            pending.requestId,
            { cause },
          ));
        }
      },
      async cancel(reason) {
        pending.cleanup();
        await reader.cancel(reason);
      },
    });
  }

  restoreWorkspaceBackup(
    archive: Blob,
    name: string,
    options: { timeoutMs?: number; signal?: AbortSignal } = {},
  ): Promise<KriyaWorkspaceBackupRestoreResult> {
    if (!(archive instanceof Blob) || archive.size === 0) {
      throw new KriyaConfigurationError("Backup archive must be a non-empty Blob.");
    }
    if (!name.trim() || name.length > 64 || hasControlCharacters(name)) {
      throw new KriyaConfigurationError("Restored workspace name must contain 1 to 64 printable characters.");
    }
    return this.request("POST", "/api/workspaces/backup/restore", {
      params: { name },
      body: archive,
      contentType: "application/zip",
      ...options,
      timeoutMs: options.timeoutMs ?? this.timeoutMs,
    });
  }

  engineStatus(): Promise<KriyaEngineStatus> {
    return this.request("GET", "/api/engine/status");
  }

  engineTelemetry(): Promise<KriyaEngineTelemetry> {
    return this.request("GET", "/api/engine/telemetry");
  }

  telemetryHistory(limit = 500): Promise<KriyaTelemetryHistory> {
    return this.request("GET", "/api/engine/telemetry-history", { params: { limit } });
  }

  configureTelemetryHistory(settings: KriyaTelemetryHistorySettings): Promise<KriyaTelemetryHistory> {
    return this.request("PUT", "/api/engine/telemetry-history/settings", { jsonBody: settings });
  }

  recordTelemetrySample(): Promise<{ sample: KriyaTelemetryHistory["samples"][number]; history: KriyaTelemetryHistory }> {
    return this.request("POST", "/api/engine/telemetry-history");
  }

  clearTelemetryHistory(): Promise<KriyaTelemetryHistory> {
    return this.request("DELETE", "/api/engine/telemetry-history");
  }

  knowledgeBases(): Promise<{ knowledge_bases: KriyaKnowledgeBase[]; [key: string]: unknown }> {
    return this.request("GET", "/api/workspace/knowledge-bases");
  }

  createKnowledgeBase(name: string, description = ""): Promise<{ knowledge_base: KriyaKnowledgeBase; [key: string]: unknown }> {
    return this.request("POST", "/api/workspace/knowledge-bases", { jsonBody: { name, description } });
  }

  searchKnowledgeBase(
    baseId: string,
    query: string,
    options: Record<string, unknown> = {},
  ): Promise<Record<string, unknown>> {
    return this.request(
      "POST",
      `/api/workspace/knowledge-bases/${encodeURIComponent(baseId)}/search`,
      { jsonBody: { query, ...options } },
    );
  }

  datasetSplitManifest(request: KriyaDatasetSplitRequest): Promise<KriyaDatasetSplitResult> {
    if (!request || request.schema_version !== 1 || !request.path?.trim() || request.path.length > 512) {
      throw new KriyaConfigurationError("Dataset split request needs schema_version 1 and a path of 1 to 512 characters.");
    }
    if (!request.path.toLowerCase().endsWith(".jsonl")) {
      throw new KriyaConfigurationError("Dataset split path must end in .jsonl.");
    }
    if (request.seed !== undefined && !((typeof request.seed === "string" && request.seed.length <= 128) || (typeof request.seed === "number" && Number.isSafeInteger(request.seed)))) {
      throw new KriyaConfigurationError("Dataset split seed must be a short string or safe integer.");
    }
    if (request.ratios) {
      const values = [request.ratios.train, request.ratios.validation, request.ratios.test];
      if (values.some((value) => !Number.isFinite(value) || value < 0 || value > 1) || Math.abs(values.reduce((sum, value) => sum + value, 0) - 1) > 1e-9 || request.ratios.train <= 0) {
        throw new KriyaConfigurationError("Dataset split ratios must be finite, sum to 1, and allocate rows to training.");
      }
    }
    return this.request("POST", "/api/intelligence/dataset/splits", { jsonBody: request });
  }

  tokenizeDataset(request: KriyaDatasetTokenizeRequest): Promise<KriyaDatasetTokenizeResult> {
    if (!request || request.schema_version !== 1) {
      throw new KriyaConfigurationError("Dataset tokenization request needs schema_version 1.");
    }
    for (const [field, value] of [["source_path", request.source_path], ["tokenizer_path", request.tokenizer_path], ["output_path", request.output_path]] as const) {
      if (typeof value !== "string" || !value.trim() || value.length > 512) {
        throw new KriyaConfigurationError(`${field} must contain 1 to 512 characters.`);
      }
    }
    if (!request.source_path.toLowerCase().endsWith(".jsonl") || !request.output_path.toLowerCase().endsWith(".jsonl")) {
      throw new KriyaConfigurationError("Dataset source and output paths must end in .jsonl.");
    }
    if (request.source_path === request.output_path) {
      throw new KriyaConfigurationError("Tokenized output path must differ from the source dataset.");
    }
    return this.request("POST", "/api/intelligence/dataset/tokenize", { jsonBody: request });
  }

  allocateAdapter(request: KriyaAdapterAllocationRequest): Promise<KriyaAdapterAllocationResult> {
    if (!request || request.schema_version !== 1 || !Array.isArray(request.targets) || request.targets.length < 1 || request.targets.length > 256) {
      throw new KriyaConfigurationError("Adapter allocation requires schema_version 1 and between 1 and 256 targets.");
    }
    const names = new Set<string>();
    for (const target of request.targets) {
      if (!target.name?.trim() || target.name.length > 128 || names.has(target.name.trim())) {
        throw new KriyaConfigurationError("Adapter target names must be unique and contain 1 to 128 characters.");
      }
      names.add(target.name.trim());
      for (const [field, value, maximum] of [["in_features", target.in_features, 1_000_000], ["out_features", target.out_features, 1_000_000], ["copies", target.copies ?? 1, 100_000]] as const) {
        if (!Number.isSafeInteger(value) || value < 1 || value > maximum) {
          throw new KriyaConfigurationError(`Adapter target ${field} must be an integer from 1 to ${maximum}.`);
        }
      }
    }
    const memory = request.remaining_memory_bytes;
    if (memory !== undefined && memory !== null && (!Number.isSafeInteger(memory) || memory < 0)) {
      throw new KriyaConfigurationError("remaining_memory_bytes must be a non-negative safe integer or null.");
    }
    return this.request("POST", "/api/intelligence/adapters/allocate", { jsonBody: request });
  }

  pairedScores(request: KriyaPairedScoresRequest): Promise<KriyaPairedScoresResult> {
    if (!request || request.schema_version !== 1 || !request.metric?.trim() || !/^[A-Za-z][A-Za-z0-9_.-]{0,63}$/.test(request.metric)) {
      throw new KriyaConfigurationError("Paired score comparison needs schema_version 1 and a valid metric name.");
    }
    if (!Array.isArray(request.baseline) || !Array.isArray(request.candidate) || request.baseline.length < 2 || request.baseline.length > 10_000 || request.baseline.length !== request.candidate.length) {
      throw new KriyaConfigurationError("Paired scores require matching baseline and candidate rows between 2 and 10000.");
    }
    const baselineIds = new Set<string>();
    const candidateIds = new Set<string>();
    for (const [label, rows, ids] of [["Baseline", request.baseline, baselineIds], ["Candidate", request.candidate, candidateIds]] as const) {
      for (const row of rows) {
        if (!row.row_id?.trim() || row.row_id.length > 256 || !Number.isFinite(row.score) || Math.abs(row.score) > 1_000_000 || ids.has(row.row_id)) {
          throw new KriyaConfigurationError(`${label} score rows require unique IDs and finite scores within ±1000000.`);
        }
        ids.add(row.row_id);
      }
    }
    if (baselineIds.size !== candidateIds.size || [...baselineIds].some((id) => !candidateIds.has(id))) {
      throw new KriyaConfigurationError("Baseline and candidate score rows must have identical row IDs.");
    }
    return this.request("POST", "/api/intelligence/evaluation/paired-scores", { jsonBody: request });
  }

  rankMeasuredTrials(request: KriyaRankMeasuredTrialsRequest): Promise<KriyaRankMeasuredTrialsResult> {
    if (!request || request.schema_version !== 1 || !Array.isArray(request.trials) || request.trials.length < 1 || request.trials.length > 64) {
      throw new KriyaConfigurationError("Measured trial ranking requires schema_version 1 and between 1 and 64 trials.");
    }
    for (const trial of request.trials) {
      const config = trial?.config;
      if (!config || Object.keys(config).length === 0 || Object.keys(config).length > 32 || Object.entries(config).some(([key, value]) => !key || key.length > 100 || (typeof value === "string" && value.length > 256) || (typeof value !== "string" && typeof value !== "boolean" && (typeof value !== "number" || !Number.isFinite(value) || (Number.isInteger(value) && !Number.isSafeInteger(value)))))) {
        throw new KriyaConfigurationError("Measured trial configurations need 1 to 32 fields with finite, JSON-safe scalar values.");
      }
      const metrics = trial.metrics;
      const supportedMetrics = new Set(["tokens_per_second", "peak_memory_gb", "quality_score"]);
      if (!metrics || Object.keys(metrics).length < 1 || Object.keys(metrics).length > 3 || Object.keys(metrics).some((key) => !supportedMetrics.has(key)) || Object.entries(metrics).some(([key, value]) => !Number.isFinite(value) || value < 0 || (key === "peak_memory_gb" && value === 0) || (key === "quality_score" && value > 1))) {
        throw new KriyaConfigurationError("Measured trial metrics must use supported names and finite values within their documented ranges.");
      }
    }
    const maxEvaluations = request.max_evaluations ?? 64;
    if (!Number.isSafeInteger(maxEvaluations) || maxEvaluations < request.trials.length || maxEvaluations > 64) {
      throw new KriyaConfigurationError("max_evaluations must be an integer from the number of trials through 64.");
    }
    return this.request("POST", "/api/intelligence/optimizer/rank-measured-trials", { jsonBody: { ...request, max_evaluations: maxEvaluations } });
  }

  startFineTuningJob(request: KriyaFineTuningStartRequest): Promise<KriyaFineTuningJob> {
    if (!request || typeof request !== "object") {
      throw new KriyaConfigurationError("Fine-tuning request must be an object.");
    }
    const allowedFields = new Set([
      "model_path", "dataset_path", "output_dir", "text_field", "max_steps", "sequence_length",
      "learning_rate", "learning_rate_policy", "learning_rate_factor", "learning_rate_patience",
      "minimum_learning_rate", "learning_rate_improvement_threshold", "lora_rank", "checkpoint_interval", "output_policy",
    ]);
    if (Object.keys(request).some((key) => !allowedFields.has(key))) {
      throw new KriyaConfigurationError("Fine-tuning request contains unsupported fields.");
    }
    for (const [field, value] of [["model_path", request.model_path], ["dataset_path", request.dataset_path], ["output_dir", request.output_dir]] as const) {
      if (typeof value !== "string" || !value.trim() || value.length > 4096) {
        throw new KriyaConfigurationError(`${field} must contain 1 to 4096 characters.`);
      }
    }
    if (request.text_field !== undefined && (typeof request.text_field !== "string" || !request.text_field.trim() || request.text_field.length > 64)) {
      throw new KriyaConfigurationError("text_field must contain 1 to 64 characters.");
    }
    const integerBounds = [
      ["max_steps", request.max_steps ?? 20, 1, 1000],
      ["sequence_length", request.sequence_length ?? 512, 32, 2048],
      ["lora_rank", request.lora_rank ?? 8, 1, 64],
      ["checkpoint_interval", request.checkpoint_interval ?? 0, 0, 1000],
      ["learning_rate_patience", request.learning_rate_patience ?? 2, 1, 100],
    ] as const;
    for (const [field, value, minimum, maximum] of integerBounds) {
      if (!Number.isSafeInteger(value) || value < minimum || value > maximum) {
        throw new KriyaConfigurationError(`${field} must be an integer between ${minimum} and ${maximum}.`);
      }
    }
    const learningRate = request.learning_rate ?? 0.0001;
    const factor = request.learning_rate_factor ?? 0.5;
    const minimumRate = request.minimum_learning_rate ?? 0.000001;
    const improvementThreshold = request.learning_rate_improvement_threshold ?? 0.001;
    const policy = request.learning_rate_policy ?? "constant";
    if (!Number.isFinite(learningRate) || learningRate < 0.000001 || learningRate > 0.01) {
      throw new KriyaConfigurationError("learning_rate must be finite and between 0.000001 and 0.01.");
    }
    if (policy !== "constant" && policy !== "loss_plateau") {
      throw new KriyaConfigurationError("learning_rate_policy must be constant or loss_plateau.");
    }
    if (!Number.isFinite(factor) || factor < 0.1 || factor > 0.9) {
      throw new KriyaConfigurationError("learning_rate_factor must be finite and between 0.1 and 0.9.");
    }
    if (!Number.isFinite(minimumRate) || minimumRate < 0.000001 || minimumRate > learningRate) {
      throw new KriyaConfigurationError("minimum_learning_rate must be at least 0.000001 and no greater than learning_rate.");
    }
    if (!Number.isFinite(improvementThreshold) || improvementThreshold < 0 || improvementThreshold > 0.5) {
      throw new KriyaConfigurationError("learning_rate_improvement_threshold must be finite and between 0 and 0.5.");
    }
    if (request.output_policy !== undefined && !["new", "empty", "resume"].includes(request.output_policy)) {
      throw new KriyaConfigurationError("output_policy must be new, empty or resume.");
    }
    if (request.output_policy === "resume" && (request.checkpoint_interval ?? 0) === 0) {
      throw new KriyaConfigurationError("Resume policy requires a non-zero checkpoint interval.");
    }
    return this.request("POST", "/api/fine-tuning/jobs", { jsonBody: request });
  }

  private validateAutonomousExperimentId(experimentId: string): void {
    if (typeof experimentId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(experimentId)) {
      throw new KriyaConfigurationError("Autonomous experiment ID must contain 1 to 64 safe identifier characters.");
    }
  }

  startAutonomousExperiment(request: KriyaAutonomousExperimentStartRequest): Promise<KriyaAutonomousExperimentResult> {
    if (!request || typeof request !== "object" || Array.isArray(request)) {
      throw new KriyaConfigurationError("Autonomous experiment request must be an object.");
    }
    const allowedFields = new Set([
      "model_path", "dataset_path", "output_dir", "objective", "time_budget_seconds",
      "memory_budget_bytes", "max_steps", "max_trials", "sequence_length", "text_field",
      "seed", "experiment_id",
    ]);
    if (Object.keys(request).some((key) => !allowedFields.has(key))) {
      throw new KriyaConfigurationError("Autonomous experiment request contains unsupported fields.");
    }
    for (const [field, value] of [["model_path", request.model_path], ["dataset_path", request.dataset_path], ["output_dir", request.output_dir]] as const) {
      if (value === undefined || value === null) {
        if (field === "output_dir") continue;
        throw new KriyaConfigurationError(`${field} must be a workspace-relative path.`);
      }
      if (
        typeof value !== "string" || !value || value.length > 4096
        || value.trim() !== value
        || value.startsWith("/") || value.startsWith("\\") || value.includes("\\")
        || value.startsWith("~") || /^[A-Za-z]:/.test(value)
        || Array.from(value).some((character) => {
          const code = character.codePointAt(0) ?? 0;
          return code < 32 || code === 127;
        })
        || value.split("/").some((part) => part === "" || part === "." || part === "..")
      ) {
        throw new KriyaConfigurationError(`${field} must be a safe workspace-relative path.`);
      }
    }
    const objective = request.objective ?? "accuracy";
    if (!["accuracy", "quality", "speed", "balanced"].includes(objective)) {
      throw new KriyaConfigurationError("objective must be accuracy, quality, speed or balanced.");
    }
    const integerBounds = [
      ["time_budget_seconds", request.time_budget_seconds ?? 3600, 15, 604800],
      ["max_steps", request.max_steps ?? 12, 1, 1000],
      ["max_trials", request.max_trials ?? 6, 2, 12],
      ["sequence_length", request.sequence_length ?? 128, 32, 2048],
      ["seed", request.seed ?? 1729, 0, 2 ** 31 - 1],
    ] as const;
    for (const [field, value, minimum, maximum] of integerBounds) {
      if (!Number.isSafeInteger(value) || value < minimum || value > maximum) {
        throw new KriyaConfigurationError(`${field} must be an integer between ${minimum} and ${maximum}.`);
      }
    }
    if (request.memory_budget_bytes !== undefined && request.memory_budget_bytes !== null && (
      !Number.isSafeInteger(request.memory_budget_bytes)
      || request.memory_budget_bytes < 256 * 1024 * 1024
      || request.memory_budget_bytes > Number.MAX_SAFE_INTEGER
    )) {
      throw new KriyaConfigurationError("memory_budget_bytes must be a safe integer of at least 256 MiB.");
    }
    const textField = request.text_field ?? "text";
    if (!/^[A-Za-z_][A-Za-z0-9_-]{0,63}$/.test(textField)) {
      throw new KriyaConfigurationError("text_field must be a valid JSON field name of at most 64 characters.");
    }
    if (request.experiment_id !== undefined) this.validateAutonomousExperimentId(request.experiment_id);
    return this.request("POST", "/api/autonomous-experiments", { jsonBody: request });
  }

  autonomousExperiment(experimentId: string): Promise<KriyaAutonomousExperimentResult> {
    this.validateAutonomousExperimentId(experimentId);
    return this.request("GET", `/api/autonomous-experiments/${encodeURIComponent(experimentId)}`);
  }

  cancelAutonomousExperiment(experimentId: string): Promise<KriyaAutonomousExperimentResult> {
    this.validateAutonomousExperimentId(experimentId);
    return this.request("POST", `/api/autonomous-experiments/${encodeURIComponent(experimentId)}/cancel`, { jsonBody: {} });
  }

  resumeAutonomousExperiment(experimentId: string): Promise<KriyaAutonomousExperimentResult> {
    this.validateAutonomousExperimentId(experimentId);
    return this.request("POST", `/api/autonomous-experiments/${encodeURIComponent(experimentId)}/resume`, { jsonBody: {} });
  }


  private validatePredictionJobId(jobId: string): void {
    if (!/^[0-9a-f]{32}$/.test(jobId)) {
      throw new KriyaConfigurationError("Prediction job ID must be 32 lowercase hexadecimal characters.");
    }
  }

  predictionJobs(limit = 20): Promise<KriyaPredictionJobPage> {
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 50) {
      throw new KriyaConfigurationError("Prediction job list limit must be between 1 and 50.");
    }
    return this.request("GET", "/api/prediction-jobs", { params: { limit } });
  }

  startPredictionJob(request: KriyaPredictionJobStartRequest): Promise<KriyaPredictionJobStartResult> {
    if (!request || typeof request !== "object") {
      throw new KriyaConfigurationError("Prediction job start request must be an object.");
    }
    const allowedFields = new Set([
      "model_path", "adapter_path", "dataset_path", "output_path",
      "prompt_field", "reference_field", "prediction_field",
      "max_new_tokens", "temperature", "seed", "device", "precision",
    ]);
    if (Object.keys(request).some((key) => !allowedFields.has(key))) {
      throw new KriyaConfigurationError("Prediction job start request contains unsupported fields.");
    }
    for (const [field, value, maximum] of [
      ["model_path", request.model_path, 4096],
      ["dataset_path", request.dataset_path, 512],
      ["output_path", request.output_path, 512],
    ] as const) {
      if (typeof value !== "string" || !value.trim() || value.length > maximum) {
        throw new KriyaConfigurationError(`${field} must contain 1 to ${maximum} characters.`);
      }
    }
    if (request.max_new_tokens !== undefined && (!Number.isSafeInteger(request.max_new_tokens) || request.max_new_tokens < 1 || request.max_new_tokens > 64)) {
      throw new KriyaConfigurationError("max_new_tokens must be an integer between 1 and 64.");
    }
    if (request.temperature !== undefined && (!Number.isFinite(request.temperature) || request.temperature < 0 || request.temperature > 2)) {
      throw new KriyaConfigurationError("temperature must be a finite number between 0 and 2.");
    }
    if (request.seed !== undefined && request.seed !== null && (!Number.isSafeInteger(request.seed) || request.seed < 0)) {
      throw new KriyaConfigurationError("seed must be a non-negative safe integer.");
    }
    if (request.adapter_path !== undefined && request.adapter_path !== null && (
      typeof request.adapter_path !== "string" || !request.adapter_path.trim() || request.adapter_path.length > 4096
    )) {
      throw new KriyaConfigurationError("adapter_path must contain 1 to 4096 characters when supplied.");
    }
    const fieldNames = [
      ["prompt_field", request.prompt_field ?? "prompt"],
      ["reference_field", request.reference_field ?? "reference"],
      ["prediction_field", request.prediction_field ?? "prediction"],
    ] as const;
    const fieldPattern = /^[A-Za-z_][A-Za-z0-9_.-]{0,159}$/;
    for (const [field, value] of fieldNames) {
      if (typeof value !== "string" || !fieldPattern.test(value)) {
        throw new KriyaConfigurationError(`${field} must be a valid JSON field name of at most 160 characters.`);
      }
    }
    if (new Set(fieldNames.map(([, value]) => value)).size !== fieldNames.length) {
      throw new KriyaConfigurationError("Prompt, reference, and prediction fields must be different.");
    }
    if (!request.dataset_path.startsWith("data/")) {
      throw new KriyaConfigurationError("Prediction input must be a workspace-relative path under data/.");
    }
    if (
      !request.output_path.startsWith("data/")
      || request.output_path.split("/").length !== 2
      || !request.output_path.toLowerCase().endsWith(".jsonl")
    ) {
      throw new KriyaConfigurationError("Prediction output must be a direct-child data/NAME.jsonl path.");
    }
    if (request.output_path === request.dataset_path) {
      throw new KriyaConfigurationError("Prediction output must differ from the source dataset.");
    }
    const devices = new Set(["auto", "cpu", "cuda", "rocm", "mps", "xpu"]);
    const precisions = new Set(["auto", "fp32", "fp16", "bf16"]);
    if (request.device !== undefined && (typeof request.device !== "string" || !devices.has(request.device))) {
      throw new KriyaConfigurationError("device is not a supported local prediction device.");
    }
    if (request.precision !== undefined && (typeof request.precision !== "string" || !precisions.has(request.precision))) {
      throw new KriyaConfigurationError("precision is not a supported local prediction precision.");
    }
    if (request.device === "mps" && request.precision === "bf16") {
      throw new KriyaConfigurationError("BF16 precision is not supported on Metal/MPS.");
    }
    return this.request("POST", "/api/prediction-jobs", { jsonBody: request });
  }

  predictionJob(jobId: string): Promise<KriyaPredictionJobStatusResult> {
    this.validatePredictionJobId(jobId);
    return this.request("GET", `/api/prediction-jobs/${encodeURIComponent(jobId)}`);
  }

  resumePredictionJob(jobId: string): Promise<KriyaPredictionJobResumeResult> {
    this.validatePredictionJobId(jobId);
    return this.request("POST", `/api/prediction-jobs/${encodeURIComponent(jobId)}/resume`);
  }

  cancelPredictionJob(jobId: string): Promise<KriyaPredictionJobCancelResult> {
    this.validatePredictionJobId(jobId);
    return this.request("POST", `/api/prediction-jobs/${encodeURIComponent(jobId)}/cancel`);
  }

  pluginManifests(): Promise<KriyaPluginManifestRegistry> {
    return this.request("GET", "/api/security/plugins");
  }

  workspaceDiagnostics(): Promise<Record<string, unknown>> {
    return this.request("GET", "/api/diagnostics/workspace");
  }

  roadmapAudit(): Promise<Record<string, unknown>> {
    return this.request("GET", "/api/diagnostics/roadmap");
  }

  runtimeTraces(options: { limit?: number; offset?: number; search?: string } = {}): Promise<Record<string, unknown>> {
    const limit = options.limit ?? 50;
    const offset = options.offset ?? 0;
    const search = options.search ?? "";
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 200) {
      throw new KriyaConfigurationError("Runtime trace limit must be between 1 and 200.");
    }
    if (!Number.isSafeInteger(offset) || offset < 0 || offset > 200) {
      throw new KriyaConfigurationError("Runtime trace offset must be between 0 and 200.");
    }
    if (typeof search !== "string" || search.length > 120) {
      throw new KriyaConfigurationError("Runtime trace search must contain at most 120 characters.");
    }
    return this.request("GET", "/api/diagnostics/runtime-traces", { params: { limit, offset, search } });
  }

  securityAudit(): Promise<Record<string, unknown>> {
    return this.request("GET", "/api/security/audit");
  }

  softwareBillOfMaterials(): Promise<Record<string, unknown>> {
    return this.request("GET", "/api/security/sbom");
  }

  close(): void {
    this.closed = true;
  }
}
