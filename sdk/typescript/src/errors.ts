/** Structured errors returned by the KRIYA HTTP API. */
export class KriyaError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = new.target.name;
  }
}

export class KriyaConfigurationError extends KriyaError {}

export class KriyaNetworkError extends KriyaError {
  readonly requestId: string | null;

  constructor(message: string, requestId: string | null = null, options?: ErrorOptions) {
    super(message, options);
    this.requestId = requestId;
  }
}

export interface KriyaErrorDetails {
  code?: string;
  message?: string;
  details?: unknown;
}

export interface KriyaErrorEnvelope {
  request_id?: string;
  error?: KriyaErrorDetails;
  detail?: string;
}

export class KriyaAPIError extends KriyaError {
  readonly statusCode: number;
  readonly code: string | null;
  readonly requestId: string | null;
  readonly details: unknown;

  constructor(
    message: string,
    statusCode: number,
    code: string | null,
    requestId: string | null,
    details: unknown,
  ) {
    super(message);
    this.statusCode = statusCode;
    this.code = code;
    this.requestId = requestId;
    this.details = details;
  }
}
