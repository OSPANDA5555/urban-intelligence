import { z } from "zod";
import {
  ApiErrorBodySchema,
  HealthResponseSchema,
  ModelsResponseSchema,
  ReadyResponseSchema,
  ReplayResponseSchema,
  SensorsResponseSchema,
  type HealthResponse,
  type ModelsResponse,
  type ReplayResponse,
  type SensorsResponse,
} from "../api/schemas";

export class ApiClientError extends Error {
  status: number;
  code: string;
  requestId?: string;

  constructor(status: number, code: string, message: string, requestId?: string) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

function resolveBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  if (!configured || typeof configured !== "string") {
    return "";
  }
  const trimmed = configured.trim().replace(/\/+$/, "");
  if (trimmed === "") return "";
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new Error("Unsupported protocol");
    }
    return trimmed;
  } catch {
    // Use relative Vite proxy if invalid env URL is supplied.
    return "";
  }
}

// In dev, relative URLs go through Vite's proxy (zero CORS issues).
const BASE_URL = import.meta.env.DEV ? "" : resolveBaseUrl();
const DEFAULT_TIMEOUT_MS = 10_000;

async function fetchJson<T>(
  path: string,
  schema: z.ZodType<T>,
  options?: { signal?: AbortSignal; timeoutMs?: number }
): Promise<T> {
  const controller = new AbortController();
  const timeout = setTimeout(
    () => controller.abort(),
    options?.timeoutMs ?? DEFAULT_TIMEOUT_MS
  );
  const externalSignal = options?.signal;
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", () => controller.abort(), { once: true });
    }
  }

  try {
    const res = await fetch(`${BASE_URL}${path}`, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: controller.signal,
    });

    const text = await res.text();
    let raw: unknown = null;
    try {
      raw = text ? JSON.parse(text) : null;
    } catch {
      throw new ApiClientError(
        res.status,
        "invalid_json",
        `Backend returned non-JSON response (HTTP ${res.status}).`
      );
    }

    if (!res.ok) {
      const parsedErr = ApiErrorBodySchema.safeParse(raw);
      if (parsedErr.success) {
        throw new ApiClientError(
          res.status,
          parsedErr.data.code,
          parsedErr.data.message,
          parsedErr.data.request_id
        );
      }
      throw new ApiClientError(
        res.status,
        `http_${res.status}`,
        `Request failed with HTTP ${res.status}.`
      );
    }

    const validated = schema.safeParse(raw);
    if (!validated.success) {
      throw new ApiClientError(
        res.status,
        "schema_mismatch",
        `Response schema mismatch: ${validated.error.issues[0]?.message ?? "invalid shape"}.`
      );
    }
    return validated.data;
  } finally {
    clearTimeout(timeout);
  }
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return fetchJson("/health", HealthResponseSchema, { signal });
}

export async function fetchReady(signal?: AbortSignal): Promise<{ ready: boolean; horizons: number[] }> {
  try {
    const data = await fetchJson("/ready", ReadyResponseSchema, { signal });
    return { ready: data.status === "ready", horizons: data.available_horizons };
  } catch (err) {
    if (err instanceof ApiClientError && err.status === 503) {
      return { ready: false, horizons: [] };
    }
    throw err;
  }
}

export async function fetchSensors(signal?: AbortSignal): Promise<SensorsResponse> {
  return fetchJson("/api/v1/sensors", SensorsResponseSchema, { signal });
}

export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse> {
  return fetchJson("/api/v1/models", ModelsResponseSchema, { signal });
}

export async function fetchReplay(
  sensorId: string,
  valIndex: number,
  signal?: AbortSignal
): Promise<ReplayResponse> {
  const params = new URLSearchParams({
    sensor_id: sensorId,
    val_index: String(valIndex),
  });
  return fetchJson(`/api/v1/replay?${params.toString()}`, ReplayResponseSchema, { signal });
}

import {
  TrafficAnomaliesResponseSchema,
  TrafficCongestionResponseSchema,
  TrafficLatestResponseSchema,
  TrafficPatternsResponseSchema,
  TrafficStatusSchema,
  TrafficVerificationResponseSchema,
  type TrafficCongestionResponse,
  type TrafficPatternsResponse,
  type TrafficStatus,
  type TrafficVerificationResponse,
} from "../api/trafficSchemas";

export async function fetchTrafficStatus(signal?: AbortSignal): Promise<TrafficStatus> {
  return fetchJson("/api/v1/traffic/status", TrafficStatusSchema, { signal });
}

export async function fetchTrafficLatest(signal?: AbortSignal) {
  return fetchJson("/api/v1/traffic/latest?limit=250", TrafficLatestResponseSchema, { signal });
}

export async function fetchTrafficCongestion(signal?: AbortSignal): Promise<TrafficCongestionResponse> {
  return fetchJson("/api/v1/traffic/congestion", TrafficCongestionResponseSchema, { signal });
}

export async function fetchTrafficVerification(signal?: AbortSignal): Promise<TrafficVerificationResponse> {
  return fetchJson("/api/v1/traffic/verification", TrafficVerificationResponseSchema, { signal });
}

export async function fetchTrafficAnomalies(signal?: AbortSignal) {
  return fetchJson("/api/v1/traffic/anomalies?limit=200", TrafficAnomaliesResponseSchema, { signal });
}

export async function fetchTrafficPatterns(signal?: AbortSignal): Promise<TrafficPatternsResponse> {
  return fetchJson("/api/v1/traffic/patterns", TrafficPatternsResponseSchema, { signal });
}
