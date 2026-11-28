import type {
  AttackValidationResponse,
  CompareRequest,
  CompareResponse,
  ConfigDetailResponse,
  ControllerComparisonResponse,
  DatasetDeleteResponse,
  DatasetListResponse,
  DatasetProfileResponse,
  DatasetSchemaPatchRequest,
  DatasetSchemaResponse,
  DatasetSummary,
  ExperimentCancelResponse,
  ExperimentCreateRequest,
  ExperimentListResponse,
  ExperimentReportResponse,
  ExperimentResultsResponse,
  ExperimentSummary,
  HealthResponse,
  MethodologyResponse,
  RunsListResponse,
  SettingsPayload,
} from "./types";

const DEFAULT_BASE_URL = "http://localhost:8000";
const DEFAULT_TIMEOUT_MS = 30_000;

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly isNotImplemented: boolean;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.isNotImplemented = status === 501;
  }
}

export function getApiBaseUrl(): string {
  const configured = import.meta.env?.VITE_API_BASE_URL as string | undefined;
  return (configured && configured.trim().length > 0 ? configured : DEFAULT_BASE_URL).replace(/\/+$/, "");
}

export function buildApiUrl(path: string): string {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${getApiBaseUrl()}${normalized}`;
}

interface RequestOptions extends Omit<RequestInit, "body"> {
  body?: unknown;
  timeoutMs?: number;
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const text = await response.text();
    if (!text) return `Request failed with HTTP ${response.status}`;
    try {
      const parsed = JSON.parse(text) as { detail?: unknown; message?: unknown; error?: unknown };
      if (typeof parsed.detail === "string") return parsed.detail;
      if (typeof parsed.message === "string") return parsed.message;
      if (typeof parsed.error === "string") return parsed.error;
      if (parsed.detail !== undefined) return JSON.stringify(parsed.detail);
    } catch {
      return text;
    }
    return text;
  } catch {
    return `Request failed with HTTP ${response.status}`;
  }
}

export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { body, timeoutMs = DEFAULT_TIMEOUT_MS, headers, ...rest } = options;
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  const isFormData = typeof FormData !== "undefined" && body instanceof FormData;
  const finalHeaders = new Headers(headers);
  if (!isFormData && body !== undefined && !finalHeaders.has("Content-Type")) {
    finalHeaders.set("Content-Type", "application/json");
  }

  try {
    const response = await fetch(buildApiUrl(path), {
      ...rest,
      headers: finalHeaders,
      body: isFormData ? (body as FormData) : body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });

    if (!response.ok) {
      const detail = await parseErrorDetail(response);
      throw new ApiError(response.status, detail);
    }

    if (response.status === 204) {
      return undefined as T;
    }
    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(408, `Request timed out after ${Math.round(timeoutMs / 1000)}s`);
    }
    const msg = err instanceof Error ? err.message : "Network request failed";
    throw new ApiError(0, msg);
  } finally {
    window.clearTimeout(timer);
  }
}

export const apiClient = {
  health: () => apiRequest<HealthResponse>("/api/health"),

  // Datasets
  uploadDataset: (file: File, name?: string) => {
    const form = new FormData();
    form.append("file", file);
    if (name && name.trim()) form.append("name", name.trim());
    return apiRequest<DatasetSummary>("/api/datasets", {
      method: "POST",
      body: form,
      timeoutMs: 300_000,
    });
  },
  listDatasets: (includeDeleted = false) =>
    apiRequest<DatasetListResponse>(`/api/datasets?include_deleted=${includeDeleted}`),
  getDatasetProfile: (datasetId: string) =>
    apiRequest<DatasetProfileResponse>(`/api/datasets/${encodeURIComponent(datasetId)}/profile`),
  patchDatasetSchema: (datasetId: string, body: DatasetSchemaPatchRequest) =>
    apiRequest<DatasetSchemaResponse>(`/api/datasets/${encodeURIComponent(datasetId)}/schema`, {
      method: "PATCH",
      body,
    }),
  deleteDataset: (datasetId: string) =>
    apiRequest<DatasetDeleteResponse>(`/api/datasets/${encodeURIComponent(datasetId)}`, {
      method: "DELETE",
    }),

  // Experiments
  createExperiment: (body: ExperimentCreateRequest) =>
    apiRequest<ExperimentSummary>("/api/experiments", { method: "POST", body }),
  createDpExperiment: (body: import("./types").DPExperimentCreateRequest) =>
    apiRequest<ExperimentSummary>("/api/dp-experiments", { method: "POST", body }),
  listExperiments: () => apiRequest<ExperimentListResponse>("/api/experiments"),
  getExperiment: (expId: string) =>
    apiRequest<ExperimentSummary>(`/api/experiments/${encodeURIComponent(expId)}`),
  cancelExperiment: (expId: string) =>
    apiRequest<ExperimentCancelResponse>(`/api/experiments/${encodeURIComponent(expId)}/cancel`, {
      method: "POST",
    }),
  getExperimentResults: (expId: string) =>
    apiRequest<ExperimentResultsResponse>(`/api/experiments/${encodeURIComponent(expId)}/results`),
  getConfigDetail: (expId: string, configId: string) =>
    apiRequest<ConfigDetailResponse>(
      `/api/experiments/${encodeURIComponent(expId)}/configs/${encodeURIComponent(configId)}`,
    ),
  getExperimentReport: (expId: string) =>
    apiRequest<ExperimentReportResponse>(`/api/experiments/${encodeURIComponent(expId)}/report.json`),
  syntheticCsvUrl: (expId: string) => buildApiUrl(`/api/experiments/${encodeURIComponent(expId)}/synthetic.csv`),
  reportPdfUrl: (expId: string) => buildApiUrl(`/api/experiments/${encodeURIComponent(expId)}/report.pdf`),

  // Runs, Comparison, Validation & Reference
  listRuns: (params: {
    dataset?: string;
    strategy?: string;
    stage?: string;
    generator?: string;
    seed?: number;
    page?: number;
    page_size?: number;
  } = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiRequest<RunsListResponse>(`/api/runs${suffix}`);
  },
  runsCsvUrl: () => buildApiUrl("/api/runs.csv"),
  compareRuns: (body: CompareRequest) =>
    apiRequest<CompareResponse>("/api/compare", { method: "POST", body }),
  getAttackValidation: () => apiRequest<AttackValidationResponse>("/api/attack-validation"),
  getControllerComparison: () => apiRequest<ControllerComparisonResponse>("/api/controller-comparison"),
  getMethodology: () => apiRequest<MethodologyResponse>("/api/methodology"),
  getSettings: () => apiRequest<SettingsPayload>("/api/settings"),
  updateSettings: (body: SettingsPayload) =>
    apiRequest<SettingsPayload>("/api/settings", { method: "PUT", body }),

  // Phase 2/3 501 check helper
  checkDpExperiments: () => apiRequest<unknown>("/api/dp-experiments", { method: "POST" }),
};
