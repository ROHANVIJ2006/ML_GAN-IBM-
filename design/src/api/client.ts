import {
  browserCancelExperiment,
  browserCompareRuns,
  browserCreateDpExperiment,
  browserCreateExperiment,
  browserDeleteDataset,
  browserGetConfigDetail,
  browserGetDatasetProfile,
  browserGetExperiment,
  browserGetExperimentReport,
  browserGetExperimentResults,
  browserGetSettings,
  browserListDatasets,
  browserListExperiments,
  browserListRuns,
  browserPatchDatasetSchema,
  browserRunsCsvUrl,
  browserSyntheticCsvUrl,
  browserUpdateSettings,
  browserUploadDataset,
} from "./browserDemo";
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

let staticDemoActive = false;

export function isHostedWithoutBackend(): boolean {
  if (import.meta.env?.VITE_DEMO_MODE === "true") return true;
  if (typeof window === "undefined") return false;
  const host = window.location.hostname;
  const isLocal = host === "localhost" || host === "127.0.0.1";
  const configured = import.meta.env?.VITE_API_BASE_URL as string | undefined;
  return !isLocal && (!configured || configured.trim().length === 0);
}

function getStaticDemoPath(path: string, method = "GET"): string | null {
  const clean = path.split("?")[0];
  if (method === "POST" && clean === "/api/compare") return "/demo/compare.json";
  if (method !== "GET") return null;
  if (clean === "/api/health") return "/demo/health.json";
  if (clean === "/api/datasets") return "/demo/datasets_list.json";
  if (/^\/api\/datasets\/[^/]+\/profile$/.test(clean)) return "/demo/dataset_profile.json";
  if (clean === "/api/experiments") return "/demo/experiments_list.json";
  if (/^\/api\/experiments\/[^/]+$/.test(clean)) return "/demo/experiment_detail.json";
  if (/^\/api\/experiments\/[^/]+\/results$/.test(clean)) return "/demo/experiment_results.json";
  if (/^\/api\/experiments\/[^/]+\/configs\/[^/]+$/.test(clean)) return "/demo/config_detail.json";
  if (/^\/api\/experiments\/[^/]+\/report\.json$/.test(clean)) return "/demo/experiment_report.json";
  if (clean === "/api/runs") return "/demo/runs_list.json";
  if (clean === "/api/attack-validation") return "/demo/attack_validation.json";
  if (clean === "/api/controller-comparison") return "/demo/controller_comparison.json";
  if (clean === "/api/methodology") return "/demo/methodology.json";
  if (clean === "/api/settings") return "/demo/settings.json";
  return null;
}

async function fetchStaticDemo<T>(path: string, method = "GET"): Promise<T> {
  const demoPath = getStaticDemoPath(path, method);
  if (!demoPath) {
    throw new ApiError(
      503,
      "Static demo mode (no backend connected): viewing pre-computed results. Run the local Python backend to upload new CSVs or train models.",
    );
  }
  const res = await fetch(demoPath);
  if (!res.ok) {
    throw new ApiError(res.status, `Failed to load static demo data (${demoPath})`);
  }
  return (await res.json()) as T;
}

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
  const method = (rest.method ?? "GET").toUpperCase();

  if (staticDemoActive || isHostedWithoutBackend()) {
    staticDemoActive = true;
    return fetchStaticDemo<T>(path, method);
  }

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
    if (typeof window !== "undefined" && !["localhost", "127.0.0.1"].includes(window.location.hostname)) {
      staticDemoActive = true;
      return fetchStaticDemo<T>(path, method);
    }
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
    if (staticDemoActive || isHostedWithoutBackend()) {
      staticDemoActive = true;
      return browserUploadDataset(file, name);
    }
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
    staticDemoActive || isHostedWithoutBackend()
      ? browserListDatasets(includeDeleted)
      : apiRequest<DatasetListResponse>(`/api/datasets?include_deleted=${includeDeleted}`),
  getDatasetProfile: (datasetId: string) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserGetDatasetProfile(datasetId)
      : apiRequest<DatasetProfileResponse>(`/api/datasets/${encodeURIComponent(datasetId)}/profile`),
  patchDatasetSchema: (datasetId: string, body: DatasetSchemaPatchRequest) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserPatchDatasetSchema(datasetId, body)
      : apiRequest<DatasetSchemaResponse>(`/api/datasets/${encodeURIComponent(datasetId)}/schema`, {
          method: "PATCH",
          body,
        }),
  deleteDataset: (datasetId: string) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserDeleteDataset(datasetId)
      : apiRequest<DatasetDeleteResponse>(`/api/datasets/${encodeURIComponent(datasetId)}`, {
          method: "DELETE",
        }),

  // Experiments
  createExperiment: (body: ExperimentCreateRequest) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserCreateExperiment(body)
      : apiRequest<ExperimentSummary>("/api/experiments", { method: "POST", body }),
  createDpExperiment: (body: import("./types").DPExperimentCreateRequest) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserCreateDpExperiment(body)
      : apiRequest<ExperimentSummary>("/api/dp-experiments", { method: "POST", body }),
  listExperiments: () =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserListExperiments()
      : apiRequest<ExperimentListResponse>("/api/experiments"),
  getExperiment: (expId: string) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserGetExperiment(expId)
      : apiRequest<ExperimentSummary>(`/api/experiments/${encodeURIComponent(expId)}`),
  cancelExperiment: (expId: string) =>
    staticDemoActive || isHostedWithoutBackend()
      ? Promise.resolve(browserCancelExperiment(expId))
      : apiRequest<ExperimentCancelResponse>(`/api/experiments/${encodeURIComponent(expId)}/cancel`, {
          method: "POST",
        }),
  getExperimentResults: (expId: string) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserGetExperimentResults(expId)
      : apiRequest<ExperimentResultsResponse>(`/api/experiments/${encodeURIComponent(expId)}/results`),
  getConfigDetail: (expId: string, configId: string) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserGetConfigDetail(expId, configId)
      : apiRequest<ConfigDetailResponse>(
          `/api/experiments/${encodeURIComponent(expId)}/configs/${encodeURIComponent(configId)}`,
        ),
  getExperimentReport: (expId: string) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserGetExperimentReport(expId)
      : apiRequest<ExperimentReportResponse>(`/api/experiments/${encodeURIComponent(expId)}/report.json`),
  syntheticCsvUrl: (expId: string) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserSyntheticCsvUrl(expId)
      : buildApiUrl(`/api/experiments/${encodeURIComponent(expId)}/synthetic.csv`),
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
    if (staticDemoActive || isHostedWithoutBackend()) {
      return browserListRuns(params);
    }
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiRequest<RunsListResponse>(`/api/runs${suffix}`);
  },
  runsCsvUrl: () =>
    staticDemoActive || isHostedWithoutBackend() ? browserRunsCsvUrl() : buildApiUrl("/api/runs.csv"),
  compareRuns: (body: CompareRequest) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserCompareRuns(body)
      : apiRequest<CompareResponse>("/api/compare", { method: "POST", body }),
  getAttackValidation: () => apiRequest<AttackValidationResponse>("/api/attack-validation"),
  getControllerComparison: () => apiRequest<ControllerComparisonResponse>("/api/controller-comparison"),
  getMethodology: () => apiRequest<MethodologyResponse>("/api/methodology"),
  getSettings: () =>
    staticDemoActive || isHostedWithoutBackend() ? browserGetSettings() : apiRequest<SettingsPayload>("/api/settings"),
  updateSettings: (body: SettingsPayload) =>
    staticDemoActive || isHostedWithoutBackend()
      ? browserUpdateSettings(body)
      : apiRequest<SettingsPayload>("/api/settings", { method: "PUT", body }),

  // Phase 2/3 501 check helper
  checkDpExperiments: () => apiRequest<unknown>("/api/dp-experiments", { method: "POST" }),
};
