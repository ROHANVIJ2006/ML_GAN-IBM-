import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, apiClient } from "./client";
import type {
  AttackValidationResponse,
  CompareResponse,
  ConfigDetailResponse,
  ControllerComparisonResponse,
  DatasetListResponse,
  DatasetProfileResponse,
  ExperimentListResponse,
  ExperimentResultsResponse,
  ExperimentSummary,
  MethodologyResponse,
  RunsListResponse,
  SettingsPayload,
} from "./types";

export type AsyncStatus = "idle" | "loading" | "success" | "empty" | "error" | "not_implemented";

export interface AsyncState<T> {
  data: T | null;
  status: AsyncStatus;
  loading: boolean;
  error: ApiError | null;
  refetch: () => Promise<void>;
}

function useAsyncQuery<T>(
  fetcher: () => Promise<T>,
  deps: unknown[],
  options: { enabled?: boolean; isEmpty?: (data: T) => boolean } = {},
): AsyncState<T> {
  const { enabled = true, isEmpty } = options;
  const [data, setData] = useState<T | null>(null);
  const [status, setStatus] = useState<AsyncStatus>(enabled ? "loading" : "idle");
  const [error, setError] = useState<ApiError | null>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const execute = useCallback(async () => {
    if (!enabled) {
      setStatus("idle");
      return;
    }
    setStatus((prev) => (prev === "success" ? "success" : "loading"));
    setError(null);
    try {
      const result = await fetcher();
      if (!mounted.current) return;
      setData(result);
      setStatus(isEmpty && isEmpty(result) ? "empty" : "success");
    } catch (err) {
      if (!mounted.current) return;
      const apiErr = err instanceof ApiError ? err : new ApiError(0, String(err));
      setError(apiErr);
      setStatus(apiErr.isNotImplemented ? "not_implemented" : "error");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled, ...deps]);

  useEffect(() => {
    void execute();
  }, [execute]);

  return {
    data,
    status,
    loading: status === "loading",
    error,
    refetch: execute,
  };
}

export function useDatasets(includeDeleted = false) {
  return useAsyncQuery<DatasetListResponse>(
    () => apiClient.listDatasets(includeDeleted),
    [includeDeleted],
    { isEmpty: (d) => d.items.length === 0 },
  );
}

export function useDatasetProfile(datasetId: string | null) {
  return useAsyncQuery<DatasetProfileResponse>(
    () => apiClient.getDatasetProfile(datasetId!),
    [datasetId],
    { enabled: Boolean(datasetId) },
  );
}

export function useExperiments() {
  return useAsyncQuery<ExperimentListResponse>(
    () => apiClient.listExperiments(),
    [],
    { isEmpty: (d) => d.items.length === 0 },
  );
}

export function useExperiment(expId: string | null, pollIntervalMs = 3000) {
  const state = useAsyncQuery<ExperimentSummary>(
    () => apiClient.getExperiment(expId!),
    [expId],
    { enabled: Boolean(expId) },
  );

  useEffect(() => {
    if (!expId || !state.data) return;
    const isActive = ["queued", "running", "cancelling"].includes(state.data.status);
    if (!isActive) return;

    const timer = window.setInterval(() => {
      void state.refetch();
    }, pollIntervalMs);
    return () => window.clearInterval(timer);
  }, [expId, state.data?.status, pollIntervalMs, state.refetch]);

  return state;
}

export function useResults(expId: string | null) {
  return useAsyncQuery<ExperimentResultsResponse>(
    () => apiClient.getExperimentResults(expId!),
    [expId],
    { enabled: Boolean(expId), isEmpty: (r) => r.configs.length === 0 },
  );
}

export function useConfigDetail(expId: string | null, configId: string | null) {
  return useAsyncQuery<ConfigDetailResponse>(
    () => apiClient.getConfigDetail(expId!, configId!),
    [expId, configId],
    { enabled: Boolean(expId && configId) },
  );
}

export function useRuns(filters: {
  dataset?: string;
  strategy?: string;
  stage?: string;
  generator?: string;
  seed?: number;
  page?: number;
  page_size?: number;
} = {}) {
  return useAsyncQuery<RunsListResponse>(
    () => apiClient.listRuns(filters),
    [
      filters.dataset,
      filters.strategy,
      filters.stage,
      filters.generator,
      filters.seed,
      filters.page,
      filters.page_size,
    ],
    { isEmpty: (r) => r.items.length === 0 },
  );
}

export function useCompare(ids: string[]) {
  const key = ids.join(",");
  return useAsyncQuery<CompareResponse>(
    () => apiClient.compareRuns({ ids }),
    [key],
    { enabled: ids.length >= 2 && ids.length <= 3 },
  );
}

export function useAttackValidation() {
  return useAsyncQuery<AttackValidationResponse>(
    () => apiClient.getAttackValidation(),
    [],
    { isEmpty: (d) => d.attack_validation.length === 0 },
  );
}

export function useControllerComparison() {
  return useAsyncQuery<ControllerComparisonResponse>(
    () => apiClient.getControllerComparison(),
    [],
    { isEmpty: (d) => Object.keys(d.summary).length === 0 },
  );
}

export function useMethodology() {
  return useAsyncQuery<MethodologyResponse>(() => apiClient.getMethodology(), []);
}

export function useSettings() {
  return useAsyncQuery<SettingsPayload>(() => apiClient.getSettings(), []);
}
