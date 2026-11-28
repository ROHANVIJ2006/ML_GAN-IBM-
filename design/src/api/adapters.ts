import type {
  ColumnProfile,
  ConfigSummary,
  ControllerComparisonResponse,
  DatasetSummary,
  ExperimentSummary,
  RunRecord,
} from "./types";

export interface UiOverviewSummary {
  totalExperiments: number;
  completedCount: number;
  runningCount: number;
  failedCount: number;
  datasetsCount: number;
  recentExperiments: Array<{
    id: string;
    datasetName: string;
    createdLabel: string;
    statusLabel: string;
    statusClass: string;
  }>;
}

export interface UiConfigTableRow {
  id: string;
  model: string;
  paramsLabel: string;
  utility: string;
  fidelity: string;
  privacyRisk: string;
  rareAuc: string;
  validityPct: string;
  nearDupPct: string;
  feasibleLabel: "Yes" | "No";
  failedOn: string;
}

export interface UiScatterPoint {
  id: string;
  x: number; // privacy_risk
  y: number; // utility
  feasible: boolean;
  label: string;
  paramsLabel: string;
  fidelity: number;
}

export function formatParams(params: Record<string, unknown>): string {
  const entries = Object.entries(params || {});
  if (entries.length === 0) return "default";
  return entries.map(([k, v]) => `${k}=${String(v)}`).join(" · ");
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function computeFailedReasons(
  cfg: ConfigSummary,
  limits: { tau_u: number; tau_p: number; tau_r: number; tau_v: number },
): string {
  const reasons: string[] = [];
  if (cfg.utility < limits.tau_u) reasons.push(`Utility < ${limits.tau_u.toFixed(2)}`);
  if (cfg.privacy_risk > limits.tau_p) reasons.push(`MIA AUC > ${limits.tau_p.toFixed(2)}`);
  if (cfg.rare_auc > limits.tau_r) reasons.push(`Rare AUC > ${limits.tau_r.toFixed(2)}`);
  if (cfg.validity < limits.tau_v) reasons.push(`Validity < ${(limits.tau_v * 100).toFixed(0)}%`);
  return reasons.length > 0 ? reasons.join(", ") : "—";
}

export function adaptOverview(
  experiments: ExperimentSummary[],
  datasets: DatasetSummary[],
): UiOverviewSummary {
  const dsMap = new Map(datasets.map((d) => [d.id, d.filename]));
  const completedCount = experiments.filter((e) => e.status === "done").length;
  const runningCount = experiments.filter((e) =>
    ["queued", "running", "cancelling"].includes(e.status),
  ).length;
  const failedCount = experiments.filter((e) => e.status === "error").length;

  return {
    totalExperiments: experiments.length,
    completedCount,
    runningCount,
    failedCount,
    datasetsCount: datasets.length,
    recentExperiments: experiments.slice(0, 5).map((e) => ({
      id: e.id,
      datasetName: dsMap.get(e.dataset_id) || e.dataset_id,
      createdLabel: new Date(e.created_at).toLocaleString(),
      statusLabel: e.status.charAt(0).toUpperCase() + e.status.slice(1),
      statusClass: e.status === "done" ? "done" : e.status === "error" ? "failed" : "running",
    })),
  };
}

export function adaptConfigRows(
  configs: ConfigSummary[],
  limits: { tau_u: number; tau_p: number; tau_r: number; tau_v: number },
): UiConfigTableRow[] {
  return configs.map((c) => ({
    id: c.id,
    model: c.model.toUpperCase(),
    paramsLabel: formatParams(c.params),
    utility: c.utility.toFixed(3),
    fidelity: c.fidelity.toFixed(3),
    privacyRisk: c.privacy_risk.toFixed(3),
    rareAuc: c.rare_auc.toFixed(3),
    validityPct: `${(c.validity * 100).toFixed(1)}%`,
    nearDupPct: `${(c.near_dup_rate * 100).toFixed(2)}%`,
    feasibleLabel: c.feasible ? "Yes" : "No",
    failedOn: c.feasible ? "—" : computeFailedReasons(c, limits),
  }));
}

export function adaptScatterPoints(configs: ConfigSummary[]): UiScatterPoint[] {
  return configs
    .filter((c) => c.stage === "ctrl")
    .map((c) => ({
      id: c.id,
      x: c.privacy_risk,
      y: c.utility,
      feasible: c.feasible,
      label: c.model.toUpperCase(),
      paramsLabel: formatParams(c.params),
      fidelity: c.fidelity,
    }));
}

export function adaptColumnDistributionText(col: ColumnProfile): string {
  const s = col.distribution_summary;
  if (s.kind === "numeric") {
    if (s.min === null || s.max === null) return "all missing";
    return `${s.min.toFixed(1)} .. ${s.max.toFixed(1)} (med ${s.median?.toFixed(1) ?? "—"})`;
  }
  return s.top_values
    .slice(0, 3)
    .map((t) => `${t.value} (${t.pct}%)`)
    .join(", ");
}

export function adaptControllerRows(data: ControllerComparisonResponse) {
  const order = ["fixed", "random", "tpe_penalty", "adaptive"];
  const labels: Record<string, string> = {
    fixed: "Fixed",
    random: "Random search",
    tpe_penalty: "Standard Optuna (penalty)",
    adaptive: "Adaptive (ours)",
  };
  return Object.entries(data.summary)
    .sort(([a], [b]) => (order.indexOf(a) === -1 ? 99 : order.indexOf(a)) - (order.indexOf(b) === -1 ? 99 : order.indexOf(b)))
    .map(([key, stats]) => ({
      key,
      label: labels[key] || key,
      foundRatePct: `${Math.round(stats.found_rate * 100)}%`,
      finalFeasiblePct: `${Math.round(stats.final_feasible_rate * 100)}%`,
      meanUtility:
        stats.mean_final_utility_when_feasible !== null
          ? stats.mean_final_utility_when_feasible.toFixed(3)
          : "—",
      nSeeds: stats.n_seeds,
      foundRateRaw: Math.round(stats.found_rate * 100),
      utilityRaw: Math.round((stats.mean_final_utility_when_feasible ?? 0) * 100),
    }));
}

export function adaptHistoryRow(r: RunRecord): string[] {
  return [
    r.run_id,
    r.dataset,
    r.generator,
    r.strategy,
    String(r.seed),
    r.utility !== null ? r.utility.toFixed(3) : "—",
    r.overall_mia_auc !== null ? r.overall_mia_auc.toFixed(3) : "—",
    r.rare_mia_auc !== null ? r.rare_mia_auc.toFixed(3) : "—",
    r.validity_raw !== null ? `${(r.validity_raw * 100).toFixed(1)}%` : "—",
    r.seconds !== null ? r.seconds.toFixed(1) : "—",
  ];
}
