export type Strategy = "grid" | "adaptive" | "random" | "tpe_penalty" | "fixed";
export type ExperimentType = "classification" | "regression" | "unsupervised";
export type DeviceOption = "cpu" | "cuda" | "auto";
export type ColumnType = "numeric" | "categorical";

export interface HealthResponse {
  status: string;
  version: string;
  db_ok: boolean;
  mock_mode: boolean;
  cuda_available: boolean;
  active_experiments: number;
}

export interface ProgressSchema {
  step:
    | "queued"
    | "split_data"
    | "train_generators"
    | "privacy_attacks"
    | "evaluate"
    | "confirm_winner"
    | "done"
    | "cancelled"
    | "error";
  step_index: number;
  total_steps: number;
  completed_configs: number;
  total_configs: number;
  eta_seconds: number | null;
  message: string;
}

export interface DatasetSummary {
  id: string;
  name: string;
  filename: string;
  file_hash: string;
  rows: number;
  cols: number;
  size_bytes: number;
  target: string | null;
  raw_deleted: boolean;
  created_at: string;
}

export interface DatasetListResponse {
  items: DatasetSummary[];
  total: number;
}

export interface NumericDistributionSummary {
  kind: "numeric";
  min: number | null;
  max: number | null;
  mean: number | null;
  std: number | null;
  q25: number | null;
  median: number | null;
  q75: number | null;
}

export interface CategoricalTopValue {
  value: string;
  count: number;
  pct: number;
}

export interface CategoricalDistributionSummary {
  kind: "categorical";
  top_values: CategoricalTopValue[];
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  detected_type: ColumnType;
  effective_type: ColumnType;
  dropped: boolean;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  distribution_summary: NumericDistributionSummary | CategoricalDistributionSummary;
}

export interface ProfileWarning {
  code: string;
  column: string | null;
  severity: "info" | "warning";
  message: string;
}

export interface DatasetProfileResponse {
  dataset_id: string;
  name: string;
  rows: number;
  cols: number;
  file_hash: string;
  duplicate_rows: number;
  target: string | null;
  dropped_columns: string[];
  columns: ColumnProfile[];
  warnings: ProfileWarning[];
}

export interface DatasetSchemaPatchRequest {
  column_types?: Record<string, ColumnType>;
  drop_columns?: string[];
  target?: string | null;
}

export interface DatasetSchemaResponse {
  dataset_id: string;
  target: string | null;
  column_types: Record<string, string>;
  drop_columns: string[];
}

export interface DatasetDeleteResponse {
  id: string;
  deleted: boolean;
  message: string;
}

export interface ExperimentCreateRequest {
  dataset_id: string;
  target?: string | null;
  experiment_type?: ExperimentType;
  strategy: Strategy;
  tau_u: number;
  tau_p: number;
  tau_r: number;
  tau_v: number;
  budget: number;
  seeds: number | number[];
  device: DeviceOption;
  max_rows: number;
}

export interface ExperimentSummary {
  id: string;
  dataset_id: string;
  target: string;
  experiment_type?: ExperimentType | string;
  strategy: string;
  status: "queued" | "running" | "cancelling" | "done" | "cancelled" | "error" | string;
  tau_u: number;
  tau_p: number;
  tau_r: number;
  tau_v: number;
  budget: number;
  seeds: number[];
  device: string;
  max_rows: number;
  progress: ProgressSchema;
  recommended_config_id: string | null;
  final_config_id: string | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface ExperimentListResponse {
  items: ExperimentSummary[];
  total: number;
}

export interface ExperimentCancelResponse {
  id: string;
  status: string;
  message: string;
}

export interface DPExperimentCreateRequest {
  dataset_id: string;
  target?: string | null;
  experiment_type?: ExperimentType;
  noise_multipliers: number[];
  max_grad_norm: number;
  delta: number;
  epochs: number;
  batch_size: number;
  hidden: number;
  tau_u: number;
  tau_p: number;
  tau_r: number;
  tau_v: number;
  seeds: number | number[];
  device: DeviceOption;
  max_rows: number;
}

export interface PrivacyBudget {
  epsilon: number;
  delta: number;
  noise_multiplier: number;
  max_grad_norm?: number;
  steps: number;
  sample_rate: number;
  optimal_alpha: number;
}

export interface ConfigSummary {
  id: string;
  experiment_id: string;
  seed: number;
  model: string;
  params: Record<string, unknown>;
  stage: string;
  strategy: string;
  feasible: boolean;
  seconds: number;
  utility: number;
  privacy_risk: number;
  rare_auc: number;
  validity: number;
  fidelity: number;
  near_dup_rate: number;
  privacy_budget?: PrivacyBudget | null;
}

export interface MiaMetric {
  auc: number;
  auc_ci: [number, number] | null;
  advantage: number;
  tpr_at_1fpr: number;
  tpr_at_1fpr_ci: [number, number] | null;
}

export interface ClassifierSplitMetrics {
  auc: number;
  f1: number;
  recall?: number;
  pr_auc: number;
}

export interface DownstreamUtilityEntry {
  real: ClassifierSplitMetrics;
  syn: ClassifierSplitMetrics;
  auc_ratio_tstr_trtr: number;
}

export interface RareGroupMetrics {
  n_members: number;
  n_nonmembers: number;
  auc: number | null;
  ci: [number, number] | null;
}

export interface ConfigDetailResponse {
  id: string;
  experiment_id: string;
  seed: number;
  model: string;
  params: Record<string, unknown>;
  stage: string;
  strategy: string;
  feasible: boolean;
  seconds: number;
  fidelity: {
    ks: number;
    tvd: number;
    corr_diff: number;
    fidelity: number;
  };
  utility: {
    rf: DownstreamUtilityEntry;
    lr: DownstreamUtilityEntry;
    utility: number;
  };
  mia: {
    distance_mia: MiaMetric;
    density_mia: MiaMetric;
    classifier_mia: MiaMetric;
  };
  privacy_risk: number;
  shadow_mia: MiaMetric | null;
  rare_record_groups: {
    common: RareGroupMetrics;
    moderate: RareGroupMetrics;
    rare: RareGroupMetrics;
  };
  rare_auc: number;
  validity: Record<string, number>;
  near_dup_rate: number;
}

export interface ExperimentResultsResponse {
  experiment_id: string;
  status: string;
  configs: ConfigSummary[];
  recommended: ConfigDetailResponse | null;
  final_confirmation: ConfigDetailResponse | null;
}

export interface ExperimentReportResponse {
  experiment_id: string;
  generated_at: string;
  dataset: {
    id: string;
    name: string;
    rows: number | null;
    cols: number | null;
    file_hash: string | null;
    target: string;
  };
  settings: {
    strategy: string;
    tau_u: number;
    tau_p: number;
    tau_r: number;
    tau_v: number;
    budget: number;
    seeds: number[];
    device: string;
    max_rows: number;
  };
  total_configs: number;
  feasible_configs: number;
  recommended: ConfigDetailResponse | null;
  final_confirmation: ConfigDetailResponse | null;
  configs: ConfigSummary[];
  limitations: string[];
}

export interface RunRecord {
  run_id: string;
  dataset: string;
  strategy: string;
  stage: string;
  generator: string;
  seed: number | string;
  params: Record<string, unknown>;
  utility: number | null;
  overall_mia_auc: number | null;
  rare_mia_auc: number | null;
  shadow_mia_auc: number | null;
  validity_raw: number | null;
  near_dup_rate: number | null;
  fidelity: number | null;
  seconds: number | null;
  privacy_budget: number | null;
}

export interface RunsListResponse {
  items: RunRecord[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface CompareRequest {
  ids: string[];
}

export interface CompareResponse {
  items: Array<Record<string, unknown> & { id: string }>;
  winners: Record<string, string[]>;
  directions: Record<string, "higher" | "lower">;
}

export interface AttackValidationPoint {
  noise: number;
  auc: number;
  ci: [number, number];
  null95: number;
  detected: boolean;
}

export interface AttackValidationResponse {
  attack_validation: AttackValidationPoint[];
}

export interface ControllerSummaryStats {
  found_rate: number;
  final_feasible_rate: number;
  mean_final_utility_when_feasible: number | null;
  n_seeds: number;
}

export interface ControllerComparisonResponse {
  summary: Record<string, ControllerSummaryStats>;
  rows: Array<Record<string, unknown>>;
}

export interface MethodologyResponse {
  models: Array<{ id: string; name: string; description: string }>;
  threat_model: {
    adversary_knowledge: string;
    encoder_rule: string;
    attacks: Array<{ name: string; description: string }>;
  };
  partitions: Array<{ name: string; fraction: number; role: string }>;
  metrics: Record<string, string>;
  limitations: string[];
}

export interface SettingsPayload {
  tau_u: number;
  tau_p: number;
  tau_r: number;
  tau_v: number;
  seeds: number[];
  budget: number;
  device: DeviceOption;
}
