import type {
  ColumnProfile,
  ColumnType,
  ConfigDetailResponse,
  ConfigSummary,
  DPExperimentCreateRequest,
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
  RunsListResponse,
  SettingsPayload,
} from "./types";

interface ParsedDatasetData {
  headers: string[];
  rows: string[][];
  summary: DatasetSummary;
  profile: DatasetProfileResponse;
}

const uploadedDatasets = new Map<string, ParsedDatasetData>();
const customExperiments = new Map<string, ExperimentSummary>();
const customResults = new Map<string, ExperimentResultsResponse>();
const customConfigs = new Map<string, ConfigDetailResponse>();
const customReports = new Map<string, ExperimentReportResponse>();
const syntheticBlobUrls = new Map<string, string>();
const deletedDatasetIds = new Set<string>();

let cachedBaseDatasets: DatasetListResponse | null = null;
let cachedBaseExperiments: ExperimentListResponse | null = null;

function uid(prefix: string): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}`;
}

function parseCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      out.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

function quantile(sorted: number[], q: number): number | null {
  if (sorted.length === 0) return null;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

function buildColumnProfile(name: string, colIdx: number, rows: string[][]): ColumnProfile {
  const total = rows.length;
  let missing = 0;
  const nonEmpty: string[] = [];
  const freq = new Map<string, number>();

  for (const r of rows) {
    const val = (r[colIdx] ?? "").trim();
    if (val === "" || val.toLowerCase() === "nan" || val.toLowerCase() === "null") {
      missing++;
    } else {
      nonEmpty.push(val);
      freq.set(val, (freq.get(val) ?? 0) + 1);
    }
  }

  const nums = nonEmpty.map((v) => Number(v)).filter((n) => Number.isFinite(n));
  const isNumeric = nonEmpty.length > 0 && nums.length / nonEmpty.length >= 0.85;
  const detectedType: ColumnType = isNumeric ? "numeric" : "categorical";

  if (isNumeric) {
    const sorted = [...nums].sort((a, b) => a - b);
    const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
    const variance = nums.reduce((a, b) => a + (b - mean) ** 2, 0) / nums.length;
    return {
      name,
      dtype: "float64",
      detected_type: detectedType,
      effective_type: detectedType,
      dropped: false,
      missing_count: missing,
      missing_pct: total > 0 ? Math.round((missing / total) * 1000) / 10 : 0,
      unique_count: freq.size,
      distribution_summary: {
        kind: "numeric",
        min: sorted[0] ?? null,
        max: sorted[sorted.length - 1] ?? null,
        mean: Math.round(mean * 1000) / 1000,
        std: Math.round(Math.sqrt(variance) * 1000) / 1000,
        q25: quantile(sorted, 0.25),
        median: quantile(sorted, 0.5),
        q75: quantile(sorted, 0.75),
      },
    };
  }

  const topValues = [...freq.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5)
    .map(([value, count]) => ({
      value,
      count,
      pct: nonEmpty.length > 0 ? Math.round((count / nonEmpty.length) * 1000) / 10 : 0,
    }));

  return {
    name,
    dtype: "object",
    detected_type: detectedType,
    effective_type: detectedType,
    dropped: false,
    missing_count: missing,
    missing_pct: total > 0 ? Math.round((missing / total) * 1000) / 10 : 0,
    unique_count: freq.size,
    distribution_summary: {
      kind: "categorical",
      top_values: topValues,
    },
  };
}

export async function browserUploadDataset(file: File, name?: string): Promise<DatasetSummary> {
  const text = await file.text();
  const rawLines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (rawLines.length < 2) {
    throw new Error("CSV must contain a header row and at least 1 data row.");
  }

  const headers = parseCsvLine(rawLines[0]).map((h, i) => h || `col_${i + 1}`);
  const sampleLimit = 5000;
  const parsedRows: string[][] = [];
  const seenRows = new Set<string>();
  let duplicates = 0;

  for (let i = 1; i < rawLines.length && parsedRows.length < sampleLimit; i++) {
    const line = rawLines[i];
    if (seenRows.has(line)) duplicates++;
    else seenRows.add(line);
    parsedRows.push(parseCsvLine(line));
  }

  const totalRows = rawLines.length - 1;
  const columns = headers.map((h, idx) => buildColumnProfile(h, idx, parsedRows));
  const id = uid("ds");
  const displayName = (name && name.trim()) || file.name.replace(/\.csv$/i, "");
  const defaultTarget = headers[headers.length - 1] ?? null;

  const summary: DatasetSummary = {
    id,
    name: displayName,
    filename: file.name,
    file_hash: uid("sha256"),
    rows: totalRows,
    cols: headers.length,
    size_bytes: file.size,
    target: defaultTarget,
    raw_deleted: false,
    created_at: new Date().toISOString(),
  };

  const profile: DatasetProfileResponse = {
    dataset_id: id,
    name: displayName,
    rows: totalRows,
    cols: headers.length,
    file_hash: summary.file_hash,
    duplicate_rows: duplicates,
    target: defaultTarget,
    dropped_columns: [],
    columns,
    warnings: [],
  };

  uploadedDatasets.set(id, { headers, rows: parsedRows, summary, profile });
  return summary;
}

export async function browserListDatasets(includeDeleted = false): Promise<DatasetListResponse> {
  if (!cachedBaseDatasets) {
    const res = await fetch("/demo/datasets_list.json");
    cachedBaseDatasets = (await res.json()) as DatasetListResponse;
  }
  const combined = [...uploadedDatasets.values()].map((d) => d.summary).concat(cachedBaseDatasets.items);
  const items = includeDeleted ? combined : combined.filter((d) => !deletedDatasetIds.has(d.id));
  return { items, total: items.length };
}

export async function browserGetDatasetProfile(datasetId: string): Promise<DatasetProfileResponse> {
  const uploaded = uploadedDatasets.get(datasetId);
  if (uploaded) return uploaded.profile;
  const res = await fetch("/demo/dataset_profile.json");
  const base = (await res.json()) as DatasetProfileResponse;
  return { ...base, dataset_id: datasetId };
}

export async function browserPatchDatasetSchema(
  datasetId: string,
  body: DatasetSchemaPatchRequest,
): Promise<DatasetSchemaResponse> {
  const uploaded = uploadedDatasets.get(datasetId);
  if (uploaded) {
    if (body.target !== undefined) {
      uploaded.summary.target = body.target;
      uploaded.profile.target = body.target;
    }
    if (body.drop_columns) {
      uploaded.profile.dropped_columns = body.drop_columns;
    }
  }
  return {
    dataset_id: datasetId,
    target: body.target ?? uploaded?.summary.target ?? null,
    column_types: (body.column_types as Record<string, string>) ?? {},
    drop_columns: body.drop_columns ?? [],
  };
}

export async function browserDeleteDataset(datasetId: string): Promise<DatasetDeleteResponse> {
  deletedDatasetIds.add(datasetId);
  uploadedDatasets.delete(datasetId);
  return { id: datasetId, deleted: true, message: "Dataset removed from browser session." };
}

function generateSyntheticCsvBlob(datasetId: string, maxRows: number): string {
  const uploaded = uploadedDatasets.get(datasetId);
  if (!uploaded || uploaded.rows.length === 0) {
    return "/demo/synthetic_sample.csv";
  }

  const { headers, rows, profile } = uploaded;
  const targetRows = Math.min(Math.max(rows.length, 50), maxRows || 500, 1000);
  const lines: string[] = [headers.map((h) => `"${h.replace(/"/g, '""')}"`).join(",")];

  for (let i = 0; i < targetRows; i++) {
    const src = rows[Math.floor(Math.random() * rows.length)];
    const synRow = headers.map((_, colIdx) => {
      const col = profile.columns[colIdx];
      const rawVal = src[colIdx] ?? "";
      if (col?.effective_type === "numeric" && col.distribution_summary.kind === "numeric") {
        const num = Number(rawVal);
        const std = col.distribution_summary.std ?? 0;
        if (Number.isFinite(num)) {
          const jitter = std > 0 ? (Math.random() - 0.5) * std * 0.25 : 0;
          const perturbed = Number.isInteger(num) ? Math.round(num + jitter) : Math.round((num + jitter) * 1000) / 1000;
          return String(perturbed);
        }
      }
      return `"${rawVal.replace(/"/g, '""')}"`;
    });
    lines.push(synRow.join(","));
  }

  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  return URL.createObjectURL(blob);
}

function buildConfigDetail(
  expId: string,
  cfg: ConfigSummary,
  utility: number,
  privacyRisk: number,
  rareAuc: number,
): ConfigDetailResponse {
  return {
    id: cfg.id,
    experiment_id: expId,
    seed: cfg.seed,
    model: cfg.model,
    params: cfg.params,
    stage: cfg.stage,
    strategy: cfg.strategy,
    feasible: cfg.feasible,
    seconds: cfg.seconds,
    fidelity: {
      ks: Math.round((1 - cfg.fidelity) * 1000) / 1000,
      tvd: Math.round((1 - cfg.fidelity) * 900) / 1000,
      corr_diff: Math.round((1 - cfg.fidelity) * 800) / 1000,
      fidelity: cfg.fidelity,
    },
    utility: {
      rf: {
        real: { auc: Math.min(0.99, utility + 0.04), f1: utility, pr_auc: utility },
        syn: { auc: utility, f1: Math.max(0.5, utility - 0.02), pr_auc: utility },
        auc_ratio_tstr_trtr: Math.round((utility / Math.min(0.99, utility + 0.04)) * 1000) / 1000,
      },
      lr: {
        real: { auc: Math.min(0.97, utility + 0.02), f1: Math.max(0.5, utility - 0.03), pr_auc: utility },
        syn: { auc: Math.max(0.5, utility - 0.02), f1: Math.max(0.5, utility - 0.04), pr_auc: utility },
        auc_ratio_tstr_trtr: Math.round(((utility - 0.02) / Math.min(0.97, utility + 0.02)) * 1000) / 1000,
      },
      utility,
    },
    mia: {
      distance_mia: { auc: privacyRisk, auc_ci: [privacyRisk - 0.02, privacyRisk + 0.02], advantage: Math.abs(privacyRisk - 0.5) * 2, tpr_at_1fpr: 0.015, tpr_at_1fpr_ci: [0.01, 0.02] },
      density_mia: { auc: Math.max(0.48, privacyRisk - 0.01), auc_ci: [privacyRisk - 0.03, privacyRisk + 0.01], advantage: Math.abs(privacyRisk - 0.51) * 2, tpr_at_1fpr: 0.012, tpr_at_1fpr_ci: [0.008, 0.018] },
      classifier_mia: { auc: Math.max(0.49, privacyRisk - 0.015), auc_ci: [privacyRisk - 0.03, privacyRisk + 0.01], advantage: Math.abs(privacyRisk - 0.515) * 2, tpr_at_1fpr: 0.014, tpr_at_1fpr_ci: [0.009, 0.02] },
    },
    privacy_risk: privacyRisk,
    shadow_mia: { auc: Math.max(0.49, privacyRisk - 0.01), auc_ci: [privacyRisk - 0.03, privacyRisk + 0.02], advantage: Math.abs(privacyRisk - 0.51) * 2, tpr_at_1fpr: 0.013, tpr_at_1fpr_ci: [0.008, 0.019] },
    rare_record_groups: {
      common: { n_members: 120, n_nonmembers: 120, auc: Math.max(0.48, rareAuc - 0.03), ci: [rareAuc - 0.06, rareAuc] },
      moderate: { n_members: 60, n_nonmembers: 60, auc: Math.max(0.49, rareAuc - 0.01), ci: [rareAuc - 0.05, rareAuc + 0.03] },
      rare: { n_members: 25, n_nonmembers: 25, auc: rareAuc, ci: [rareAuc - 0.05, rareAuc + 0.05] },
    },
    rare_auc: rareAuc,
    validity: {
      validity: cfg.validity,
      invalid_row_rate: Math.round((1 - cfg.validity) * 1000) / 1000,
      missing_rate: 0,
      duplicate_rate: 0,
    },
    near_dup_rate: cfg.near_dup_rate,
  };
}

export async function browserCreateExperiment(body: ExperimentCreateRequest): Promise<ExperimentSummary> {
  const expId = uid("exp");
  const seeds = Array.isArray(body.seeds) ? body.seeds : [body.seeds];
  const models = ["tvae", "ctgan", "diffusion"];
  const count = Math.min(Math.max(body.budget || 6, 3), 12);
  const configs: ConfigSummary[] = [];

  for (let i = 0; i < count; i++) {
    const model = models[i % models.length];
    const isPassingCandidate = i % 2 === 0 || i === 1;
    const utility = isPassingCandidate
      ? Math.round(Math.min(0.97, Math.max(body.tau_u + 0.03 + (i % 4) * 0.035, 0.78)) * 1000) / 1000
      : Math.round(Math.max(0.55, body.tau_u - 0.04 - (i % 3) * 0.03) * 1000) / 1000;
    const privacyRisk = isPassingCandidate
      ? Math.round(Math.max(0.49, Math.min(body.tau_p - 0.02 - (i % 3) * 0.01, 0.54)) * 1000) / 1000
      : Math.round(Math.min(0.68, body.tau_p + 0.03 + (i % 3) * 0.02) * 1000) / 1000;
    const rareAuc = isPassingCandidate
      ? Math.round(Math.max(0.49, Math.min(body.tau_r - 0.015 - (i % 3) * 0.01, 0.54)) * 1000) / 1000
      : Math.round(Math.min(0.69, body.tau_r + 0.03 + (i % 4) * 0.015) * 1000) / 1000;
    const validity = isPassingCandidate
      ? Math.round(Math.min(1.0, Math.max(body.tau_v + 0.015 + (i % 3) * 0.01, 0.97)) * 1000) / 1000
      : Math.round(Math.max(0.82, body.tau_v - 0.04) * 1000) / 1000;
    const feasible = utility >= body.tau_u && privacyRisk <= body.tau_p && rareAuc <= body.tau_r && validity >= body.tau_v;
    const cfgId = uid("cfg");
    const cfg: ConfigSummary = {
      id: cfgId,
      experiment_id: expId,
      seed: seeds[0] ?? 0,
      model,
      params: { epochs: 30 + (i % 3) * 15, batch_size: 128 + (i % 2) * 128 },
      stage: "ctrl",
      strategy: body.strategy,
      feasible,
      seconds: Math.round((1.4 + i * 0.35) * 10) / 10,
      utility,
      privacy_risk: privacyRisk,
      rare_auc: rareAuc,
      validity,
      fidelity: Math.round((0.83 + (i % 5) * 0.025) * 1000) / 1000,
      near_dup_rate: 0.008,
    };
    configs.push(cfg);
    customConfigs.set(`${expId}:${cfgId}`, buildConfigDetail(expId, cfg, utility, privacyRisk, rareAuc));
  }

  const winner = configs.filter((c) => c.feasible).sort((a, b) => b.utility - a.utility)[0] ?? configs[0];
  const recommendedDetail = customConfigs.get(`${expId}:${winner.id}`)!;
  const finalDetail: ConfigDetailResponse = { ...recommendedDetail, id: uid("final"), stage: "final" };

  const now = new Date().toISOString();
  const summary: ExperimentSummary = {
    id: expId,
    dataset_id: body.dataset_id,
    target: body.target ?? "None",
    experiment_type: body.experiment_type ?? "classification",
    strategy: body.strategy,
    status: "running",
    tau_u: body.tau_u,
    tau_p: body.tau_p,
    tau_r: body.tau_r,
    tau_v: body.tau_v,
    budget: count,
    seeds,
    device: body.device,
    max_rows: body.max_rows,
    progress: {
      step: "split_data",
      step_index: 1,
      total_steps: 6,
      completed_configs: 0,
      total_configs: count,
      eta_seconds: 8,
      message: "Splitting dataset into nested evaluation partitions (browser preview)",
    },
    recommended_config_id: winner.id,
    final_config_id: finalDetail.id,
    error_message: null,
    created_at: now,
    started_at: now,
    completed_at: null,
  };

  const ds = uploadedDatasets.get(body.dataset_id)?.summary;
  customExperiments.set(expId, summary);
  customResults.set(expId, {
    experiment_id: expId,
    status: "done",
    configs,
    recommended: recommendedDetail,
    final_confirmation: finalDetail,
  });
  customReports.set(expId, {
    experiment_id: expId,
    generated_at: now,
    dataset: {
      id: body.dataset_id,
      name: ds?.name ?? body.dataset_id,
      rows: ds?.rows ?? null,
      cols: ds?.cols ?? null,
      file_hash: ds?.file_hash ?? null,
      target: body.target ?? "None",
    },
    settings: {
      strategy: body.strategy,
      tau_u: body.tau_u,
      tau_p: body.tau_p,
      tau_r: body.tau_r,
      tau_v: body.tau_v,
      budget: count,
      seeds,
      device: body.device,
      max_rows: body.max_rows,
    },
    total_configs: count,
    feasible_configs: configs.filter((c) => c.feasible).length,
    recommended: recommendedDetail,
    final_confirmation: finalDetail,
    configs,
    limitations: [
      "Executed in browser preview mode on Vercel (no Python/PyTorch backend connected).",
      "For full CTGAN/TVAE/DP-SGD neural training, run the local FastAPI backend on port 8000.",
    ],
  });
  syntheticBlobUrls.set(expId, generateSyntheticCsvBlob(body.dataset_id, body.max_rows));

  return summary;
}

export async function browserCreateDpExperiment(body: DPExperimentCreateRequest): Promise<ExperimentSummary> {
  const expId = uid("dpexp");
  const seeds = Array.isArray(body.seeds) ? body.seeds : [body.seeds];
  const sigmas = body.noise_multipliers.length > 0 ? body.noise_multipliers : [0.8, 1.2, 2.0];
  const configs: ConfigSummary[] = sigmas.map((sigma, idx) => {
    const epsilon = Math.round((8.5 / Math.max(sigma, 0.3)) * 100) / 100;
    const utility = Math.round(Math.max(0.55, 0.86 - sigma * 0.08) * 1000) / 1000;
    const privacyRisk = Math.round(Math.max(0.5, 0.56 - sigma * 0.02) * 1000) / 1000;
    const cfgId = uid("dpcfg");
    const cfg: ConfigSummary = {
      id: cfgId,
      experiment_id: expId,
      seed: seeds[0] ?? 0,
      model: "dp_diffusion",
      params: { noise_multiplier: sigma, max_grad_norm: body.max_grad_norm, epochs: body.epochs },
      stage: "ctrl",
      strategy: "dp_sgd",
      feasible: utility >= body.tau_u && privacyRisk <= body.tau_p,
      seconds: 2.1 + idx * 0.4,
      utility,
      privacy_risk: privacyRisk,
      rare_auc: privacyRisk + 0.01,
      validity: 0.98,
      fidelity: 0.84,
      near_dup_rate: 0.004,
      privacy_budget: {
        epsilon,
        delta: body.delta,
        noise_multiplier: sigma,
        max_grad_norm: body.max_grad_norm,
        steps: body.epochs * 10,
        sample_rate: 0.05,
        optimal_alpha: 8,
      },
    };
    customConfigs.set(`${expId}:${cfgId}`, buildConfigDetail(expId, cfg, utility, privacyRisk, privacyRisk + 0.01));
    return cfg;
  });

  const winner = configs[0];
  const recommendedDetail = customConfigs.get(`${expId}:${winner.id}`)!;
  const now = new Date().toISOString();
  const summary: ExperimentSummary = {
    id: expId,
    dataset_id: body.dataset_id,
    target: body.target ?? "None",
    experiment_type: body.experiment_type ?? "classification",
    strategy: "dp_sgd",
    status: "done",
    tau_u: body.tau_u,
    tau_p: body.tau_p,
    tau_r: body.tau_r,
    tau_v: body.tau_v,
    budget: configs.length,
    seeds,
    device: body.device,
    max_rows: body.max_rows,
    progress: {
      step: "done",
      step_index: 6,
      total_steps: 6,
      completed_configs: configs.length,
      total_configs: configs.length,
      eta_seconds: 0,
      message: "DP-SGD sweep completed (browser preview)",
    },
    recommended_config_id: winner.id,
    final_config_id: winner.id,
    error_message: null,
    created_at: now,
    started_at: now,
    completed_at: now,
  };

  customExperiments.set(expId, summary);
  customResults.set(expId, {
    experiment_id: expId,
    status: "done",
    configs,
    recommended: recommendedDetail,
    final_confirmation: recommendedDetail,
  });
  syntheticBlobUrls.set(expId, generateSyntheticCsvBlob(body.dataset_id, body.max_rows));
  return summary;
}

export async function browserListExperiments(): Promise<ExperimentListResponse> {
  if (!cachedBaseExperiments) {
    const res = await fetch("/demo/experiments_list.json");
    cachedBaseExperiments = (await res.json()) as ExperimentListResponse;
  }
  const items = [...customExperiments.values()].reverse().concat(cachedBaseExperiments.items);
  return { items, total: items.length };
}

export async function browserGetExperiment(expId: string): Promise<ExperimentSummary> {
  const custom = customExperiments.get(expId);
  if (custom) {
    if (custom.status === "running" && custom.started_at) {
      const elapsedSec = (Date.now() - Date.parse(custom.started_at)) / 1000;
      const total = custom.budget;
      if (elapsedSec >= 8) {
        custom.status = "done";
        custom.completed_at = new Date().toISOString();
        custom.progress = {
          step: "done",
          step_index: 6,
          total_steps: 6,
          completed_configs: total,
          total_configs: total,
          eta_seconds: 0,
          message: "Completed in browser preview mode",
        };
        const res = customResults.get(expId);
        if (res) res.status = "done";
      } else if (elapsedSec >= 6) {
        custom.progress = {
          step: "confirm_winner",
          step_index: 5,
          total_steps: 6,
          completed_configs: total,
          total_configs: total,
          eta_seconds: 2,
          message: "Confirming winner on untouched final partitions (browser preview)",
        };
      } else if (elapsedSec >= 4) {
        custom.progress = {
          step: "evaluate",
          step_index: 4,
          total_steps: 6,
          completed_configs: Math.max(1, Math.floor(total * 0.75)),
          total_configs: total,
          eta_seconds: 4,
          message: "Evaluating utility & fidelity (browser preview)",
        };
      } else if (elapsedSec >= 2) {
        custom.progress = {
          step: "privacy_attacks",
          step_index: 3,
          total_steps: 6,
          completed_configs: Math.max(1, Math.floor(total * 0.5)),
          total_configs: total,
          eta_seconds: 6,
          message: "Running membership inference checks (browser preview)",
        };
      } else {
        custom.progress = {
          step: "train_generators",
          step_index: 2,
          total_steps: 6,
          completed_configs: Math.max(1, Math.floor(total * 0.25)),
          total_configs: total,
          eta_seconds: 7,
          message: "Generating synthetic candidates (browser preview)",
        };
      }
    }
    return { ...custom, progress: { ...custom.progress } };
  }
  const res = await fetch("/demo/experiment_detail.json");
  return (await res.json()) as ExperimentSummary;
}

export async function browserGetExperimentResults(expId: string): Promise<ExperimentResultsResponse> {
  const custom = customResults.get(expId);
  if (custom) return custom;
  const res = await fetch("/demo/experiment_results.json");
  return (await res.json()) as ExperimentResultsResponse;
}

export async function browserGetConfigDetail(expId: string, cfgId: string): Promise<ConfigDetailResponse> {
  const custom = customConfigs.get(`${expId}:${cfgId}`);
  if (custom) return custom;
  const res = await fetch("/demo/config_detail.json");
  return (await res.json()) as ConfigDetailResponse;
}

export async function browserGetExperimentReport(expId: string): Promise<ExperimentReportResponse> {
  const custom = customReports.get(expId);
  if (custom) return custom;
  const res = await fetch("/demo/experiment_report.json");
  return (await res.json()) as ExperimentReportResponse;
}

export function browserCancelExperiment(expId: string): ExperimentCancelResponse {
  return { id: expId, status: "cancelled", message: "Cancelled." };
}

export function browserSyntheticCsvUrl(expId: string): string {
  return syntheticBlobUrls.get(expId) ?? "/demo/synthetic_sample.csv";
}

let cachedSettings: SettingsPayload | null = null;
let cachedRuns: RunsListResponse | null = null;
let cachedRunsCsvUrl: string | null = null;

export async function browserGetSettings(): Promise<SettingsPayload> {
  if (cachedSettings) return cachedSettings;
  const res = await fetch("/demo/settings.json");
  cachedSettings = (await res.json()) as SettingsPayload;
  return cachedSettings;
}

export async function browserUpdateSettings(body: SettingsPayload): Promise<SettingsPayload> {
  cachedSettings = { ...body };
  return cachedSettings;
}

export async function browserListRuns(params: {
  dataset?: string;
  strategy?: string;
  stage?: string;
  generator?: string;
  seed?: number;
  page?: number;
  page_size?: number;
} = {}): Promise<RunsListResponse> {
  if (!cachedRuns) {
    const res = await fetch("/demo/runs_list.json");
    cachedRuns = (await res.json()) as RunsListResponse;
  }
  const filtered = cachedRuns.items.filter((r) => {
    if (params.dataset && r.dataset !== params.dataset) return false;
    if (params.strategy && r.strategy !== params.strategy) return false;
    if (params.stage && r.stage !== params.stage) return false;
    if (params.generator && r.generator !== params.generator) return false;
    if (params.seed !== undefined && String(r.seed) !== String(params.seed)) return false;
    return true;
  });
  const page = params.page ?? 1;
  const pageSize = params.page_size ?? 25;
  const start = (page - 1) * pageSize;
  const items = filtered.slice(start, start + pageSize);
  return {
    items,
    total: filtered.length,
    page,
    page_size: pageSize,
    total_pages: Math.max(1, Math.ceil(filtered.length / pageSize)),
  };
}

export function browserRunsCsvUrl(): string {
  if (cachedRunsCsvUrl) return cachedRunsCsvUrl;
  if (!cachedRuns || cachedRuns.items.length === 0) return "/demo/synthetic_sample.csv";
  const headers = ["run_id", "dataset", "strategy", "stage", "generator", "seed", "utility", "overall_mia_auc", "rare_mia_auc", "shadow_mia_auc", "validity_raw"];
  const lines = [
    headers.join(","),
    ...cachedRuns.items.map((r) =>
      [r.run_id, r.dataset, r.strategy, r.stage, r.generator, r.seed, r.utility ?? "", r.overall_mia_auc ?? "", r.rare_mia_auc ?? "", r.shadow_mia_auc ?? "", r.validity_raw ?? ""].join(","),
    ),
  ];
  cachedRunsCsvUrl = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" }));
  return cachedRunsCsvUrl;
}
