import { useEffect, useMemo, useState, type ReactNode } from "react";
import {
  adaptColumnDistributionText,
  adaptConfigRows,
  adaptControllerRows,
  adaptHistoryRow,
  adaptOverview,
  adaptScatterPoints,
  formatBytes,
  formatParams,
} from "./api/adapters";
import { ApiError, apiClient, isHostedWithoutBackend } from "./api/client";
import {
  useAttackValidation,
  useCompare,
  useConfigDetail,
  useControllerComparison,
  useDatasetProfile,
  useDatasets,
  useExperiment,
  useExperiments,
  useMethodology,
  useResults,
  useRuns,
  useSettings,
} from "./api/hooks";
import type { ColumnType, DeviceOption, ExperimentReportResponse, ExperimentType, Strategy } from "./api/types";
import { AsyncStateView } from "./components/AsyncState";

type Route =
  | "overview"
  | "new-experiment"
  | "run-progress"
  | "experiments"
  | "configuration"
  | "datasets"
  | "compare-runs"
  | "attack-validation"
  | "controllers"
  | "history"
  | "reports"
  | "methodology"
  | "dp-lab";

type Navigate = (route: Route) => void;
type Theme = "light" | "dark" | "system";

const navItems: [string, string, Route][] = [
  ["01", "Overview", "overview"],
  ["02", "New experiment", "new-experiment"],
  ["03", "Datasets", "datasets"],
  ["04", "Experiments", "experiments"],
  ["05", "Compare runs", "compare-runs"],
  ["06", "Attack validation", "attack-validation"],
  ["07", "Controller comparison", "controllers"],
  ["08", "History", "history"],
  ["09", "Reports", "reports"],
  ["10", "Methodology", "methodology"],
  ["11", "DP lab", "dp-lab"],
];

const titles: Record<Route, [string, string]> = {
  overview: [
    "Your privacy workspace",
    "Generate responsibly. Measure what your synthetic data reveals.",
  ],
  "new-experiment": [
    "New experiment",
    "Configure a utility–privacy search, with limits you control.",
  ],
  "run-progress": [
    "Run progress",
    "Evaluating utility and privacy independently. Every configuration leaves a trace.",
  ],
  experiments: ["Results", "The highest-utility configuration that meets every limit."],
  configuration: ["Results", "The highest-utility configuration that meets every limit."],
  datasets: ["Dataset profile", "Review inferred types and potential identifiers before training."],
  "compare-runs": ["Compare runs", "Compare evidence on the same dataset and evaluation split."],
  "attack-validation": [
    "Attack validation",
    "Test whether your attacks detect deliberate memorization.",
  ],
  controllers: [
    "Controller comparison",
    "Compare search strategies under the same evaluation budget.",
  ],
  history: ["Experiment history", "Reproducible evidence, from the first seed to the final test."],
  reports: ["Report preview", "A transparent record of your experiment, ready for review."],
  methodology: [
    "Methodology & threat model",
    "Understand the assumptions behind every privacy measurement.",
  ],
  "dp-lab": [
    "Differential privacy lab",
    "Explore formal (ε, δ) privacy budgets with DP-SGD and RDP accounting.",
  ],
};

function Button({
  children,
  onClick,
  secondary,
  disabled,
  title,
}: {
  children: ReactNode;
  onClick?: () => void;
  secondary?: boolean;
  disabled?: boolean;
  title?: string;
}) {
  return (
    <button
      className={secondary ? "app-button secondary" : "app-button"}
      disabled={disabled}
      onClick={onClick}
      style={disabled ? { opacity: 0.5, cursor: "not-allowed" } : undefined}
      title={title}
      type="button"
    >
      {children}
    </button>
  );
}

function PageTitle({ route }: { route: Route }) {
  const [title, subtitle] = titles[route];
  return (
    <div className="page-heading">
      <h1>{title}</h1>
      <p>{subtitle}</p>
    </div>
  );
}

function Panel({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={`panel content-panel ${className}`}>{children}</section>;
}

function Notice({
  children,
  tone = "purple",
}: {
  children: ReactNode;
  tone?: "purple" | "yellow" | "green";
}) {
  return <div className={`notice notice-${tone}`}>{children}</div>;
}

function SimpleTable({
  headers,
  rows,
  selected,
  onRow,
  onHeaderClick,
}: {
  headers: string[];
  rows: ReactNode[][];
  selected?: number;
  onRow?: (index: number) => void;
  onHeaderClick?: (index: number) => void;
}) {
  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead>
          <tr>
            {headers.map((header, i) => (
              <th
                key={header}
                onClick={() => onHeaderClick?.(i)}
                style={onHeaderClick ? { cursor: "pointer" } : undefined}
              >
                {header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr
              className={selected === index ? "selected-row" : onRow ? "clickable-row" : ""}
              key={index}
              onClick={() => onRow?.(index)}
            >
              {row.map((cell, cellIndex) => (
                <td key={cellIndex}>{cell}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Sidebar({
  active,
  open,
  navigate,
  close,
}: {
  active: Route;
  open: boolean;
  navigate: Navigate;
  close: () => void;
}) {
  const activeRoute =
    active === "configuration" || active === "run-progress" ? "experiments" : active;
  return (
    <>
      {open && (
        <button aria-label="Close navigation" className="sidebar-backdrop" onClick={close} />
      )}
      <aside className={`sidebar ${open ? "sidebar-open" : ""}`}>
        <button className="brand brand-button" onClick={() => navigate("overview")}>
          <strong>PrivSynth</strong>
          <span>PRIVATE DATA. REAL INSIGHT.</span>
        </button>
        <div className="workspace-switcher">
          <span>WORKSPACE</span>
          <strong>Local workspace</strong>
        </div>
        <p className="nav-label">WORKSPACE</p>
        <nav aria-label="Workspace">
          {navItems.map(([number, label, route]) => (
            <button
              className={`nav-item ${route === activeRoute ? "nav-item-active" : ""}`}
              key={route}
              onClick={() => {
                navigate(route);
                close();
              }}
            >
              <span>{number}</span>
              <strong>{label}</strong>
            </button>
          ))}
        </nav>
        <div className="sidebar-footer">
          <strong>Runs locally</strong>
          <span>Data stays on your machine</span>
          <p>
            Privacy is a measurement,
            <br />
            not a promise.
          </p>
        </div>
      </aside>
    </>
  );
}

function Home({
  navigate,
  onSelectExperiment,
}: {
  navigate: Navigate;
  onSelectExperiment: (expId: string, status: string) => void;
}) {
  const exps = useExperiments();
  const datasets = useDatasets();
  const runs = useRuns({ page: 1, page_size: 100 });

  const overview = useMemo(
    () => adaptOverview(exps.data?.items ?? [], datasets.data?.items ?? []),
    [exps.data, datasets.data],
  );

  const bestUtility = useMemo(() => {
    const utils = (runs.data?.items ?? [])
      .map((r) => r.utility)
      .filter((v): v is number => v !== null);
    return utils.length ? Math.max(...utils).toFixed(3) : "—";
  }, [runs.data]);

  const lowestAuc = useMemo(() => {
    const aucs = (runs.data?.items ?? [])
      .map((r) => r.overall_mia_auc)
      .filter((v): v is number => v !== null);
    return aucs.length ? Math.min(...aucs).toFixed(3) : "—";
  }, [runs.data]);

  const metrics = [
    [
      "Experiments run",
      String(overview.totalExperiments),
      `${overview.completedCount} completed · ${overview.runningCount} running · ${overview.failedCount} failed`,
    ],
    ["Best utility (runs)", bestUtility, "Across logged runs.csv"],
    ["Lowest attack AUC", lowestAuc, "Across logged runs.csv"],
    ["Datasets uploaded", String(overview.datasetsCount), "Stored in data/raw/"],
  ];

  return (
    <>
      <PageTitle route="overview" />
      <div className="metrics-grid">
        {metrics.map(([label, value, detail]) => (
          <article className="metric-card" key={label}>
            <p>{label}</p>
            <strong>{value}</strong>
            <span>{detail}</span>
          </article>
        ))}
      </div>
      <div className="dashboard-grid">
        <Panel className="recent-panel">
          <div className="panel-heading">
            <h2>Recent experiments</h2>
            <button onClick={() => navigate("history")}>View all history&nbsp;&nbsp;→</button>
          </div>
          <AsyncStateView
            emptyMessage="Start a new experiment to see live progress and results here."
            emptyTitle="No experiments yet"
            error={exps.error}
            onRetry={() => void exps.refetch()}
            status={exps.status}
          >
            <div className="experiment-list">
              {overview.recentExperiments.map((exp) => (
                <button
                  className="experiment-row"
                  key={exp.id}
                  onClick={() => onSelectExperiment(exp.id, exp.statusLabel.toLowerCase())}
                >
                  <strong className="experiment-id">{exp.id}</strong>
                  <span className="experiment-info">
                    <strong>{exp.datasetName}</strong>
                    <small>{exp.createdLabel}</small>
                  </span>
                  <span className={`status-chip status-${exp.statusClass}`}>{exp.statusLabel}</span>
                </button>
              ))}
            </div>
          </AsyncStateView>
        </Panel>
        <section className="callout">
          <h2>
            Your next dataset.
            <br />
            Your next discovery.
          </h2>
          <p>Find the useful signal without overlooking the privacy risk.</p>
          <Button onClick={() => navigate("new-experiment")}>Start new experiment</Button>
          <p className="callout-steps">
            Upload your CSV. Set your limits.
            <br />
            Keep the evidence.
          </p>
          <small>Designed for reproducible empirical evaluation.</small>
        </section>
      </div>
      <Panel className="workflow-panel">
        <h2>From real data to measurable evidence</h2>
        <div className="workflow-grid">
          {[
            [
              "01",
              "Upload",
              "Profile your columns, check identifiers and choose a prediction target.",
            ],
            [
              "02",
              "Generate and Attack",
              "Search generators and stress-test them with independent privacy attacks.",
            ],
            [
              "03",
              "Review",
              "Confirm the winner on untouched data, then export data and evidence.",
            ],
          ].map(([number, title, copy]) => (
            <article className="workflow-step" key={number}>
              <strong className="step-number">{number}</strong>
              <div>
                <h3>{title}</h3>
                <p>{copy}</p>
              </div>
            </article>
          ))}
        </div>
      </Panel>
      <p className="page-note">Privacy is an ongoing evaluation, not a one-time checkbox.</p>
    </>
  );
}

function RangeSlider({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (next: number) => void;
}) {
  const pct = Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100));
  return (
    <div className="range-field">
      <span>{label} &nbsp; ⓘ</span>
      <output>{value.toFixed(2)}</output>
      <div className="range-track" style={{ position: "relative" }}>
        <i style={{ width: `${pct}%` }} />
        <img alt="" src="/assets/ed1bb.svg" style={{ left: `calc(${pct}% - 8px)` }} />
        <input
          aria-label={label}
          max={max}
          min={min}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          step={step}
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            opacity: 0,
            cursor: "pointer",
            margin: 0,
          }}
          type="range"
          value={value}
        />
      </div>
      <small>
        <span>{min.toFixed(2)}</span>
        <span>{max.toFixed(2)}</span>
      </small>
    </div>
  );
}

function NewExperiment({
  selectedDatasetId,
  onSelectDataset,
  onExperimentStarted,
}: {
  selectedDatasetId: string | null;
  onSelectDataset: (id: string) => void;
  onExperimentStarted: (expId: string) => void;
}) {
  const datasets = useDatasets();
  const activeDsId = selectedDatasetId || datasets.data?.items[0]?.id || null;
  const profile = useDatasetProfile(activeDsId);
  const settings = useSettings();

  const [experimentType, setExperimentType] = useState<ExperimentType>("classification");
  const [target, setTarget] = useState("");
  const [tauU, setTauU] = useState(0.9);
  const [tauP, setTauP] = useState(0.55);
  const [tauR, setTauR] = useState(0.6);
  const [tauV, setTauV] = useState(0.7);
  const [strategy, setStrategy] = useState<Strategy>("adaptive");
  const [budget, setBudget] = useState(12);
  const [seedsText, setSeedsText] = useState("0");
  const [device, setDevice] = useState<DeviceOption>("auto");
  const [maxRows, setMaxRows] = useState(10000);

  const [uploading, setUploading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (settings.data) {
      setTauU(settings.data.tau_u);
      setTauP(settings.data.tau_p);
      setTauR(settings.data.tau_r);
      setTauV(settings.data.tau_v);
      setBudget(settings.data.budget);
      setSeedsText(settings.data.seeds.join(", "));
      setDevice(settings.data.device);
    }
  }, [settings.data]);

  useEffect(() => {
    if (!profile.data) return;
    if (profile.data.target) {
      setTarget(profile.data.target);
    } else if (profile.data.columns.length > 0 && !profile.data.columns.some((c) => c.name === target)) {
      const lastCol = profile.data.columns[profile.data.columns.length - 1];
      setTarget(lastCol.name);
    }
  }, [profile.data]);

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    setUploading(true);
    setUploadError(null);
    setErrorMsg(null);
    try {
      const uploaded = await apiClient.uploadDataset(file);
      onSelectDataset(uploaded.id);
      await datasets.refetch();
    } catch (err) {
      setUploadError(err instanceof ApiError ? err.detail : String(err));
    } finally {
      setUploading(false);
    }
  };

  const handleRun = async () => {
    if (!activeDsId || (experimentType !== "unsupervised" && !target)) return;
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const parsedSeeds = seedsText
        .split(",")
        .map((s) => parseInt(s.trim(), 10))
        .filter((n) => !Number.isNaN(n));
      const exp = await apiClient.createExperiment({
        dataset_id: activeDsId,
        target: experimentType === "unsupervised" ? null : target,
        experiment_type: experimentType,
        strategy,
        tau_u: tauU,
        tau_p: tauP,
        tau_r: tauR,
        tau_v: tauV,
        budget,
        seeds: parsedSeeds.length > 0 ? parsedSeeds : [0],
        device,
        max_rows: maxRows,
      });
      onExperimentStarted(exp.id);
    } catch (err) {
      setErrorMsg(err instanceof ApiError ? err.detail : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const currentDs = datasets.data?.items.find((d) => d.id === activeDsId) ?? null;
  const selectedTargetCol = profile.data?.columns.find((c) => c.name === target) ?? null;
  const targetWarning =
    experimentType === "classification" && selectedTargetCol && profile.data
      ? selectedTargetCol.unique_count < 2
        ? `"${selectedTargetCol.name}" has only ${selectedTargetCol.unique_count} unique value — classification requires at least 2 classes.`
        : selectedTargetCol.unique_count > Math.max(50, Math.floor(profile.data.rows * 0.25))
          ? `"${selectedTargetCol.name}" has ${selectedTargetCol.unique_count.toLocaleString()} unique values (looks like an ID or free text, not a classification label). Pick a categorical/binary label column or switch Experiment type to Regression / Unsupervised.`
          : null
      : experimentType === "regression" && selectedTargetCol && selectedTargetCol.effective_type !== "numeric"
        ? `"${selectedTargetCol.name}" is detected as categorical — Regression requires a numeric target column.`
        : null;

  return (
    <>
      <PageTitle route="new-experiment" />
      {uploadError && (
        <Notice tone="yellow">
          <b>Upload failed:</b> {uploadError}
        </Notice>
      )}
      <div className="two-col new-grid">
        <div className="stack">
          <Panel>
            <h2>01 &nbsp; Upload your dataset</h2>
            <p className="muted">CSV only · up to 500 MB · stored in local workspace (data/raw)</p>
            <label className="drop-zone">
              <input
                accept=".csv"
                disabled={uploading}
                onChange={(e) => void handleUpload(e.target.files?.[0])}
                type="file"
              />
              <strong>↑</strong>
              <span>{uploading ? "Uploading and profiling CSV..." : "Drop a CSV here, or browse files"}</span>
              <small>Replace your dataset at any time before the run</small>
            </label>
            {datasets.data && datasets.data.items.length > 0 && (
              <label className="field-label" style={{ marginTop: "0.75rem" }}>
                Or choose an uploaded dataset
                <select
                  onChange={(e) => onSelectDataset(e.target.value)}
                  value={activeDsId ?? ""}
                >
                  {datasets.data.items.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.filename} ({d.rows.toLocaleString()} rows · {d.cols} cols)
                    </option>
                  ))}
                </select>
              </label>
            )}
            {currentDs && (
              <div className="file-row">
                <b>CSV</b>
                <span>
                  {currentDs.filename}
                  <small>
                    {currentDs.rows.toLocaleString()} rows · {currentDs.cols} columns ·{" "}
                    {formatBytes(currentDs.size_bytes)}
                  </small>
                </span>
                <b>✓ Validated</b>
              </div>
            )}
          </Panel>
          <Panel>
            <h2>02 &nbsp; Set your acceptance limits</h2>
            <label className="field-label">
              Experiment type
              <select
                onChange={(e) => setExperimentType(e.target.value as ExperimentType)}
                value={experimentType}
              >
                <option value="classification">Classification (Binary or Multiclass)</option>
                <option value="regression">Regression (Continuous numeric target)</option>
                <option value="unsupervised">Unsupervised generation (No target required)</option>
              </select>
              <small>
                {experimentType === "classification"
                  ? "Supports binary (2 classes) and multiclass (3+ classes), with ≥10 rows per class."
                  : experimentType === "regression"
                    ? "Evaluates downstream R² / RMSE on a numeric target column."
                    : "Generates synthetic records without a prediction target; utility is measured by statistical fidelity."}
              </small>
            </label>
            <label className="field-label">
              Target column {experimentType === "unsupervised" ? "(not required)" : ""}
              <select
                disabled={
                  experimentType === "unsupervised" ||
                  !profile.data ||
                  profile.data.columns.length === 0
                }
                onChange={(e) => setTarget(e.target.value)}
                value={experimentType === "unsupervised" ? "" : target}
              >
                {experimentType === "unsupervised" ? (
                  <option value="">None (unsupervised generation)</option>
                ) : !profile.data ? (
                  <option value="">Upload or select a dataset first</option>
                ) : (
                  profile.data.columns
                    .filter((c) => !c.dropped)
                    .map((c) => (
                      <option key={c.name} value={c.name}>
                        {c.name} ({c.effective_type}, {c.unique_count} unique)
                      </option>
                    ))
                )}
              </select>
              <small>
                {experimentType === "unsupervised"
                  ? "No target needed — CTGAN, TVAE, and Tabular Diffusion learn the full joint distribution."
                  : "The column that downstream ML models will predict."}
              </small>
            </label>
            {targetWarning && (
              <Notice tone="yellow">
                <b>Target column check:</b> {targetWarning}
              </Notice>
            )}
            <RangeSlider
              label="Minimum utility (tau_u)"
              max={1.0}
              min={0.5}
              onChange={setTauU}
              step={0.01}
              value={tauU}
            />
            <RangeSlider
              label="Maximum attack AUC (tau_p)"
              max={0.85}
              min={0.5}
              onChange={setTauP}
              step={0.01}
              value={tauP}
            />
            <RangeSlider
              label="Maximum rare-record AUC (tau_r)"
              max={0.9}
              min={0.5}
              onChange={setTauR}
              step={0.01}
              value={tauR}
            />
            <RangeSlider
              label="Minimum validity rate (tau_v)"
              max={1.0}
              min={0.5}
              onChange={setTauV}
              step={0.01}
              value={tauV}
            />
          </Panel>
          <p className="page-note">Runs locally on your machine.</p>
        </div>
        <div className="stack">
          <Panel>
            <h2>Search configuration</h2>
            <label className="field-label">
              Strategy
              <select onChange={(e) => setStrategy(e.target.value as Strategy)} value={strategy}>
                <option value="adaptive">Adaptive Optuna (constrained TPE)</option>
                <option value="tpe_penalty">Standard Optuna (penalty)</option>
                <option value="random">Random search</option>
                <option value="grid">Default grid</option>
                <option value="fixed">Fixed baselines</option>
              </select>
              <small>How hyperparameters are searched (Adaptive Optuna balances utility and privacy limits).</small>
            </label>
            <label className="field-label">
              Trials per strategy (budget)
              <input
                max={200}
                min={1}
                onChange={(e) => setBudget(Math.max(1, parseInt(e.target.value || "12", 10)))}
                type="number"
                value={budget}
              />
              <small>Total generator configurations to train and attack.</small>
            </label>
            <label className="field-label">
              Seeds (comma-separated)
              <input
                onChange={(e) => setSeedsText(e.target.value)}
                placeholder="0"
                type="text"
                value={seedsText}
              />
              <small>Random seeds for reproducibility (e.g. 0 or 0,1,2 for multi-seed).</small>
            </label>
            <label className="field-label">
              Device
              <select onChange={(e) => setDevice(e.target.value as DeviceOption)} value={device}>
                <option value="auto">Auto</option>
                <option value="cpu">CPU</option>
                <option value="cuda">CUDA</option>
              </select>
            </label>
            <label className="field-label">
              Max rows
              <input
                max={500000}
                min={50}
                onChange={(e) => setMaxRows(Math.max(50, parseInt(e.target.value || "10000", 10)))}
                type="number"
                value={maxRows}
              />
              <small>Rows sampled from large CSVs before splitting.</small>
            </label>
            <dl className="definition-list" style={{ marginTop: "0.75rem" }}>
              <dt>Generators</dt>
              <dd>CTGAN, TVAE, Custom Tabular Diffusion Baseline</dd>
              <dt>Data split (6-way stratified)</dt>
              <dd>
                20% training (tr) · 40% attacker auxiliary (aux) · 8% search privacy holdout (ho_c) ·
                8% final privacy holdout (ho_f) · 12% search utility test (te_c) · 12% final utility
                test (te_f)
              </dd>
            </dl>
          </Panel>
          <Panel>
            <h2>Read the limits, not just the score</h2>
            <h3 className="purple">ⓘ &nbsp;Utility</h3>
            <p className="muted">
              Mean TSTR / TRTR ROC-AUC ratio across Random Forest and Logistic Regression. 1.0 means
              equal downstream performance.
            </p>
            <hr />
            <h3 className="purple">ⓘ &nbsp;Attack AUC</h3>
            <p className="muted">
              An attack AUC of 0.5 means chance-level, not proof of privacy. The worst attack must
              meet your limit.
            </p>
          </Panel>
          <Notice>
            <h2>Ready when you are.</h2>
            <p>
              The winner is selected on controller partitions, then confirmed once on untouched final
              partitions.
            </p>
          </Notice>
          {errorMsg && (
            <Notice tone="yellow">
              <div role="alert">
                <b>Experiment cannot start</b>
                {errorMsg.includes("at least 2 classes") || errorMsg.includes("at least 50 rows") ? (
                  <>
                    <p style={{ marginTop: "0.35rem" }}>
                      The selected target column or dataset does not meet the stratified split
                      requirements.
                    </p>
                    <p style={{ marginTop: "0.35rem", fontWeight: 600 }}>Requirements:</p>
                    <ul style={{ margin: "0.25rem 0 0.4rem 1.25rem" }}>
                      <li>At least 2 target classes.</li>
                      <li>At least 10 records in each class.</li>
                      <li>At least 50 usable rows after preprocessing.</li>
                    </ul>
                    <p className="muted" style={{ fontSize: "0.85em" }}>
                      Choose another target column or upload a more suitable classification dataset.
                      ({errorMsg})
                    </p>
                  </>
                ) : (
                  <p style={{ marginTop: "0.35rem" }}>{errorMsg}</p>
                )}
              </div>
            </Notice>
          )}
          <Button
            disabled={!activeDsId || (experimentType !== "unsupervised" && !target) || submitting || uploading}
            onClick={() => void handleRun()}
          >
            {submitting ? "Starting experiment..." : "Run experiment"}
          </Button>
        </div>
      </div>
    </>
  );
}

function RunProgress({
  experimentId,
  navigate,
  onViewResults,
}: {
  experimentId: string | null;
  navigate: Navigate;
  onViewResults: (expId: string) => void;
}) {
  const exp = useExperiment(experimentId, 3000);
  const results = useResults(experimentId);
  const [cancelling, setCancelling] = useState(false);

  useEffect(() => {
    if (!exp.data) return;
    void results.refetch();
  }, [exp.data?.progress.completed_configs, exp.data?.status]);

  if (!experimentId) {
    return (
      <>
        <PageTitle route="run-progress" />
        <Panel>
          <h2>No active experiment selected</h2>
          <p className="muted">Start a new experiment or pick one from Overview.</p>
          <Button onClick={() => navigate("new-experiment")}>New experiment</Button>
        </Panel>
      </>
    );
  }

  const data = exp.data;
  const stepOrder = [
    ["split_data", "Split data"],
    ["train_generators", "Train generators"],
    ["privacy_attacks", "Privacy attacks"],
    ["evaluate", "Evaluate"],
    ["confirm_winner", "Confirm winner on untouched data"],
  ] as const;

  const etaLabel =
    data?.progress.eta_seconds !== null && data?.progress.eta_seconds !== undefined
      ? `About ${Math.max(1, Math.round(data.progress.eta_seconds))}s remaining`
      : data?.status === "done"
        ? "Completed"
        : "Estimating remaining time...";

  const elapsedSec =
    data?.started_at
      ? Math.max(
          0,
          Math.round(
            ((data.completed_at ? Date.parse(data.completed_at) : Date.now()) -
              Date.parse(data.started_at)) /
              1000,
          ),
        )
      : 0;

  const handleCancel = async () => {
    if (!data) return;
    setCancelling(true);
    try {
      await apiClient.cancelExperiment(data.id);
      await exp.refetch();
    } finally {
      setCancelling(false);
    }
  };

  return (
    <>
      <PageTitle route="run-progress" />
      <AsyncStateView
        error={exp.error}
        onRetry={() => void exp.refetch()}
        status={exp.status}
      >
        {data && (
          <>
            <Panel className="run-status">
              <div>
                <span className={`status-chip status-${data.status === "error" ? "failed" : data.status}`}>
                  {data.status}
                </span>
                <code>{data.id}</code>
                <h2>
                  {data.progress.completed_configs} of {data.progress.total_configs || data.budget}{" "}
                  configurations evaluated
                </h2>
                <p className="muted">{data.progress.message}</p>
              </div>
              <div>
                <b>{etaLabel}</b>
                <code>
                  Elapsed {elapsedSec}s &nbsp;·&nbsp; Seeds {data.seeds.join(",")}
                </code>
              </div>
            </Panel>
            {data.status === "error" && data.error_message && (
              <Notice tone="yellow">
                <b>Experiment failed:</b> {data.error_message}
              </Notice>
            )}
            <Panel className="stepper">
              {stepOrder.map(([key, label], index) => {
                const activeIdx = data.status === "done" ? 5 : data.progress.step_index;
                const isDone = data.status === "done" || index + 1 < activeIdx;
                const isCurrent = data.progress.step === key;
                return (
                  <div className={isDone || isCurrent ? "step complete" : "step"} key={key}>
                    <img alt="" src={isDone ? "/assets/59869.svg" : "/assets/e25ac.svg"} />
                    <span>{label}</span>
                  </div>
                );
              })}
            </Panel>
            <Panel>
              <div className="section-heading">
                <div>
                  <h2>Configurations</h2>
                  <p>Updates every 3 seconds while running</p>
                </div>
                {data.status === "done" && (
                  <Button onClick={() => onViewResults(data.id)}>View full results</Button>
                )}
              </div>
              <SimpleTable
                headers={["Generator", "Parameters", "Stage", "Seconds", "Feasible"]}
                rows={(results.data?.configs ?? []).map((c) => [
                  c.model.toUpperCase(),
                  formatParams(c.params),
                  c.stage,
                  c.seconds.toFixed(1),
                  <span className={`status-chip status-${c.feasible ? "done" : "failed"}`}>
                    {c.feasible ? "Yes" : "No"}
                  </span>,
                ])}
              />
            </Panel>
            <div className="bottom-actions">
              <Notice>
                <b>Final test data stays sealed until a winner is selected.</b>
                <small>
                  Cancelling keeps completed evaluations, but does not confirm or release a winner.
                </small>
              </Notice>
              {["queued", "running"].includes(data.status) && (
                <Button disabled={cancelling} onClick={() => void handleCancel()} secondary>
                  {cancelling ? "Cancelling..." : "Cancel experiment"}
                </Button>
              )}
            </div>
          </>
        )}
      </AsyncStateView>
    </>
  );
}

function ScatterPlot({
  points,
  tauU,
  tauP,
  onSelect,
}: {
  points: ReturnType<typeof adaptScatterPoints>;
  tauU: number;
  tauP: number;
  onSelect?: (configId: string) => void;
}) {
  const [hovered, setHovered] = useState<string | null>(null);
  const xMin = 0.4;
  const xMax = 0.8;
  const yMin = 0.4;
  const yMax = 1.05;
  const toX = (v: number) => Math.max(4, Math.min(96, ((v - xMin) / (xMax - xMin)) * 100));
  const toY = (v: number) => Math.max(4, Math.min(96, 100 - ((v - yMin) / (yMax - yMin)) * 100));

  const safeLeft = toX(xMin);
  const safeWidth = Math.max(5, toX(tauP) - safeLeft);
  const safeTop = toY(yMax);
  const safeHeight = Math.max(5, toY(tauU) - safeTop);
  const hoveredPt = points.find((p) => p.id === hovered) ?? points[0];

  return (
    <div className="scatter" style={{ position: "relative" }}>
      <div
        className="safe-zone"
        style={{
          left: `${safeLeft}%`,
          width: `${safeWidth}%`,
          top: `${safeTop}%`,
          height: `${safeHeight}%`,
        }}
      >
        <small>SAFE ZONE</small>
      </div>
      {points.map((pt) => (
        <button
          aria-label={`${pt.label} ${pt.paramsLabel}`}
          key={pt.id}
          onClick={() => onSelect?.(pt.id)}
          onMouseEnter={() => setHovered(pt.id)}
          style={{
            position: "absolute",
            left: `${toX(pt.x)}%`,
            top: `${toY(pt.y)}%`,
            width: 14,
            height: 14,
            borderRadius: "50%",
            border: "2px solid #fff",
            background: pt.feasible ? "#16a34a" : "#dc2626",
            transform: "translate(-50%, -50%)",
            cursor: "pointer",
            padding: 0,
          }}
          title={`${pt.label}: U=${pt.y.toFixed(3)}, Risk=${pt.x.toFixed(3)}`}
          type="button"
        />
      ))}
      {hoveredPt && (
        <div className="chart-tooltip">
          <b>
            {hoveredPt.label} ·{" "}
            <span className={hoveredPt.feasible ? "green" : "red"}>
              {hoveredPt.feasible ? "Feasible" : "Infeasible"}
            </span>
          </b>
          <code>{hoveredPt.paramsLabel}</code>
          <span>
            Utility {hoveredPt.y.toFixed(3)} · Fidelity {hoveredPt.fidelity.toFixed(3)}
          </span>
          <span>Worst MIA AUC {hoveredPt.x.toFixed(3)}</span>
        </div>
      )}
      <div className="axis-y">Utility (synthetic vs real ML ratio · 0.40–1.00)</div>
      <div className="axis-x">Worst-case attack AUC (0.40–0.80 · 0.50 = random guess, lower is safer)</div>
    </div>
  );
}

type SortKey = "model" | "utility" | "fidelity" | "privacy_risk" | "rare_auc" | "validity" | "near_dup_rate";

function Results({
  experimentId,
  navigate,
  onSelectConfig,
  onSelectExperiment,
}: {
  experimentId: string | null;
  navigate: Navigate;
  onSelectConfig: (configId: string) => void;
  onSelectExperiment: (expId: string, status: string) => void;
}) {
  const exps = useExperiments();
  const activeId = experimentId || exps.data?.items[0]?.id || null;
  const exp = useExperiment(activeId);
  const results = useResults(activeId);

  const [feasibleOnly, setFeasibleOnly] = useState(false);
  const [sortBy, setSortBy] = useState<SortKey>("utility");
  const [sortAsc, setSortAsc] = useState(false);
  const [page, setPage] = useState(1);
  const [pdfNotice, setPdfNotice] = useState<string | null>(null);
  const pageSize = 10;

  if (!activeId) {
    return (
      <>
        <PageTitle route="experiments" />
        <Panel>
          <h2>No experiments available</h2>
          <p className="muted">Upload a CSV and run an experiment to view results here.</p>
          <Button onClick={() => navigate("new-experiment")}>New experiment</Button>
        </Panel>
      </>
    );
  }

  const limits = {
    tau_u: exp.data?.tau_u ?? 0.9,
    tau_p: exp.data?.tau_p ?? 0.55,
    tau_r: exp.data?.tau_r ?? 0.6,
    tau_v: exp.data?.tau_v ?? 0.7,
  };

  const rawConfigs = results.data?.configs ?? [];
  const filtered = feasibleOnly ? rawConfigs.filter((c) => c.feasible) : rawConfigs;
  const sorted = [...filtered].sort((a, b) => {
    const va = a[sortBy];
    const vb = b[sortBy];
    if (typeof va === "string" && typeof vb === "string") {
      return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    }
    return sortAsc ? Number(va) - Number(vb) : Number(vb) - Number(va);
  });
  const totalPages = Math.max(1, Math.ceil(sorted.length / pageSize));
  const paged = sorted.slice((page - 1) * pageSize, page * pageSize);
  const tableRows = adaptConfigRows(paged, limits);
  const scatterPts = adaptScatterPoints(rawConfigs);

  const rec = results.data?.recommended ?? null;
  const fin = results.data?.final_confirmation ?? null;

  const handleSort = (colIdx: number) => {
    const map: Record<number, SortKey> = {
      0: "model",
      2: "utility",
      3: "fidelity",
      4: "privacy_risk",
      5: "rare_auc",
      6: "validity",
      7: "near_dup_rate",
    };
    const key = map[colIdx];
    if (!key) return;
    if (sortBy === key) setSortAsc(!sortAsc);
    else {
      setSortBy(key);
      setSortAsc(false);
    }
  };

  const handlePdfClick = async () => {
    setPdfNotice(null);
    if (isHostedWithoutBackend()) {
      window.print();
      return;
    }
    try {
      const resp = await fetch(apiClient.reportPdfUrl(activeId));
      if (resp.status === 501) {
        const j = (await resp.json()) as { detail?: string };
        setPdfNotice(j.detail || "PDF report is not implemented yet (HTTP 501, Phase 2).");
        return;
      }
      window.open(apiClient.reportPdfUrl(activeId), "_blank");
    } catch {
      setPdfNotice("PDF report is not implemented yet (Phase 2).");
    }
  };

  return (
    <>
      <PageTitle route="experiments" />
      {exps.data && exps.data.items.length > 1 && (
        <Panel className="selection-strip">
          <b>Experiment</b>
          <select
            onChange={(e) => {
              const found = exps.data?.items.find((x) => x.id === e.target.value);
              if (found) onSelectExperiment(found.id, found.status);
            }}
            value={activeId}
          >
            {exps.data.items.map((item) => (
              <option key={item.id} value={item.id}>
                {item.id} · {item.strategy} ({item.status})
              </option>
            ))}
          </select>
        </Panel>
      )}
      <div className="results-meta">
        <code>
          {activeId} &nbsp;&nbsp; {exp.data?.strategy ?? "—"} &nbsp;/&nbsp; target=
          {exp.data?.target ?? "—"} &nbsp;/&nbsp; seeds {(exp.data?.seeds ?? [0]).join(",")}
        </code>
        <div>
          <Button onClick={() => void handlePdfClick()} secondary title="Download PDF report">
            Download report (PDF)
          </Button>
          <Button
            disabled={!rec}
            onClick={() => window.open(apiClient.syntheticCsvUrl(activeId), "_blank")}
          >
            Download synthetic CSV
          </Button>
        </div>
      </div>
      {pdfNotice && <Notice tone="yellow">{pdfNotice}</Notice>}
      <AsyncStateView
        emptyMessage="No configurations have finished evaluating yet."
        emptyTitle="Waiting for configurations"
        error={results.error}
        onRetry={() => void results.refetch()}
        status={results.status}
      >
        <div className="results-grid">
          <Panel>
            <div className="section-heading">
              <div>
                <h2>The utility–privacy frontier</h2>
                <p>
                  Selection-stage evaluations · {scatterPts.length} configurations · Left = lower
                  attack risk (0.50 = random guess), Up = higher ML utility
                </p>
              </div>
              <span>
                • <i className="green">Meets all limits</i> &nbsp;&nbsp; •{" "}
                <i className="red">Fails</i>
              </span>
            </div>
            <ScatterPlot
              onSelect={(id) => {
                onSelectConfig(id);
                navigate("configuration");
              }}
              points={scatterPts}
              tauP={limits.tau_p}
              tauU={limits.tau_u}
            />
          </Panel>
          <Panel className="recommendation">
            <span>RECOMMENDED CONFIGURATION</span>
            {rec ? (
              <>
                <h2>{rec.model.toUpperCase()}</h2>
                <p>Highest utility within every acceptance limit</p>
                {fin && (
                  <Notice tone={fin.feasible ? "green" : "yellow"}>
                    {fin.feasible
                      ? "✓ Confirmed on untouched final partitions"
                      : "! Did not meet all limits on final partitions"}
                  </Notice>
                )}
                <code>{formatParams(rec.params)}</code>
                <SimpleTable
                  headers={["METRIC", "SELECTION", "FINAL TEST"]}
                  rows={[
                    [
                      "Utility",
                      rec.utility.utility.toFixed(3),
                      fin ? fin.utility.utility.toFixed(3) : "—",
                    ],
                    [
                      "Attack AUC · worst",
                      rec.privacy_risk.toFixed(3),
                      fin ? fin.privacy_risk.toFixed(3) : "—",
                    ],
                    [
                      "Rare-record AUC",
                      rec.rare_auc.toFixed(3),
                      fin ? fin.rare_auc.toFixed(3) : "—",
                    ],
                    [
                      "Validity rate",
                      `${((rec.validity.validity ?? 0) * 100).toFixed(1)}%`,
                      fin ? `${((fin.validity.validity ?? 0) * 100).toFixed(1)}%` : "—",
                    ],
                    [
                      "Shadow MIA AUC (final winner)",
                      "—",
                      fin?.shadow_mia ? fin.shadow_mia.auc.toFixed(3) : "—",
                    ],
                  ]}
                />
              </>
            ) : (
              <>
                <h2>None feasible</h2>
                <p className="muted">
                  No configuration met all limits (U ≥ {limits.tau_u}, MIA ≤ {limits.tau_p}, Rare ≤{" "}
                  {limits.tau_r}, V ≥ {limits.tau_v}).
                </p>
              </>
            )}
          </Panel>
        </div>
        <Panel>
          <div className="section-heading">
            <div>
              <h2>All configurations</h2>
              <p>
                {rawConfigs.length} evaluated · {rawConfigs.filter((c) => c.feasible).length}{" "}
                feasible
              </p>
            </div>
            <label style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
              <input
                checked={feasibleOnly}
                onChange={(e) => {
                  setFeasibleOnly(e.target.checked);
                  setPage(1);
                }}
                type="checkbox"
              />
              Feasible only
            </label>
          </div>
          <SimpleTable
            headers={[
              "Generator ↕",
              "Parameters",
              "Utility ↕",
              "Fidelity ↕",
              "Worst MIA AUC ↕",
              "Rare AUC ↕",
              "Validity % ↕",
              "Near-dup % ↕",
              "Feasible",
              "Failed on",
            ]}
            onHeaderClick={handleSort}
            onRow={(idx) => {
              const row = paged[idx];
              if (row) {
                onSelectConfig(row.id);
                navigate("configuration");
              }
            }}
            rows={tableRows.map((r) => [
              r.model,
              r.paramsLabel,
              r.utility,
              r.fidelity,
              r.privacyRisk,
              r.rareAuc,
              r.validityPct,
              r.nearDupPct,
              r.feasibleLabel,
              r.failedOn,
            ])}
          />
          <div className="section-heading" style={{ marginTop: "0.75rem" }}>
            <p className="muted">
              Page {page} of {totalPages} ({sorted.length} configurations)
            </p>
            <div style={{ display: "flex", gap: "0.5rem" }}>
              <Button disabled={page <= 1} onClick={() => setPage((p) => p - 1)} secondary>
                Previous
              </Button>
              <Button disabled={page >= totalPages} onClick={() => setPage((p) => p + 1)} secondary>
                Next
              </Button>
            </div>
          </div>
        </Panel>
      </AsyncStateView>
    </>
  );
}

function Configuration({
  experimentId,
  configId,
  navigate,
}: {
  experimentId: string | null;
  configId: string | null;
  navigate: Navigate;
}) {
  const detail = useConfigDetail(experimentId, configId);
  const [tab, setTab] = useState<"quality" | "privacy" | "rare" | "validity">("quality");
  const d = detail.data;

  return (
    <>
      <div className="drawer-scrim" onClick={() => navigate("experiments")} />
      <aside className="detail-drawer">
        <div className="drawer-title">
          <div>
            <span>
              CONFIGURATION / {d ? `${d.model.toUpperCase()} · ${d.id}` : configId ?? "—"}
            </span>
            <h1>A closer look at the evidence</h1>
            <code>{d ? `${formatParams(d.params)} · seed=${d.seed} · stage=${d.stage}` : "Loading..."}</code>
          </div>
          <button onClick={() => navigate("experiments")}>×</button>
        </div>
        <AsyncStateView
          error={detail.error}
          onRetry={() => void detail.refetch()}
          status={detail.status}
        >
          {d && (
            <>
              <Notice tone={d.feasible ? "green" : "yellow"}>
                {d.feasible
                  ? `✓ Feasible on ${d.stage} partitions`
                  : `! Failed acceptance thresholds on ${d.stage} partitions`}
              </Notice>
              <div className="tabs">
                {(
                  [
                    ["quality", "Quality"],
                    ["privacy", "Privacy"],
                    ["rare", "Rare records"],
                    ["validity", "Validity"],
                  ] as const
                ).map(([k, label]) =>
                  tab === k ? (
                    <b key={k}>{label}</b>
                  ) : (
                    <button key={k} onClick={() => setTab(k)}>
                      {label}
                    </button>
                  ),
                )}
              </div>

              {tab === "quality" && (
                <>
                  <h2>Quality & downstream utility</h2>
                  <div className="mini-metrics">
                    {[
                      ["KS statistic", d.fidelity.ks.toFixed(4), "Lower is better"],
                      ["Total variation distance", d.fidelity.tvd.toFixed(4), "Lower is better"],
                      ["Correlation difference", d.fidelity.corr_diff.toFixed(4), "Mean abs diff"],
                    ].map(([a, b, c]) => (
                      <Panel key={a}>
                        <span>{a}</span>
                        <strong>{b}</strong>
                        <small>{c}</small>
                      </Panel>
                    ))}
                  </div>
                  <Panel>
                    <h3>Downstream ML task (TRTR vs TSTR)</h3>
                    <p className="muted" style={{ marginBottom: "0.5rem" }}>
                      TRTR = Train on Real, Test on Real · TSTR = Train on Synthetic, Test on Real.
                      AUC ratio near 1.000 means synthetic data preserves ML predictive signal.
                    </p>
                    <SimpleTable
                      headers={["Predictor / training", "ROC-AUC", "F1", "Recall", "PR-AUC", "AUC ratio"]}
                      rows={[
                        [
                          "Random Forest · TRTR (Real)",
                          d.utility.rf.real.auc.toFixed(3),
                          d.utility.rf.real.f1.toFixed(3),
                          d.utility.rf.real.recall?.toFixed(3) ?? "—",
                          d.utility.rf.real.pr_auc.toFixed(3),
                          "1.000",
                        ],
                        [
                          "Random Forest · TSTR (Synthetic)",
                          d.utility.rf.syn.auc.toFixed(3),
                          d.utility.rf.syn.f1.toFixed(3),
                          d.utility.rf.syn.recall?.toFixed(3) ?? "—",
                          d.utility.rf.syn.pr_auc.toFixed(3),
                          d.utility.rf.auc_ratio_tstr_trtr.toFixed(3),
                        ],
                        [
                          "Logistic Regression · TRTR (Real)",
                          d.utility.lr.real.auc.toFixed(3),
                          d.utility.lr.real.f1.toFixed(3),
                          d.utility.lr.real.recall?.toFixed(3) ?? "—",
                          d.utility.lr.real.pr_auc.toFixed(3),
                          "1.000",
                        ],
                        [
                          "Logistic Regression · TSTR (Synthetic)",
                          d.utility.lr.syn.auc.toFixed(3),
                          d.utility.lr.syn.f1.toFixed(3),
                          d.utility.lr.syn.recall?.toFixed(3) ?? "—",
                          d.utility.lr.syn.pr_auc.toFixed(3),
                          d.utility.lr.auc_ratio_tstr_trtr.toFixed(3),
                        ],
                      ]}
                    />
                  </Panel>
                </>
              )}

              {tab === "privacy" && (
                <>
                  <h2>Membership inference attacks</h2>
                  <SimpleTable
                    headers={["Attack", "AUC", "95% CI", "Advantage", "TPR @ 1% FPR"]}
                    rows={(
                      [
                        ["Distance MIA", d.mia.distance_mia],
                        ["Density MIA", d.mia.density_mia],
                        ["Classifier MIA", d.mia.classifier_mia],
                        ...(d.shadow_mia ? [["Shadow MIA", d.shadow_mia] as const] : []),
                      ] as const
                    ).map(([name, m]) => [
                      name,
                      m.auc.toFixed(3),
                      m.auc_ci ? `[${m.auc_ci[0].toFixed(3)}, ${m.auc_ci[1].toFixed(3)}]` : "—",
                      m.advantage.toFixed(3),
                      m.tpr_at_1fpr.toFixed(3),
                    ])}
                  />
                  <Notice>
                    Near-duplicate rate: <b>{(d.near_dup_rate * 100).toFixed(2)}%</b>
                  </Notice>
                </>
              )}

              {tab === "rare" && (
                <>
                  <h2>Rare-record subgroup analysis</h2>
                  <SimpleTable
                    headers={["Group", "Members", "Non-members", "AUC", "95% CI"]}
                    rows={(["common", "moderate", "rare"] as const).map((grp) => {
                      const g = d.rare_record_groups[grp];
                      return [
                        grp,
                        String(g.n_members),
                        String(g.n_nonmembers),
                        g.auc !== null ? g.auc.toFixed(3) : "Insufficient n (<10)",
                        g.ci ? `[${g.ci[0].toFixed(3)}, ${g.ci[1].toFixed(3)}]` : "—",
                      ];
                    })}
                  />
                </>
              )}

              {tab === "validity" && (
                <>
                  <h2>Raw synthetic data validity</h2>
                  <SimpleTable
                    headers={["Check", "Value"]}
                    rows={Object.entries(d.validity).map(([k, v]) => [k, v.toFixed(4)])}
                  />
                </>
              )}
            </>
          )}
        </AsyncStateView>
      </aside>
    </>
  );
}

function DatasetProfile({
  selectedDatasetId,
  onSelectDataset,
  navigate,
}: {
  selectedDatasetId: string | null;
  onSelectDataset: (id: string | null) => void;
  navigate: Navigate;
}) {
  const datasets = useDatasets();
  const activeDsId = selectedDatasetId || datasets.data?.items[0]?.id || null;
  const profile = useDatasetProfile(activeDsId);

  const [colTypes, setColTypes] = useState<Record<string, ColumnType>>({});
  const [dropped, setDropped] = useState<string[]>([]);
  const [target, setTarget] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!profile.data) return;
    const nextTypes: Record<string, ColumnType> = {};
    profile.data.columns.forEach((c) => {
      nextTypes[c.name] = c.effective_type;
    });
    setColTypes(nextTypes);
    setDropped(profile.data.dropped_columns);
    setTarget(profile.data.target);
  }, [profile.data]);

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    setBusy(true);
    setMsg(null);
    try {
      const up = await apiClient.uploadDataset(file);
      onSelectDataset(up.id);
      await datasets.refetch();
    } catch (err) {
      setMsg(err instanceof ApiError ? err.detail : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSaveSchema = async (goNext: boolean) => {
    if (!activeDsId) return;
    setBusy(true);
    setMsg(null);
    try {
      await apiClient.patchDatasetSchema(activeDsId, {
        column_types: colTypes,
        drop_columns: dropped,
        target,
      });
      await profile.refetch();
      if (goNext) navigate("new-experiment");
      else setMsg("Schema updated.");
    } catch (err) {
      setMsg(err instanceof ApiError ? err.detail : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteRaw = async () => {
    if (!activeDsId) return;
    if (!window.confirm("Delete the original raw CSV from data/raw/? This cannot be undone.")) return;
    setBusy(true);
    setMsg(null);
    try {
      await apiClient.deleteDataset(activeDsId);
      onSelectDataset(null);
      await datasets.refetch();
      setMsg("Original raw CSV deleted and audit logged.");
    } catch (err) {
      setMsg(err instanceof ApiError ? err.detail : String(err));
    } finally {
      setBusy(false);
    }
  };

  const missingCells = useMemo(() => {
    if (!profile.data) return 0;
    return profile.data.columns.reduce((acc, c) => acc + c.missing_count, 0);
  }, [profile.data]);

  return (
    <>
      <PageTitle route="datasets" />
      <div className="section-heading dataset-file">
        <div>
          {datasets.data && datasets.data.items.length > 0 ? (
            <select onChange={(e) => onSelectDataset(e.target.value)} value={activeDsId ?? ""}>
              {datasets.data.items.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.filename} ({d.rows.toLocaleString()} rows)
                </option>
              ))}
            </select>
          ) : (
            <b>No dataset uploaded yet</b>
          )}
        </div>
        <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
          <label className="app-button secondary" style={{ cursor: "pointer" }}>
            Upload CSV
            <input
              accept=".csv"
              hidden
              onChange={(e) => void handleUpload(e.target.files?.[0])}
              type="file"
            />
          </label>
          {activeDsId && (
            <Button disabled={busy} onClick={() => void handleDeleteRaw()} secondary>
              Delete original data
            </Button>
          )}
        </div>
      </div>
      {msg && <Notice>{msg}</Notice>}
      {!activeDsId ? (
        <Panel>
          <h2>No active dataset</h2>
          <p className="muted">Upload a CSV above to inspect columns, types, and warnings.</p>
        </Panel>
      ) : (
        <AsyncStateView
          error={profile.error}
          onRetry={() => void profile.refetch()}
          status={profile.status}
        >
          {profile.data && (
            <>
              <Panel className="summary-strip">
                {[
                  ["Rows", profile.data.rows.toLocaleString()],
                  ["Columns", String(profile.data.cols)],
                  ["Duplicate rows", String(profile.data.duplicate_rows)],
                  ["Missing cells", String(missingCells)],
                ].map(([a, b]) => (
                  <div key={a}>
                    <span>{a}</span>
                    <strong>{b}</strong>
                  </div>
                ))}
              </Panel>
              {profile.data.warnings.length > 0 && (
                <Panel>
                  <details>
                    <summary style={{ cursor: "pointer", fontWeight: 600 }}>
                      Dataset notes ({profile.data.warnings.length})
                    </summary>
                    <ul style={{ margin: "0.5rem 0 0 1.25rem" }} className="muted">
                      {profile.data.warnings.map((w, i) => (
                        <li key={`${w.code}-${w.column}-${i}`}>
                          <b>{w.code}:</b> {w.message}
                        </li>
                      ))}
                    </ul>
                  </details>
                </Panel>
              )}
              <Panel>
                <SimpleTable
                  headers={[
                    "Column",
                    "Type (editable)",
                    "Missing %",
                    "Unique",
                    "Distribution",
                    "Target / Drop",
                  ]}
                  rows={profile.data.columns.map((c) => {
                    const isDropped = dropped.includes(c.name);
                    return [
                      c.name,
                      <select
                        key={`type-${c.name}`}
                        onChange={(e) =>
                          setColTypes((prev) => ({ ...prev, [c.name]: e.target.value as ColumnType }))
                        }
                        value={colTypes[c.name] ?? c.effective_type}
                      >
                        <option value="numeric">Numeric</option>
                        <option value="categorical">Categorical</option>
                      </select>,
                      `${c.missing_pct}%`,
                      String(c.unique_count),
                      adaptColumnDistributionText(c),
                      <div key={`act-${c.name}`} style={{ display: "flex", gap: "0.75rem" }}>
                        <label>
                          <input
                            checked={target === c.name}
                            disabled={isDropped}
                            name="dataset-target"
                            onChange={() => setTarget(c.name)}
                            type="radio"
                          />{" "}
                          Target
                        </label>
                        <label>
                          <input
                            checked={isDropped}
                            disabled={target === c.name}
                            onChange={(e) =>
                              setDropped((prev) =>
                                e.target.checked
                                  ? [...prev, c.name]
                                  : prev.filter((x) => x !== c.name),
                              )
                            }
                            type="checkbox"
                          />{" "}
                          Drop
                        </label>
                      </div>,
                    ];
                  })}
                />
              </Panel>
              <Panel className="confirm-bar">
                <small>Types are inferred, not guaranteed. Confirm each field before proceeding.</small>
                <div style={{ display: "flex", gap: "0.5rem" }}>
                  <Button disabled={busy} onClick={() => void handleSaveSchema(false)} secondary>
                    Save schema
                  </Button>
                  <Button disabled={busy} onClick={() => void handleSaveSchema(true)}>
                    Confirm and continue
                  </Button>
                </div>
              </Panel>
            </>
          )}
        </AsyncStateView>
      )}
    </>
  );
}

function CompareRuns({
  compareIds,
  onChangeCompareIds,
}: {
  compareIds: string[];
  onChangeCompareIds: (ids: string[]) => void;
}) {
  const runs = useRuns({ page: 1, page_size: 50 });
  const cmp = useCompare(compareIds);
  const [candidateId, setCandidateId] = useState("");

  const validRuns = (runs.data?.items ?? []).filter(
    (r) => typeof r.run_id === "string" && r.run_id.trim().length > 0,
  );

  useEffect(() => {
    if (compareIds.length === 0 && validRuns.length >= 2) {
      onChangeCompareIds(validRuns.slice(0, 2).map((r) => r.run_id));
    }
  }, [validRuns.length, compareIds.length]);

  const addId = () => {
    const id = candidateId.trim();
    if (!id || compareIds.includes(id) || compareIds.length >= 3) return;
    onChangeCompareIds([...compareIds, id]);
    setCandidateId("");
  };

  return (
    <>
      <PageTitle route="compare-runs" />
      <Panel className="selection-strip">
        <b>Selected runs</b>
        <small className="muted">Format: Run ID · Generator model (Search strategy)</small>
        {compareIds.map((id) => (
          <button
            className="app-button secondary"
            key={id}
            onClick={() => onChangeCompareIds(compareIds.filter((x) => x !== id))}
          >
            {id} ×
          </button>
        ))}
        {compareIds.length < 3 && (
          <div style={{ display: "flex", gap: "0.4rem" }}>
            <select onChange={(e) => setCandidateId(e.target.value)} value={candidateId}>
              <option value="">Add run from history...</option>
              {validRuns
                .filter((r) => !compareIds.includes(r.run_id))
                .map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} · {r.generator} ({r.strategy})
                  </option>
                ))}
            </select>
            <Button disabled={!candidateId} onClick={addId} secondary>
              Add
            </Button>
          </div>
        )}
        <small>{compareIds.length} of 3 selected (need 2–3)</small>
      </Panel>
      {compareIds.length < 2 ? (
        <Panel>
          <h2>Select 2 to 3 runs to compare</h2>
          <p className="muted">Pick runs above or from the History page.</p>
        </Panel>
      ) : (
        <AsyncStateView error={cmp.error} onRetry={() => void cmp.refetch()} status={cmp.status}>
          {cmp.data && (
            <div className="compare-cards">
              {cmp.data.items.map((item) => {
                const metricRows: [string, string, string][] = [
                  ["Utility ↑", "utility", formatMetric(item.utility)],
                  ["Fidelity ↑", "fidelity", formatMetric(item.fidelity)],
                  ["Overall MIA AUC ↓", "overall_mia_auc", formatMetric(item.overall_mia_auc)],
                  ["Rare MIA AUC ↓", "rare_mia_auc", formatMetric(item.rare_mia_auc)],
                  ["Shadow MIA AUC ↓", "shadow_mia_auc", formatMetric(item.shadow_mia_auc)],
                  ["Validity ↑", "validity_raw", formatMetric(item.validity_raw)],
                  ["Near-dup rate ↓", "near_dup_rate", formatMetric(item.near_dup_rate)],
                  ["Seconds ↓", "seconds", formatMetric(item.seconds)],
                ];
                return (
                  <Panel key={item.id}>
                    <div className="section-heading">
                      <div>
                        <h2 className="purple">{item.id}</h2>
                        <p>
                          {String(item.generator ?? "—")} · {String(item.strategy ?? "—")} (
                          {String(item.stage ?? "—")})
                        </p>
                      </div>
                    </div>
                    {metricRows.map(([label, key, formatted]) => {
                      const isWin = (cmp.data?.winners[key] ?? []).includes(item.id);
                      return (
                        <div className={isWin ? "compare-value best" : "compare-value"} key={key}>
                          <span>{label}</span>
                          <code>
                            {formatted} {isWin ? "✓" : ""}
                          </code>
                        </div>
                      );
                    })}
                  </Panel>
                );
              })}
            </div>
          )}
        </AsyncStateView>
      )}
    </>
  );
}

function formatMetric(v: unknown): string {
  if (v === null || v === undefined || v === "") return "—";
  const n = Number(v);
  return Number.isNaN(n) ? String(v) : n.toFixed(3);
}

function AttackValidation() {
  const av = useAttackValidation();
  const [refreshState, setRefreshState] = useState<"idle" | "loading" | "done">("idle");
  const pts = av.data?.attack_validation ?? [];
  const detectedCount = pts.filter((p) => p.detected).length;

  const handleRefresh = async () => {
    setRefreshState("loading");
    await av.refetch();
    setRefreshState("done");
    window.setTimeout(() => setRefreshState("idle"), 2000);
  };

  return (
    <>
      <PageTitle route="attack-validation" />
      <Notice>
        <div className="wide-line">
          <b>POSITIVE CONTROL</b>
          <code>Deliberate memorization · MemorizerGen across noise levels</code>
          <Button onClick={() => void handleRefresh()} disabled={refreshState === "loading"} secondary>
            {refreshState === "loading" ? "Refreshing…" : refreshState === "done" ? "Refreshed ✓" : "Refresh"}
          </Button>
        </div>
      </Notice>
      <AsyncStateView
        emptyMessage="Run `python run_validation.py` to generate attack validation metrics."
        emptyTitle="No attack validation results"
        error={av.error}
        onRetry={() => void av.refetch()}
        status={av.status}
      >
        <div className="validation-grid">
          <Panel>
            <h2>Can the attack detect memorization?</h2>
            <p className="muted">
              Offline benchmark from results/validation.json (generated by python run_validation.py —
              does not change per CSV upload)
            </p>
            <SimpleTable
              headers={["Noise", "AUC", "95% CI", "Perm. null95", "Detected"]}
              rows={pts.map((p) => [
                String(p.noise),
                p.auc.toFixed(3),
                `[${p.ci[0].toFixed(3)}, ${p.ci[1].toFixed(3)}]`,
                p.null95.toFixed(3),
                <span className={p.detected ? "green" : "red"} key={p.noise}>
                  {p.detected ? "Yes" : "No"}
                </span>,
              ])}
            />
          </Panel>
          <Panel className="interpretation">
            <h2>A test of your test.</h2>
            <p>
              Adding noise weakens the deliberate memorization signal. A useful attack should detect
              the strong signals first.
            </p>
            <hr />
            <strong>
              {detectedCount} / {pts.length}
            </strong>
            <b>noise levels detected</b>
            <p>Detected when the lower CI exceeds the permutation-null upper bound.</p>
            <Notice tone="yellow">
              <b>Not detected ≠ private</b>
              <small>An undetected signal may reflect low statistical power.</small>
            </Notice>
          </Panel>
        </div>
      </AsyncStateView>
    </>
  );
}

function Controllers() {
  const cc = useControllerComparison();
  const rows = useMemo(() => (cc.data ? adaptControllerRows(cc.data) : []), [cc.data]);

  return (
    <>
      <PageTitle route="controllers" />
      <AsyncStateView
        emptyMessage="Run `python run_validation.py` to populate controller comparison data."
        emptyTitle="No controller comparison data"
        error={cc.error}
        onRetry={() => void cc.refetch()}
        status={cc.status}
      >
        <Panel>
          <h2>Does adaptive search find better feasible data?</h2>
          <p className="muted">
            Offline multi-seed benchmark from results/validation.json (generated by python
            run_validation.py — does not change per CSV upload)
          </p>
          <div className="bar-chart">
            {rows.map((r) => (
              <div
                className={`bar-group ${r.key === "adaptive" ? "emphasis" : ""}`}
                key={r.key}
              >
                <div className="bars">
                  <span style={{ height: `${Math.max(10, r.foundRateRaw)}%` }}>
                    <b>{r.foundRatePct}</b>
                  </span>
                  <span style={{ height: `${Math.max(10, r.utilityRaw)}%` }}>
                    <b>{r.meanUtility}</b>
                  </span>
                </div>
                <strong>{r.label}</strong>
                <small>n = {r.nSeeds} seeds</small>
              </div>
            ))}
          </div>
        </Panel>
        <Panel>
          <SimpleTable
            headers={[
              "Strategy",
              "Feasible-found rate ↑",
              "Final feasible rate ↑",
              "Mean final utility ↑",
              "Seeds",
            ]}
            rows={rows.map((r) => [
              r.label,
              r.foundRatePct,
              r.finalFeasiblePct,
              r.meanUtility,
              String(r.nSeeds),
            ])}
          />
        </Panel>
      </AsyncStateView>
    </>
  );
}

function History({
  onAddCompare,
  navigate,
}: {
  onAddCompare: (runId: string) => void;
  navigate: Navigate;
}) {
  const [dataset, setDataset] = useState("");
  const [generator, setGenerator] = useState("");
  const [strategy, setStrategy] = useState("");
  const [page, setPage] = useState(1);

  const runs = useRuns({
    dataset: dataset || undefined,
    generator: generator || undefined,
    strategy: strategy || undefined,
    page,
    page_size: 15,
  });

  return (
    <>
      <PageTitle route="history" />
      <Panel className="filter-bar">
        <input
          onChange={(e) => {
            setDataset(e.target.value);
            setPage(1);
          }}
          placeholder="Filter by dataset"
          value={dataset}
        />
        <select
          onChange={(e) => {
            setGenerator(e.target.value);
            setPage(1);
          }}
          value={generator}
        >
          <option value="">Generator: All</option>
          <option value="ctgan">ctgan</option>
          <option value="tvae">tvae</option>
          <option value="diffusion">diffusion</option>
        </select>
        <select
          onChange={(e) => {
            setStrategy(e.target.value);
            setPage(1);
          }}
          value={strategy}
        >
          <option value="">Strategy: All</option>
          <option value="adaptive">adaptive</option>
          <option value="tpe_penalty">tpe_penalty</option>
          <option value="random">random</option>
          <option value="fixed">fixed</option>
          <option value="grid">grid</option>
        </select>
        <Button onClick={() => window.open(apiClient.runsCsvUrl(), "_blank")} secondary>
          Export CSV
        </Button>
      </Panel>
      <AsyncStateView
        emptyMessage="No runs match the current filters in results/runs.csv."
        emptyTitle="No logged runs"
        error={runs.error}
        onRetry={() => void runs.refetch()}
        status={runs.status}
      >
        {runs.data && (
          <Panel>
            <h2>Experiment log</h2>
            <p className="muted">
              {runs.data.total} total runs · Page {runs.data.page} of {runs.data.total_pages}
            </p>
            <SimpleTable
              headers={[
                "Run ID",
                "Dataset",
                "Generator",
                "Strategy",
                "Seed",
                "Utility",
                "Attack AUC",
                "Rare AUC",
                "Validity",
                "Seconds",
                "Action",
              ]}
              rows={runs.data.items.map((item) => [
                ...adaptHistoryRow(item),
                <button
                  className="link-button"
                  key={`cmp-${item.run_id}`}
                  onClick={() => {
                    onAddCompare(item.run_id);
                    navigate("compare-runs");
                  }}
                >
                  Compare →
                </button>,
              ])}
            />
            <div className="section-heading" style={{ marginTop: "0.75rem" }}>
              <span />
              <div style={{ display: "flex", gap: "0.5rem" }}>
                <Button disabled={page <= 1} onClick={() => setPage((p) => p - 1)} secondary>
                  Previous
                </Button>
                <Button
                  disabled={page >= runs.data.total_pages}
                  onClick={() => setPage((p) => p + 1)}
                  secondary
                >
                  Next
                </Button>
              </div>
            </div>
          </Panel>
        )}
      </AsyncStateView>
    </>
  );
}

function ReportPreview({
  experimentId,
  navigate,
}: {
  experimentId: string | null;
  navigate: Navigate;
}) {
  const exps = useExperiments();
  const doneExps = (exps.data?.items ?? []).filter((e) => e.status === "done");
  const [selectedReportId, setSelectedReportId] = useState<string | null>(null);
  const activeId = selectedReportId || experimentId || doneExps[0]?.id || null;
  const [report, setReport] = useState<ExperimentReportResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!activeId) return;
    setErr(null);
    void apiClient
      .getExperimentReport(activeId)
      .then(setReport)
      .catch((e) => setErr(e instanceof ApiError ? e.detail : String(e)));
  }, [activeId]);

  if (!activeId) {
    return (
      <>
        <PageTitle route="reports" />
        <Panel>
          <h2>No completed experiment report</h2>
          <p className="muted">Complete an experiment to inspect its JSON evidence report.</p>
          <Button onClick={() => navigate("new-experiment")}>Start experiment</Button>
        </Panel>
      </>
    );
  }

  if (err) {
    return (
      <>
        <PageTitle route="reports" />
        <Notice tone="yellow">{err}</Notice>
      </>
    );
  }

  if (!report) {
    return (
      <>
        <PageTitle route="reports" />
        <Panel>
          <p className="muted">Loading report...</p>
        </Panel>
      </>
    );
  }

  const sections: Array<[string, string]> = [
    [
      "Dataset",
      `${report.dataset.name} · ${report.dataset.rows ?? "—"} rows · ${report.dataset.cols ?? "—"} cols · target=${report.dataset.target}`,
    ],
    [
      "Settings & Preprocessing",
      `Search strategy: ${report.settings.strategy}, budget=${report.settings.budget} trials, seeds=[${report.settings.seeds.join(",")}], device=${report.settings.device}. Attacker encoder (Enc) is fit solely on auxiliary data (aux) to avoid data leakage.`,
    ],
    [
      "Model configurations",
      `${report.total_configs} evaluated (${report.feasible_configs} feasible). Recommended: ${report.recommended ? `${report.recommended.model} (${formatParams(report.recommended.params)})` : "none feasible"}.`,
    ],
    [
      "Synthetic data quality",
      report.final_confirmation
        ? `Final utility ${report.final_confirmation.utility.utility.toFixed(3)}, fidelity ${report.final_confirmation.fidelity.fidelity.toFixed(3)}, validity ${((report.final_confirmation.validity.validity ?? 0) * 100).toFixed(1)}%.`
        : "No final confirmation recorded.",
    ],
    [
      "Membership inference results",
      report.final_confirmation
        ? `Final worst-case MIA AUC ${report.final_confirmation.privacy_risk.toFixed(3)}; Shadow MIA AUC ${report.final_confirmation.shadow_mia ? report.final_confirmation.shadow_mia.auc.toFixed(3) : "—"}.`
        : "—",
    ],
    [
      "Rare-record results",
      report.final_confirmation
        ? `Final rare-record AUC ${report.final_confirmation.rare_auc.toFixed(3)} (n_members=${report.final_confirmation.rare_record_groups.rare.n_members}).`
        : "—",
    ],
    [
      "Controller decisions",
      `Acceptance limits: Minimum utility (tau_u) >= ${report.settings.tau_u}, Maximum attack AUC (tau_p) <= ${report.settings.tau_p}, Maximum rare-record AUC (tau_r) <= ${report.settings.tau_r}, Minimum validity (tau_v) >= ${report.settings.tau_v}.`,
    ],
    ["Limitations and recommendations", report.limitations.join(" ")],
  ];

  const downloadJson = () => {
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `report_${report.experiment_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const copySummary = () => {
    void navigator.clipboard.writeText(sections.map(([k, v]) => `${k}: ${v}`).join("\n"));
    setCopied(true);
    window.setTimeout(() => setCopied(false), 2000);
  };

  return (
    <>
      <PageTitle route="reports" />
      {doneExps.length > 0 && (
        <Panel className="selection-strip">
          <b>Experiment report</b>
          <select
            onChange={(e) => setSelectedReportId(e.target.value)}
            value={activeId ?? ""}
          >
            {doneExps.map((e) => (
              <option key={e.id} value={e.id}>
                {e.id} · {e.strategy} · target={e.target}
              </option>
            ))}
          </select>
          <small className="muted">Saved at data/results/{activeId}/report.json</small>
        </Panel>
      )}
      <div className="report-grid">
        <Panel className="report-outline">
          <b>REPORT CONTENTS</b>
          {sections.map(([title], i) => (
            <a href={`#report-${i + 1}`} key={title}>
              <span>0{i + 1}</span>
              {title}
            </a>
          ))}
        </Panel>
        <article className="paper">
          <header>
            <b>PrivSynth</b>
            <span>EVIDENCE REPORT / {report.experiment_id}</span>
          </header>
          <h1>Synthetic data evaluation</h1>
          <p>
            {report.dataset.name} · {new Date(report.generated_at).toLocaleString()}
          </p>
          {sections.map(([title, copy], i) => (
            <section id={`report-${i + 1}`} key={title}>
              <h3>
                0{i + 1} &nbsp;{title}
              </h3>
              <p>{copy}</p>
            </section>
          ))}
        </article>
        <div className="stack">
          <Panel>
            <h2>Ready for review</h2>
            <p>Includes selection and final-test results, attack assumptions and limitations.</p>
            <Button onClick={downloadJson}>Download JSON report</Button>
            <Button
              onClick={() =>
                isHostedWithoutBackend()
                  ? window.print()
                  : window.open(apiClient.reportPdfUrl(report.experiment_id), "_blank")
              }
              secondary
            >
              Download PDF report
            </Button>
            <Button onClick={copySummary} secondary>
              {copied ? "Copied!" : "Copy summary"}
            </Button>
          </Panel>
          <Notice>
            <h2>Evidence, not certification.</h2>
            <p>
              This report supports a release review. It does not certify anonymity or regulatory
              compliance.
            </p>
          </Notice>
        </div>
      </div>
    </>
  );
}

function Methodology() {
  const meth = useMethodology();
  return (
    <>
      <PageTitle route="methodology" />
      <AsyncStateView error={meth.error} onRetry={() => void meth.refetch()} status={meth.status}>
        {meth.data && (
          <>
            <Panel>
              <h2>The threat model</h2>
              <p>{meth.data.threat_model.adversary_knowledge}</p>
              <div className="threat-strip">
                <span>
                  <b>CAN SEE</b> Released synthetic data + independent `aux`
                </span>
                <span>
                  <b>ENCODER RULE</b> {meth.data.threat_model.encoder_rule}
                </span>
              </div>
            </Panel>
            <Panel>
              <h2>Nested 6-way stratified partition (split_nested)</h2>
              <p className="muted">
                Split before search. Controller never touches `ho_f` or `te_f`.
              </p>
              <div className="partition-flow">
                {meth.data.partitions.map((p) => {
                  const labels: Record<string, string> = {
                    tr: "Generator Training (tr)",
                    aux: "Attacker Auxiliary Data (aux)",
                    ho_c: "Search Privacy Holdout (ho_c)",
                    ho_f: "Final Privacy Holdout (ho_f)",
                    te_c: "Search Utility Test (te_c)",
                    te_f: "Final Utility Test (te_f)",
                  };
                  return (
                    <div className={p.name.endsWith("_f") ? "final" : ""} key={p.name}>
                      <b>{labels[p.name] || p.name}</b>
                      <code>{Math.round(p.fraction * 100)}%</code>
                      <small>{p.role}</small>
                    </div>
                  );
                })}
              </div>
            </Panel>
            <div className="method-bottom">
              <Panel>
                <h2>Models & metrics</h2>
                <dl className="glossary">
                  {meth.data.models.map((m) => (
                    <div key={m.id}>
                      <dt>{m.name}</dt>
                      <dd>{m.description}</dd>
                    </div>
                  ))}
                  {Object.entries(meth.data.metrics).map(([k, v]) => (
                    <div key={k}>
                      <dt>{k}</dt>
                      <dd>{v}</dd>
                    </div>
                  ))}
                </dl>
              </Panel>
              <Notice tone="yellow">
                <h2>Limitations</h2>
                {meth.data.limitations.map((lim, i) => (
                  <p key={i}>• {lim}</p>
                ))}
              </Notice>
            </div>
          </>
        )}
      </AsyncStateView>
    </>
  );
}

function DpLab({
  onViewExperiment,
}: {
  onViewExperiment: (expId: string) => void;
}) {
  const datasetsQ = useDatasets();
  const datasets = (datasetsQ.data?.items || []).filter((d) => !d.raw_deleted);
  const [datasetId, setDatasetId] = useState<string>("");
  const activeDsId = datasetId || datasets[0]?.id || "";
  const profileQ = useDatasetProfile(activeDsId || null);
  const [target, setTarget] = useState<string>("");
  const effectiveTarget = target || profileQ.data?.target || profileQ.data?.columns[0]?.name || "";

  const [noiseText, setNoiseText] = useState("0.8, 1.2, 2.0");
  const [maxGradNorm, setMaxGradNorm] = useState(1.0);
  const [delta, setDelta] = useState(1e-5);
  const [epochs, setEpochs] = useState(10);
  const [submitting, setSubmitting] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [expId, setExpId] = useState<string | null>(null);

  const expQ = useExperiment(expId);
  const isDone = expQ.data?.status === "done";
  const resultsQ = useResults(isDone ? expId : null);

  const dpConfigs = (resultsQ.data?.configs || []).filter(
    (c) => c.stage === "ctrl" && c.privacy_budget,
  );

  async function handleRunDp() {
    if (!activeDsId || !effectiveTarget) return;
    const noiseMultipliers = noiseText
      .split(",")
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n) && n > 0);
    if (!noiseMultipliers.length) {
      setErrMsg("Enter at least one positive noise multiplier (e.g. 0.8, 1.2, 2.0).");
      return;
    }
    setErrMsg(null);
    setSubmitting(true);
    try {
      const created = await apiClient.createDpExperiment({
        dataset_id: activeDsId,
        target: effectiveTarget,
        noise_multipliers: noiseMultipliers,
        max_grad_norm: maxGradNorm,
        delta,
        epochs,
        batch_size: 128,
        hidden: 128,
        tau_u: 0.6,
        tau_p: 0.65,
        tau_r: 0.7,
        tau_v: 0.6,
        seeds: [0],
        device: "auto",
        max_rows: 10000,
      });
      setExpId(created.id);
    } catch (err) {
      setErrMsg(err instanceof ApiError ? err.detail : "Failed to start DP-SGD experiment.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <>
      <PageTitle route="dp-lab" />
      <Notice>
        <div className="wide-line">
          <div>
            <b>DP-SGD + RDP ACCOUNTANT</b>
            <h2>Formal privacy. Explicit budgets.</h2>
            <p>
              Trains Custom Tabular Diffusion Baseline with per-sample L2 gradient clipping and
              Gaussian noise, computing verified (ε, δ) via Subsampled Gaussian RDP accounting.
            </p>
          </div>
        </div>
      </Notice>
      <div className="dp-grid">
        <Panel>
          <h2>Privacy configuration</h2>
          <label className="field-label">
            Dataset
            <select value={activeDsId} onChange={(e) => setDatasetId(e.target.value)}>
              {datasets.length === 0 && <option value="">No datasets uploaded</option>}
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.rows} rows)
                </option>
              ))}
            </select>
          </label>
          <label className="field-label">
            Target column
            <select value={effectiveTarget} onChange={(e) => setTarget(e.target.value)}>
              {(profileQ.data?.columns || []).map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name}
                </option>
              ))}
            </select>
          </label>
          <label className="field-label">
            Noise multipliers (σ, comma-separated)
            <input value={noiseText} onChange={(e) => setNoiseText(e.target.value)} />
            <small className="muted">Higher σ = stronger privacy (lower ε), lower ML utility.</small>
          </label>
          <label className="field-label">
            Clipping norm (C)
            <input
              type="number"
              step="0.1"
              min="0.1"
              value={maxGradNorm}
              onChange={(e) => setMaxGradNorm(Number(e.target.value))}
            />
            <small className="muted">Caps how strongly any single row can affect training.</small>
          </label>
          <label className="field-label">
            Delta (δ)
            <input
              type="number"
              step="1e-6"
              value={delta}
              onChange={(e) => setDelta(Number(e.target.value))}
            />
            <small className="muted">Tiny failure probability tolerance (typically 1e-5).</small>
          </label>
          <label className="field-label">
            Epochs
            <input
              type="number"
              min="1"
              max="200"
              value={epochs}
              onChange={(e) => setEpochs(Number(e.target.value))}
            />
            <small className="muted">Training passes over the data (more passes increase ε).</small>
          </label>
          {errMsg && (
            <p className="muted" style={{ color: "#b91c1c" }}>
              {errMsg}
            </p>
          )}
          {expQ.data && expQ.data.status === "error" && (
            <Notice tone="yellow">
              <b>DP-SGD sweep failed:</b> {expQ.data.error_message || "Unknown error"}
            </Notice>
          )}
          {expQ.data && !isDone && expQ.data.status !== "error" && (
            <p className="muted">
              Status: <b>{expQ.data.status}</b> — {expQ.data.progress.message}
            </p>
          )}
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginTop: "0.75rem" }}>
            <Button
              disabled={submitting || !activeDsId || !effectiveTarget}
              onClick={() => void handleRunDp()}
            >
              {submitting ? "Starting…" : "Run DP-SGD sweep"}
            </Button>
            {isDone && expId && (
              <Button onClick={() => onViewExperiment(expId)} secondary>
                View full results →
              </Button>
            )}
          </div>
        </Panel>
        <Panel>
          <h2>Utility versus epsilon</h2>
          <p className="muted" style={{ marginBottom: "0.5rem" }}>
            Lower ε (epsilon) means stronger mathematical privacy; utility near 1.0 means better ML
            accuracy.
          </p>
          {dpConfigs.length === 0 ? (
            <p>Run a DP-SGD sweep to compute real (ε, δ) and utility values.</p>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>σ</th>
                  <th>ε (at δ={delta})</th>
                  <th>Utility</th>
                  <th>Feasible</th>
                </tr>
              </thead>
              <tbody>
                {dpConfigs.map((c) => (
                  <tr key={c.id}>
                    <td>{c.privacy_budget?.noise_multiplier}</td>
                    <td>{c.privacy_budget?.epsilon.toFixed(3)}</td>
                    <td>{c.utility.toFixed(3)}</td>
                    <td>{c.feasible ? "Yes" : "No"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Panel>
        <Panel>
          <h2>Attack AUC versus epsilon</h2>
          <p className="muted" style={{ marginBottom: "0.5rem" }}>
            Compares empirical privacy attack success (0.50 = random guess) against the formal ε
            budget.
          </p>
          {dpConfigs.length === 0 ? (
            <p>Run a DP-SGD sweep to compare empirical MIA AUC against formal ε.</p>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>σ</th>
                  <th>ε</th>
                  <th>MIA AUC</th>
                  <th>Rare AUC</th>
                </tr>
              </thead>
              <tbody>
                {dpConfigs.map((c) => (
                  <tr key={c.id}>
                    <td>{c.privacy_budget?.noise_multiplier}</td>
                    <td>{c.privacy_budget?.epsilon.toFixed(3)}</td>
                    <td>{c.privacy_risk.toFixed(3)}</td>
                    <td>{c.rare_auc.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Panel>
      </div>
      <Notice tone="yellow">
        <h2>Standard (non-DP) experiments remain empirical-only.</h2>
        <p>
          Only runs launched with DP-SGD report verified (ε, δ) from the RDP accountant; Enc
          normalization is fit on the training partition.
        </p>
      </Notice>
    </>
  );
}

export default function App() {
  const initial = window.location.hash.slice(1) as Route;
  const [route, setRoute] = useState<Route>(titles[initial] ? initial : "overview");
  const [theme, setTheme] = useState<Theme>(
    () => (localStorage.getItem("privsynth-theme") as Theme) || "light",
  );
  const [systemDark, setSystemDark] = useState(
    () => window.matchMedia("(prefers-color-scheme: dark)").matches,
  );
  const [themeOpen, setThemeOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [autoRefresh, setAutoRefresh] = useState(
    () => localStorage.getItem("privsynth-auto-refresh") !== "false",
  );
  const [compactTables, setCompactTables] = useState(
    () => localStorage.getItem("privsynth-compact-tables") === "true",
  );

  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(null);
  const [activeExperimentId, setActiveExperimentId] = useState<string | null>(null);
  const [selectedConfigId, setSelectedConfigId] = useState<string | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);

  const navigate: Navigate = (next) => {
    window.location.hash = next;
    setRoute(next);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  useEffect(() => {
    const onHash = () => {
      const next = window.location.hash.slice(1) as Route;
      if (titles[next]) setRoute(next);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const updateTheme = (event: MediaQueryListEvent) => setSystemDark(event.matches);
    media.addEventListener("change", updateTheme);
    return () => media.removeEventListener("change", updateTheme);
  }, []);

  useEffect(() => {
    localStorage.setItem("privsynth-theme", theme);
  }, [theme]);

  const selectTheme = (nextTheme: Theme) => {
    setTheme(nextTheme);
    setThemeOpen(false);
  };

  const saveSettings = () => {
    localStorage.setItem("privsynth-auto-refresh", String(autoRefresh));
    localStorage.setItem("privsynth-compact-tables", String(compactTables));
    setSettingsOpen(false);
  };

  const handleSelectExperiment = (expId: string, status: string) => {
    setActiveExperimentId(expId);
    if (["queued", "running", "cancelling"].includes(status)) {
      navigate("run-progress");
    } else {
      navigate("experiments");
    }
  };

  const dark = theme === "dark" || (theme === "system" && systemDark);
  const themeLabel = theme === "system" ? "System" : theme === "dark" ? "Dark" : "Light";
  const breadcrumb =
    route === "datasets" ? "Datasets" : route === "overview" ? "Overview" : "Experiments";

  return (
    <div className={`app-shell ${dark ? "dark" : ""} ${compactTables ? "compact-tables" : ""}`}>
      <Sidebar
        active={route}
        close={() => setMenuOpen(false)}
        navigate={navigate}
        open={menuOpen}
      />
      <div className="app-main">
        <header className="topbar">
          <div className="topbar-left">
            <button
              aria-label="Open navigation"
              className="menu-button"
              onClick={() => setMenuOpen(true)}
            >
              <span />
              <span />
              <span />
            </button>
            <span>Workspace&nbsp;&nbsp;/&nbsp;&nbsp;{breadcrumb}</span>
          </div>
          <div className="topbar-actions">
            <span className="environment">Runs locally</span>
            <div className="topbar-menu">
              <button
                aria-expanded={themeOpen}
                aria-haspopup="menu"
                className={`topbar-action ${themeOpen ? "active" : ""}`}
                onClick={() => setThemeOpen(!themeOpen)}
              >
                <span className={`theme-symbol theme-${theme}`} />
                {themeLabel}
                <span className="chevron" />
              </button>
              {themeOpen && (
                <>
                  <button
                    aria-label="Close theme menu"
                    className="menu-dismiss"
                    onClick={() => setThemeOpen(false)}
                  />
                  <div className="theme-menu" role="menu">
                    <p>Appearance</p>
                    {(["light", "dark", "system"] as Theme[]).map((option) => (
                      <button
                        className={theme === option ? "selected" : ""}
                        key={option}
                        onClick={() => selectTheme(option)}
                        role="menuitemradio"
                      >
                        <span className={`theme-preview preview-${option}`} />
                        <span>
                          <b>{option[0].toUpperCase() + option.slice(1)}</b>
                          <small>
                            {option === "system"
                              ? "Match your device"
                              : `${option[0].toUpperCase() + option.slice(1)} workspace`}
                          </small>
                        </span>
                        <i>{theme === option ? "✓" : ""}</i>
                      </button>
                    ))}
                  </div>
                </>
              )}
            </div>
            <button className="topbar-action settings-action" onClick={() => setSettingsOpen(true)}>
              <span className="settings-symbol" />
              Settings
            </button>
          </div>
        </header>
        <main className="workspace">
          {route === "overview" && (
            <Home navigate={navigate} onSelectExperiment={handleSelectExperiment} />
          )}
          {route === "new-experiment" && (
            <NewExperiment
              onExperimentStarted={(expId) => {
                setActiveExperimentId(expId);
                navigate("run-progress");
              }}
              onSelectDataset={(id) => setSelectedDatasetId(id)}
              selectedDatasetId={selectedDatasetId}
            />
          )}
          {route === "run-progress" && (
            <RunProgress
              experimentId={activeExperimentId}
              navigate={navigate}
              onViewResults={(expId) => {
                setActiveExperimentId(expId);
                navigate("experiments");
              }}
            />
          )}
          {route === "experiments" && (
            <Results
              experimentId={activeExperimentId}
              navigate={navigate}
              onSelectConfig={(cfgId) => setSelectedConfigId(cfgId)}
              onSelectExperiment={handleSelectExperiment}
            />
          )}
          {route === "configuration" && (
            <>
              <Results
                experimentId={activeExperimentId}
                navigate={navigate}
                onSelectConfig={(cfgId) => setSelectedConfigId(cfgId)}
                onSelectExperiment={handleSelectExperiment}
              />
              <Configuration
                configId={selectedConfigId}
                experimentId={activeExperimentId}
                navigate={navigate}
              />
            </>
          )}
          {route === "datasets" && (
            <DatasetProfile
              navigate={navigate}
              onSelectDataset={(id) => setSelectedDatasetId(id)}
              selectedDatasetId={selectedDatasetId}
            />
          )}
          {route === "compare-runs" && (
            <CompareRuns compareIds={compareIds} onChangeCompareIds={setCompareIds} />
          )}
          {route === "attack-validation" && <AttackValidation />}
          {route === "controllers" && <Controllers />}
          {route === "history" && (
            <History
              navigate={navigate}
              onAddCompare={(id) =>
                setCompareIds((prev) =>
                  prev.includes(id) ? prev : [...prev.slice(-2), id],
                )
              }
            />
          )}
          {route === "reports" && (
            <ReportPreview experimentId={activeExperimentId} navigate={navigate} />
          )}
          {route === "methodology" && <Methodology />}
          {route === "dp-lab" && (
            <DpLab
              onViewExperiment={(expId) => {
                setActiveExperimentId(expId);
                navigate("experiments");
              }}
            />
          )}
        </main>
      </div>
      {settingsOpen && (
        <div className="settings-overlay" role="presentation">
          <button
            aria-label="Close settings"
            className="settings-backdrop"
            onClick={() => setSettingsOpen(false)}
          />
          <section
            aria-labelledby="settings-title"
            aria-modal="true"
            className="settings-panel"
            role="dialog"
          >
            <header>
              <div>
                <span>WORKSPACE PREFERENCES</span>
                <h2 id="settings-title">Settings</h2>
                <p>Customize how PrivSynth works for you.</p>
              </div>
              <button aria-label="Close settings" onClick={() => setSettingsOpen(false)}>
                ×
              </button>
            </header>
            <div className="settings-section">
              <h3>Appearance</h3>
              <p>Choose how the workspace looks on this device.</p>
              <div className="settings-theme-grid">
                {(["light", "dark", "system"] as Theme[]).map((option) => (
                  <button
                    className={theme === option ? "selected" : ""}
                    key={option}
                    onClick={() => setTheme(option)}
                  >
                    <span className={`settings-theme-card preview-${option}`} />
                    <b>{option[0].toUpperCase() + option.slice(1)}</b>
                    {theme === option && <i>✓</i>}
                  </button>
                ))}
              </div>
            </div>
            <div className="settings-section">
              <h3>Workspace behavior</h3>
              <label className="setting-row">
                <span>
                  <b>Auto-refresh active runs</b>
                  <small>Keep experiment progress and status tables up to date.</small>
                </span>
                <input
                  checked={autoRefresh}
                  onChange={(event) => setAutoRefresh(event.target.checked)}
                  type="checkbox"
                />
              </label>
              <label className="setting-row">
                <span>
                  <b>Compact data tables</b>
                  <small>Show more rows by reducing table spacing.</small>
                </span>
                <input
                  checked={compactTables}
                  onChange={(event) => setCompactTables(event.target.checked)}
                  type="checkbox"
                />
              </label>
            </div>
            <footer>
              <button className="app-button secondary" onClick={() => setSettingsOpen(false)}>
                Cancel
              </button>
              <button className="app-button" onClick={saveSettings}>
                Save preferences
              </button>
            </footer>
          </section>
        </div>
      )}
    </div>
  );
}
