# PrivSynth Backend API Contract

Base URL (local dev): `http://localhost:8000`
OpenAPI / Swagger UI: `http://localhost:8000/docs`
CORS allowed origins: `http://localhost:5173`, `http://localhost:3000`

## Operating Modes & Storage Separation
- **Mock mode (`MOCK_MODE=1`)**: Returns realistic `EXAMPLE DATA` payloads from `docs/api_examples/*.json` immediately without training models or mutating real experiment files.
- **Storage isolation**:
  - `data/raw/{dataset_id}.csv` — uploaded raw CSV files only.
  - `data/synthetic/{experiment_id}/` — per-config synthetic CSVs (`config_{config_id}.csv`) and the recommended post-processed output (`recommended.csv`).
  - `data/results/{experiment_id}/report.json` — structured experiment reports.
  - `data/privsynth.db` — SQLite (SQLAlchemy) database for `datasets`, `experiments`, `configs`, `audit_logs`, and `settings`.
  - Raw and synthetic files are never stored in the same directory.
- **Experimental Methodology Guarantees**:
  - Nested 6-way stratified split (`split_nested`): `tr` (20%), `aux` (40%), `ho_c` (8%), `ho_f` (8%), `te_c` (12%), `te_f` (12%).
  - Attacker-side encoder `Enc` is fit on `aux` only.
  - Winner selection uses controller partitions (`ho_c`, `te_c`), followed by single confirmation on untouched final partitions (`ho_f`, `te_f`) + shadow MIA.
  - Diffusion model is labeled **Custom Tabular Diffusion Baseline** (not official TabDDPM). No differential privacy guarantees are claimed in Phase 1.

## Standard Progress Payload
All experiment status endpoints return `progress`:
```json
{
  "step": "train_generators",
  "step_index": 2,
  "total_steps": 5,
  "completed_configs": 1,
  "total_configs": 12,
  "eta_seconds": 42.5,
  "message": "Training tvae (ctrl)"
}
```
Ordered pipeline steps (`total_steps = 5`):
1. `split_data`
2. `train_generators`
3. `privacy_attacks`
4. `evaluate`
5. `confirm_winner`

Terminal `step` values: `done`, `cancelled`, `error` (`queued` prior to start).

---

## Implemented Endpoints (Phase 1)

### Health
- **`GET /api/health`** -> `200 OK`
  - Returns service health, DB connectivity, `mock_mode`, `cuda_available`, and `active_experiments`.
  - Example: `docs/api_examples/health.json`

### Datasets
- **`POST /api/datasets`** (`multipart/form-data`: `file` [required `.csv`, max 50 MB], `name` [optional string]) -> `201 Created`
  - Validates `.csv` extension, size <= 50 MB, non-binary UTF-8/CSV parseability (>= 2 rows, >= 2 cols). Stores SHA-256 `file_hash`, dimensions, and detected schema in SQLite; writes raw bytes to `data/raw/{id}.csv`.
  - Errors: `400` invalid CSV/extension, `413` payload > 50 MB.
  - Example: `docs/api_examples/dataset_upload.json`
- **`GET /api/datasets`** (query: `include_deleted: bool = false`) -> `200 OK`
  - Lists registered datasets.
  - Example: `docs/api_examples/datasets_list.json`
- **`GET /api/datasets/{id}/profile`** -> `200 OK`
  - Returns per-column `dtype`, `detected_type`, `effective_type`, `dropped`, `missing_count`, `missing_pct`, `unique_count`, `distribution_summary` (numeric quantiles/mean/std or categorical top values), `duplicate_rows`, and `warnings` (`high_cardinality`, `possible_identifier`, `high_missing`, `duplicate_rows`).
  - Errors: `404` not found, `410` original raw file was deleted.
  - Example: `docs/api_examples/dataset_profile.json`
- **`PATCH /api/datasets/{id}/schema`** (JSON: `{column_types?, drop_columns?, target?}`) -> `200 OK`
  - Persists column type overrides (`numeric` | `categorical`), dropped columns, and target column on the dataset schema.
  - Errors: `400` unknown column or target in `drop_columns`, `404`/`410` missing dataset.
  - Example: `docs/api_examples/dataset_schema.json`
- **`DELETE /api/datasets/{id}`** -> `200 OK`
  - Deletes the original raw CSV from `data/raw/`, marks `raw_deleted=true`, and logs an audit entry.
  - Example: `docs/api_examples/dataset_delete.json`

### Experiments
- **`POST /api/experiments`** -> `201 Created`
  - Body:
    ```json
    {
      "dataset_id": "abc123def456",
      "target": "subscribed",
      "strategy": "adaptive",
      "tau_u": 0.9,
      "tau_p": 0.55,
      "tau_r": 0.6,
      "tau_v": 0.7,
      "budget": 12,
      "seeds": [0],
      "device": "auto",
      "max_rows": 10000
    }
    ```
  - `strategy`: `grid | adaptive | random | tpe_penalty | fixed`
  - `seeds`: integer count (e.g. `2` -> `[0, 1]`) or explicit `list[int]`
  - `device`: `cpu | cuda | auto`
  - Starts background execution and returns experiment metadata with initial `progress`.
  - Errors: `400` invalid target/device/row count, `404`/`410` dataset missing or deleted.
  - Example: `docs/api_examples/experiment_create.json`
- **`GET /api/experiments`** -> `200 OK`
  - Lists all experiments with `status` and `progress`.
  - Example: `docs/api_examples/experiments_list.json`
- **`GET /api/experiments/{id}`** -> `200 OK`
  - Returns experiment `status`, `progress`, `recommended_config_id`, `final_config_id`, and timestamps.
  - Example: `docs/api_examples/experiment_detail.json`
- **`POST /api/experiments/{id}/cancel`** -> `200 OK`
  - Requests cancellation of a queued/running experiment.
  - Example: `docs/api_examples/experiment_cancel.json`
- **`GET /api/experiments/{id}/results`** -> `200 OK`
  - Returns all evaluated `configs` (with `feasible` flags), `recommended` controller winner detail, and `final_confirmation` detail (on untouched final partitions + `shadow_mia`).
  - Example: `docs/api_examples/experiment_results.json`
- **`GET /api/experiments/{id}/configs/{config_id}`** -> `200 OK`
  - Returns full metrics for one configuration: `fidelity`, `utility` (RF & LR TSTR vs TRTR with `auc`, `f1`, `recall`, `pr_auc`, `auc_ratio_tstr_trtr`), `mia` (`distance_mia`, `density_mia`, `classifier_mia` with CIs and `tpr_at_1fpr` + CI), `shadow_mia`, `rare_record_groups` (`common`, `moderate`, `rare` with `n_members`, `n_nonmembers`, `auc`, `ci`), per-column `validity`, and `near_dup_rate`.
  - Example: `docs/api_examples/config_detail.json`
- **`GET /api/experiments/{id}/synthetic.csv`** -> `200 OK` (`text/csv`)
  - Downloads ONLY the recommended configuration's post-processed synthetic dataset (`data/synthetic/{id}/recommended.csv`), never real data.
  - Errors: `404` experiment/recommendation missing, `409` experiment not finished.
  - Example: `docs/api_examples/synthetic_sample.csv`
- **`GET /api/experiments/{id}/report.json`** -> `200 OK`
  - Returns structured experiment report JSON including dataset metadata, thresholds, configs, `recommended`, `final_confirmation`, and limitations.
  - Example: `docs/api_examples/experiment_report.json`

### Runs, Comparison, Validation & Reference
- **`GET /api/runs`** (query: `dataset?`, `strategy?`, `stage?`, `generator?`, `seed?`, `page=1`, `page_size=50`) -> `200 OK`
  - Paginated, filterable view of `results/runs.csv`.
  - Example: `docs/api_examples/runs_list.json`
- **`GET /api/runs.csv`** -> `200 OK` (`text/csv`)
  - Exports `results/runs.csv`.
- **`POST /api/compare`** (JSON: `{"ids": ["id1", "id2"]}`, 2-3 run IDs or config IDs) -> `200 OK`
  - Side-by-side metrics with `winners` flagging the better ID(s) per metric and `directions` (`higher` / `lower`).
  - Example: `docs/api_examples/compare.json`
- **`GET /api/attack-validation`** -> `200 OK`
  - Latest E2 `attack_validation` results from `results/validation.json` (AUC, bootstrap CI, and 95th-percentile permutation null per noise level).
  - Example: `docs/api_examples/attack_validation.json`
- **`GET /api/controller-comparison`** -> `200 OK`
  - Latest E5 controller comparison from `results/validation.json` (`fixed`, `random`, `tpe_penalty`, `adaptive`: `found_rate`, `final_feasible_rate`, `mean_final_utility_when_feasible`, `n_seeds`, plus `rows`).
  - Example: `docs/api_examples/controller_comparison.json`
- **`GET /api/methodology`** -> `200 OK`
  - Static JSON describing models, threat model, `split_nested` partition diagram data, metric definitions, and limitations.
  - Example: `docs/api_examples/methodology.json`
- **`GET /api/settings`** & **`PUT /api/settings`** -> `200 OK`
  - Reads/updates default `tau_u`, `tau_p`, `tau_r`, `tau_v`, `seeds`, `budget`, and `device` persisted in SQLite.
  - Example: `docs/api_examples/settings.json`

### Legacy Compatibility (`static/index.html`)
- **`GET /`** -> `200 OK` (`text/html`) serves `static/index.html`.
- **`POST /api/run`** (`multipart/form-data`: `file`, `target`, `min_utility`, `max_risk`) -> `200 OK` `{"id": "..."}`
- **`GET /api/results/{id}`** -> `200 OK` returns `results/{id}.json` (`status: "running" | "done" | "error"`).
  - Example: `docs/api_examples/legacy_result.json`

### Phase 2 & 3 Endpoints (Implemented)
- **`GET /api/experiments/{id}/report.pdf`** -> `200 OK` (`application/pdf`)
  - Streams a generated PDF experiment report with metadata, executive summary, configuration table, and limitations.
- **`POST /api/dp-experiments`** -> `201 Created` (`ExperimentSummary`)
  - Body (`DPExperimentCreateRequest`): `dataset_id`, `target`, `noise_multipliers`, `max_grad_norm`, `delta`, `epochs`, `batch_size`, `hidden`, `tau_u`, `tau_p`, `tau_r`, `tau_v`, `seeds`, `device`, `max_rows`.
  - Runs `DPDiffusionGen` (`dp_sgd`) with per-sample L2 clipping and verified Subsampled Gaussian RDP accounting (`privacy_budget` attached to each config in `results` and `multi_seed_summary`).
- **`GET /api/audit`** -> `200 OK`
  - Query params: `limit`, `offset`, `action`, `dataset_id`, `experiment_id`. Returns paginated audit log events.
- **`GET /api/auth/status`**, **`POST /api/auth/token`**, **`POST /api/auth/refresh`** -> `200 OK`
  - Optional HS256 JWT authentication (disabled by default; enable via `PRIVSYNTH_AUTH_ENABLED=1` and `PRIVSYNTH_AUTH_SECRET`).
- **Multi-seed aggregation (`multi_seed_summary`)**:
  - `GET /api/experiments/{id}/results` and `report.json` include `multi_seed_summary` with `n_seeds`, `feasible_rate`, `utility_mean`/`std`, `privacy_risk_mean`/`std`, `rare_auc_mean`/`std`, `validity_mean`, `fidelity_mean`, and `privacy_budget`.

---

## Not Implemented Endpoints (HTTP 501)
- **`POST /api/tabddpm`** — **not implemented** (requires installing official `tab_ddpm` / `synthcity` package; Custom Tabular Diffusion Baseline label is preserved).
