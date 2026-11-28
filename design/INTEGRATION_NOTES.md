# Frontend-to-Backend Integration Notes (Step 1 Audit)

> **Location note**: The Figma Make export was placed in `PrivSynth/design/` (rather than `frontend/`). All paths below refer to `PrivSynth/design/src/`.
> **API configuration**: Use `VITE_API_BASE_URL` in `.env` (default `http://localhost:8000`) and add a Vite dev proxy (`/api` -> `http://localhost:8000`) in `vite.config.ts` as an alternative.

## Hardcoded / Mock Data Found in `design/src/App.tsx`
1. `Home` (`overview`, lines 219–306): hardcoded `metrics` array (`"10"`, `"0.941"`, `"0.538"`, `"3"`) and `experiments` constant (`EXP-0249`..`EXP-0240`).
2. `NewExperiment` (`new-experiment`, lines 308–404): hardcoded `hospital_readmissions.csv` file row, hardcoded `readmitted_30d` select option, static CSS slider tracks (not interactive `<input type="range">`), hardcoded summary (`Adaptive`, `24 configurations`, `Seed 42`, `50 / 20 / 15 / 15%`), `"500 MB"` limit text (backend enforces 50 MB), `"All processing is isolated to your workspace."`
3. `RunProgress` (`run-progress`, lines 406–476): hardcoded `EXP-0248`, `"14 of 24 configurations evaluated"`, `"About 3 min remaining"`, static 5-step progress (`index < 3`), hardcoded 5-row table.
4. `Results` & `ScatterPlot` (`experiments`, lines 478–620): hardcoded `configRows`, static SVG `ScatterPlot` dots + static tooltip (`CTGAN`), hardcoded `EXP-0248` metadata, hardcoded `CTGAN` recommendation table (`0.934` / `0.928`), `Download report (PDF)` button (backend returns 501 until Phase 2).
5. `Configuration` drawer (`configuration`, lines 622–680): hardcoded `CTGAN-03`, hardcoded KS/TVD/CorrDiff, hardcoded RF/LR TRTR vs TSTR table (note: line 675 says `TSTR / TRTR F1 ratio` while backend computes `auc_ratio_tstr_trtr`), un-wired tabs (`Quality`, `Privacy`, `Rare records`, `Validity`).
6. `DatasetProfile` (`datasets`, lines 682–752): hardcoded 8-row `hospital_readmissions.csv` table, hardcoded strip (`24,800`, `18`, `76 · 0.31%`, `1,840 · 0.41%`), hardcoded `patient_id` warning and checkbox.
7. `CompareRuns` (`compare-runs`, lines 754–849): hardcoded `EXP-0248`, `EXP-0247`, `EXP-0244` cards, static SVG compare scatter plot.
8. `AttackValidation` (`attack-validation`, lines 851–931): hardcoded `3 / 5 noise levels detected`, static SVG chart (`/assets/775a8.svg`, `081b7.svg`, `77d7d.svg`).
9. `Controllers` (`controllers`, lines 933–989): hardcoded `strategies` array (`Fixed`, `Random search`, `Standard Optuna`, `Adaptive (ours)`), hardcoded `n = 20 seeds`, `hospital_readmissions.csv`, `Budget 24`.
10. `History` (`history`, lines 991–1105): hardcoded `historyRows` (`EXP-0248`..`EXP-0241`), un-wired search input and filter selects.
11. `ReportPreview` (`reports`, lines 1107–1179): hardcoded `EXP-0248` narrative sections and `Meridian Health · hospital_readmissions.csv · 28 November 2026`.
12. `Methodology` (`methodology`, lines 1181–1258): hardcoded partition sizes (`50% / 20% / 15% / 15%`) which **mismatch** the real backend `split_nested` (`20% tr / 40% aux / 8% ho_c / 8% ho_f / 12% te_c / 12% te_f`).
13. `DpLab` (`dp-lab`, lines 1260–1336): static preview + illustrative SVGs (backend `POST /api/dp-experiments` returns `501`).
14. `Sidebar` & `App` shell (lines 185–216, 1456–1596): hardcoded `"Meridian Health"`, `"Isolated environment"` badge (line 1457), non-persisted `Research workspace` dropdown in Settings modal.

---

## Screen -> Endpoint Mapping & Field Gaps

| Screen / Route | Backend Endpoint(s) | Fields Used | Missing / Mismatched Fields |
| :--- | :--- | :--- | :--- |
| `overview` (`Home`) | `GET /api/experiments`, `GET /api/datasets`, `GET /api/runs` | Experiment counts by status, best feasible utility, lowest attack AUC, dataset count, recent experiments list | No `"healthcare / financial"` domain tags on datasets (`DatasetSummary` has name/rows/cols); use real dataset filenames/counts instead. |
| `new-experiment` | `POST /api/datasets`, `GET /api/datasets/{id}/profile`, `GET /api/settings`, `POST /api/experiments` | Uploaded `id`, `rows`, `cols`, `columns[].name`, `target`, `tau_u`, `tau_p`, `tau_r`, `strategy`, `budget`, `seeds`, `device`, `max_rows` | UI lacks sliders/inputs for `tau_v`, `strategy`, `budget`, `seeds`, `device`, `max_rows` (currently static text); UI says `500 MB` but backend max is `50 MB`. |
| `run-progress` | `GET /api/experiments/{id}`, `GET /api/experiments/{id}/results`, `POST /api/experiments/{id}/cancel` | `status`, `progress.{step, step_index, total_steps, completed_configs, total_configs, eta_seconds, message}`, `configs[]` | Backend `ExperimentSummary` does not include `elapsed_seconds` directly (compute client-side from `started_at`). |
| `experiments` (`Results`) | `GET /api/experiments/{id}/results`, `GET /api/experiments/{id}/synthetic.csv`, `GET /api/experiments/{id}/report.pdf` (501) | `configs[]` (`model`, `params`, `utility`, `fidelity`, `privacy_risk`, `rare_auc`, `validity`, `near_dup_rate`, `feasible`), `recommended`, `final_confirmation` | UI table shows `Distance AUC`, `Density AUC`, `Classifier AUC` columns per row, while `ConfigSummary` only has aggregate `privacy_risk` (fetch `configs/{config_id}` or enrich `ConfigSummary`); `report.pdf` is `501` (show disabled/"Coming soon"); UI lacks `"Failed on"` column (derive from `tau_u/p/r/v`). |
| `configuration` (Drawer) | `GET /api/experiments/{id}/configs/{config_id}` | `fidelity.{ks, tvd, corr_diff}`, `utility.{rf, lr}.{real, syn}.{f1, recall, pr_auc, auc_ratio_tstr_trtr}`, `mia.*`, `shadow_mia`, `rare_record_groups`, `validity` | UI note says `TSTR / TRTR F1 ratio`; backend uses `auc_ratio_tstr_trtr` (ROC-AUC ratio). Update UI copy to match backend. |
| `datasets` (`DatasetProfile`) | `GET /api/datasets`, `GET /api/datasets/{id}/profile`, `PATCH /api/datasets/{id}/schema`, `DELETE /api/datasets/{id}` | `columns[]` (`name`, `effective_type`, `missing_pct`, `unique_count`, `distribution_summary`, `dropped`), `duplicate_rows`, `warnings[]` | Distribution sparklines: derive simple bar/quantile summary from `distribution_summary`. |
| `compare-runs` | `POST /api/compare` (with `ids` from `GET /api/runs` or experiment configs) | `items[]` (`id`, `generator`, `strategy`, `utility`, `fidelity`, `overall_mia_auc`, `rare_mia_auc`, `validity_raw`, `seconds`), `winners`, `directions` | `CompareResponse` has `overall_mia_auc` (worst-case), not individual `distance/density/classifier` AUCs when comparing `runs.csv` rows. |
| `attack-validation` | `GET /api/attack-validation` | `attack_validation[]` (`noise`, `auc`, `ci`, `null95`, `detected`) | Backend has no `POST /api/attack-validation/run` trigger yet (Re-run button should refetch or be disabled with note). |
| `controllers` | `GET /api/controller-comparison` | `summary.{fixed, random, tpe_penalty, adaptive}.{found_rate, final_feasible_rate, mean_final_utility_when_feasible, n_seeds}` | Backend `summary` does not include `mean_seconds` or `± pp` CI per strategy (compute `mean_seconds` if needed or omit CI). |
| `history` | `GET /api/runs`, `GET /api/runs.csv` | `items[]` (`run_id`, `dataset`, `generator`, `strategy`, `seed`, `utility`, `overall_mia_auc`, `rare_mia_auc`, `validity_raw`, `seconds`), `total`, `page` | `runs.csv` rows do not have `experiment_id` to navigate directly to `Results` (link to `Compare` or inspect row). |
| `reports` | `GET /api/experiments/{id}/report.json`, `GET /api/experiments/{id}/report.pdf` (501) | `dataset`, `settings`, `recommended`, `final_confirmation`, `configs`, `limitations` | `report.pdf` returns `501` until Phase 2; `Download PDF` should show `"Coming soon (Phase 2)"` or export `report.json`. |
| `methodology` | `GET /api/methodology` | `models`, `threat_model`, `partitions`, `metrics`, `limitations` | Hardcoded UI shows `50/20/15/15%` split; update from `GET /api/methodology` (`20/40/8/8/12/12%` `split_nested`). |
| `dp-lab` | `POST /api/dp-experiments` (501) | Returns HTTP `501` | Keep disabled / `"Coming soon"` state; do not fake DP metrics. |
