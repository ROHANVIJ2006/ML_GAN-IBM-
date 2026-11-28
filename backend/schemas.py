from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str
    db_ok: bool
    mock_mode: bool
    cuda_available: bool
    active_experiments: int


class ProgressSchema(BaseModel):
    step: Literal["queued", "split_data", "train_generators", "privacy_attacks", "evaluate", "confirm_winner", "done", "cancelled", "error"]
    step_index: int
    total_steps: int
    completed_configs: int
    total_configs: int
    eta_seconds: float | None = None
    message: str


class DatasetSummary(BaseModel):
    id: str
    name: str
    filename: str
    file_hash: str
    rows: int
    cols: int
    size_bytes: int
    target: str | None = None
    raw_deleted: bool = False
    created_at: str


class DatasetListResponse(BaseModel):
    items: list[DatasetSummary]
    total: int


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    detected_type: Literal["numeric", "categorical"]
    effective_type: Literal["numeric", "categorical"]
    dropped: bool = False
    missing_count: int
    missing_pct: float
    unique_count: int
    distribution_summary: dict[str, Any]


class ProfileWarning(BaseModel):
    code: str
    column: str | None = None
    severity: Literal["info", "warning"]
    message: str


class DatasetProfileResponse(BaseModel):
    dataset_id: str
    name: str
    rows: int
    cols: int
    file_hash: str
    duplicate_rows: int
    target: str | None = None
    dropped_columns: list[str]
    columns: list[ColumnProfile]
    warnings: list[ProfileWarning]


class DatasetSchemaPatchRequest(BaseModel):
    column_types: dict[str, Literal["numeric", "categorical"]] | None = None
    drop_columns: list[str] | None = None
    target: str | None = None


class DatasetSchemaResponse(BaseModel):
    dataset_id: str
    target: str | None = None
    column_types: dict[str, str]
    drop_columns: list[str]


class DatasetDeleteResponse(BaseModel):
    id: str
    deleted: bool
    message: str


class ExperimentCreateRequest(BaseModel):
    dataset_id: str
    target: str | None = None
    experiment_type: Literal["classification", "regression", "unsupervised"] = "classification"
    strategy: Literal["grid", "adaptive", "random", "tpe_penalty", "fixed"] = "adaptive"
    tau_u: float = Field(default=0.9, ge=0.0, le=2.0)
    tau_p: float = Field(default=0.55, ge=0.0, le=1.0)
    tau_r: float = Field(default=0.6, ge=0.0, le=1.0)
    tau_v: float = Field(default=0.7, ge=0.0, le=1.0)
    budget: int = Field(default=12, ge=1, le=200)
    seeds: int | list[int] = Field(default=[0])
    device: Literal["cpu", "cuda", "auto"] = "auto"
    max_rows: int = Field(default=10000, ge=50, le=500000)


class DPExperimentCreateRequest(BaseModel):
    dataset_id: str
    target: str | None = None
    experiment_type: Literal["classification", "regression", "unsupervised"] = "classification"
    noise_multipliers: list[float] = Field(default=[1.1], min_length=1, max_length=10)
    max_grad_norm: float = Field(default=1.0, gt=0.0, le=20.0)
    delta: float = Field(default=1e-5, gt=0.0, lt=1.0)
    epochs: int = Field(default=20, ge=1, le=200)
    batch_size: int = Field(default=128, ge=16, le=2048)
    hidden: int = Field(default=128, ge=32, le=512)
    tau_u: float = Field(default=0.6, ge=0.0, le=2.0)
    tau_p: float = Field(default=0.65, ge=0.0, le=1.0)
    tau_r: float = Field(default=0.7, ge=0.0, le=1.0)
    tau_v: float = Field(default=0.6, ge=0.0, le=1.0)
    seeds: int | list[int] = Field(default=[0])
    device: Literal["cpu", "cuda", "auto"] = "auto"
    max_rows: int = Field(default=10000, ge=50, le=500000)


class ExperimentSummary(BaseModel):
    id: str
    dataset_id: str
    target: str
    experiment_type: str = "classification"
    strategy: str
    status: str
    tau_u: float
    tau_p: float
    tau_r: float
    tau_v: float
    budget: int
    seeds: list[int]
    device: str
    max_rows: int
    progress: ProgressSchema
    recommended_config_id: str | None = None
    final_config_id: str | None = None
    error_message: str | None = None
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None


class ExperimentListResponse(BaseModel):
    items: list[ExperimentSummary]
    total: int


class ExperimentCancelResponse(BaseModel):
    id: str
    status: str
    message: str


class ConfigSummary(BaseModel):
    id: str
    experiment_id: str
    seed: int
    model: str
    params: dict[str, Any]
    stage: str
    strategy: str
    feasible: bool
    seconds: float
    utility: float
    privacy_risk: float
    rare_auc: float
    validity: float
    fidelity: float
    near_dup_rate: float
    privacy_budget: dict[str, Any] | None = None


class MultiSeedAggregate(BaseModel):
    model: str
    params: dict[str, Any]
    n_seeds: int
    n_runs: int
    seeds: list[int]
    feasible_rate: float
    utility_mean: float
    utility_std: float
    privacy_risk_mean: float
    privacy_risk_std: float
    rare_auc_mean: float
    rare_auc_std: float
    validity_mean: float
    fidelity_mean: float
    privacy_budget: dict[str, Any] | None = None


class ExperimentResultsResponse(BaseModel):
    experiment_id: str
    status: str
    configs: list[ConfigSummary]
    recommended: dict[str, Any] | None = None
    final_confirmation: dict[str, Any] | None = None
    multi_seed_summary: list[MultiSeedAggregate] = Field(default_factory=list)


class ConfigDetailResponse(BaseModel):
    id: str
    experiment_id: str
    seed: int
    model: str
    params: dict[str, Any]
    stage: str
    strategy: str
    feasible: bool
    seconds: float
    fidelity: dict[str, Any]
    utility: dict[str, Any]
    mia: dict[str, Any]
    privacy_risk: float
    shadow_mia: dict[str, Any] | None = None
    rare_record_groups: dict[str, Any]
    rare_auc: float
    validity: dict[str, Any]
    near_dup_rate: float
    privacy_budget: dict[str, Any] | None = None


class ExperimentReportResponse(BaseModel):
    experiment_id: str
    generated_at: str
    dataset: dict[str, Any]
    settings: dict[str, Any]
    total_configs: int
    feasible_configs: int
    recommended: dict[str, Any] | None = None
    final_confirmation: dict[str, Any] | None = None
    configs: list[ConfigSummary]
    multi_seed_summary: list[MultiSeedAggregate] = Field(default_factory=list)
    limitations: list[str]


class RunsListResponse(BaseModel):
    items: list[dict[str, Any]]
    total: int
    page: int
    page_size: int
    total_pages: int


class CompareRequest(BaseModel):
    ids: list[str] = Field(..., min_length=2, max_length=3)


class CompareResponse(BaseModel):
    items: list[dict[str, Any]]
    winners: dict[str, list[str]]
    directions: dict[str, str]


class SettingsPayload(BaseModel):
    tau_u: float = Field(default=0.9, ge=0.0, le=2.0)
    tau_p: float = Field(default=0.55, ge=0.0, le=1.0)
    tau_r: float = Field(default=0.6, ge=0.0, le=1.0)
    tau_v: float = Field(default=0.7, ge=0.0, le=1.0)
    seeds: list[int] = Field(default=[0])
    budget: int = Field(default=12, ge=1, le=200)
    device: Literal["cpu", "cuda", "auto"] = "auto"


class NotImplementedDetail(BaseModel):
    detail: str
    status: str = "not implemented"
    planned_phase: str
