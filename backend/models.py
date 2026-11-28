from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class DatasetRecord(Base):
    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    rows: Mapped[int] = mapped_column(Integer, nullable=False)
    cols: Mapped[int] = mapped_column(Integer, nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_path: Mapped[str] = mapped_column(Text, nullable=False)
    schema_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    raw_deleted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class ExperimentRecord(Base):
    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(32), ForeignKey("datasets.id"), nullable=False)
    target: Mapped[str] = mapped_column(String(255), nullable=False)
    experiment_type: Mapped[str] = mapped_column(String(32), nullable=False, default="classification")
    strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    tau_u: Mapped[float] = mapped_column(Float, nullable=False, default=0.9)
    tau_p: Mapped[float] = mapped_column(Float, nullable=False, default=0.55)
    tau_r: Mapped[float] = mapped_column(Float, nullable=False, default=0.6)
    tau_v: Mapped[float] = mapped_column(Float, nullable=False, default=0.7)
    budget: Mapped[int] = mapped_column(Integer, nullable=False, default=12)
    seeds_json: Mapped[str] = mapped_column(Text, nullable=False, default="[0]")
    device: Mapped[str] = mapped_column(String(16), nullable=False, default="auto")
    max_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=10000)
    progress_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    recommended_config_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    final_config_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    synthetic_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    report_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ConfigRecord(Base):
    __tablename__ = "configs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(String(32), ForeignKey("experiments.id"), nullable=False, index=True)
    seed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    params_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    stage: Mapped[str] = mapped_column(String(16), nullable=False, default="ctrl")
    strategy: Mapped[str] = mapped_column(String(64), nullable=False, default="-")
    feasible: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    utility_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    privacy_risk: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    rare_auc: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    validity_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    fidelity_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    near_dup_rate: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    synthetic_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class AuditLogRecord(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    user: Mapped[str] = mapped_column(String(128), nullable=False, default="local-dev")
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    experiment_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    details: Mapped[str] = mapped_column(Text, nullable=False, default="{}")


class SettingRecord(Base):
    __tablename__ = "settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
