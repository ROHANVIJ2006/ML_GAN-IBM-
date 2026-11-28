from __future__ import annotations

import hashlib
import io
import json
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import MAX_UPLOAD_BYTES, get_paths
from ..models import AuditLogRecord, DatasetRecord, utcnow

_ID_COL_PATTERN = re.compile(r"(^id$|_id$|^uuid$|email|phone|ssn|passport|account_no|customer_id)", re.IGNORECASE)


def _detect_col_type(series: pd.Series) -> str:
    if (
        pd.api.types.is_string_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or series.nunique(dropna=True) <= 10
    ):
        return "categorical"
    return "numeric"


def _parse_schema(record: DatasetRecord) -> dict[str, Any]:
    try:
        data = json.loads(record.schema_json or "{}")
    except json.JSONDecodeError:
        data = {}
    return {
        "detected_types": data.get("detected_types", {}),
        "column_types": data.get("column_types", {}),
        "drop_columns": data.get("drop_columns", []),
        "target": data.get("target"),
    }


def _to_summary(record: DatasetRecord) -> dict[str, Any]:
    schema = _parse_schema(record)
    return {
        "id": record.id,
        "name": record.name,
        "filename": record.filename,
        "file_hash": record.file_hash,
        "rows": record.rows,
        "cols": record.cols,
        "size_bytes": record.size_bytes,
        "target": schema.get("target"),
        "raw_deleted": record.raw_deleted,
        "created_at": record.created_at.isoformat(),
    }


def _log_audit(db: Session, action: str, dataset_id: str | None = None, experiment_id: str | None = None, details: dict[str, Any] | None = None) -> None:
    db.add(AuditLogRecord(action=action, dataset_id=dataset_id, experiment_id=experiment_id, details=json.dumps(details or {})))


async def upload_dataset(db: Session, file: UploadFile, name: str | None = None) -> dict[str, Any]:
    safe_name = Path(file.filename or "").name
    if not safe_name or not safe_name.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"CSV file exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if not raw_bytes or b"\x00" in raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty or contains binary null bytes.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV content: {exc}") from exc

    if df.empty or len(df) < 2 or len(df.columns) < 2:
        raise HTTPException(status_code=400, detail="CSV must contain at least 2 rows and 2 columns.")

    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    paths = get_paths()

    existing = db.execute(
        select(DatasetRecord).where(
            DatasetRecord.file_hash == file_hash,
            DatasetRecord.raw_deleted == False,  # noqa: E712
        )
    ).scalar_one_or_none()
    if existing is not None and (paths.raw_dir / f"{existing.id}.csv").exists():
        return _to_summary(existing)

    dataset_id = uuid.uuid4().hex[:12]
    raw_path = paths.raw_dir / f"{dataset_id}.csv"
    raw_path.write_bytes(raw_bytes)

    detected_types = {str(col): _detect_col_type(df[col]) for col in df.columns}
    schema = {"detected_types": detected_types, "column_types": {}, "drop_columns": [], "target": None}
    display_name = (name or Path(safe_name).stem).strip() or dataset_id

    record = DatasetRecord(
        id=dataset_id,
        name=display_name,
        filename=safe_name,
        file_hash=file_hash,
        rows=int(len(df)),
        cols=int(len(df.columns)),
        size_bytes=int(len(raw_bytes)),
        raw_path=str(raw_path),
        schema_json=json.dumps(schema),
    )
    db.add(record)
    _log_audit(db, "upload_dataset", dataset_id=dataset_id, details={"filename": safe_name, "rows": len(df), "cols": len(df.columns)})
    db.commit()
    db.refresh(record)
    return _to_summary(record)


def list_datasets(db: Session, include_deleted: bool = False) -> dict[str, Any]:
    stmt = select(DatasetRecord).order_by(DatasetRecord.created_at.desc())
    if not include_deleted:
        stmt = stmt.where(DatasetRecord.raw_deleted.is_(False))
    rows = db.scalars(stmt).all()
    items = [_to_summary(r) for r in rows]
    return {"items": items, "total": len(items)}


def get_dataset_record(db: Session, dataset_id: str, require_raw: bool = False) -> DatasetRecord:
    record = db.get(DatasetRecord, dataset_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    if require_raw and (record.raw_deleted or not Path(record.raw_path).exists()):
        raise HTTPException(status_code=410, detail=f"Original raw data for dataset '{dataset_id}' has been deleted.")
    return record


def profile_dataset(db: Session, dataset_id: str) -> dict[str, Any]:
    record = get_dataset_record(db, dataset_id, require_raw=True)
    df = pd.read_csv(record.raw_path, sep=None, engine="python")
    schema = _parse_schema(record)
    overrides = schema["column_types"]
    dropped = set(schema["drop_columns"])
    n_rows = max(1, len(df))
    duplicate_rows = int(df.duplicated().sum())

    columns: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if duplicate_rows > 0:
        warnings.append({
            "code": "duplicate_rows",
            "column": None,
            "severity": "warning",
            "message": f"Dataset contains {duplicate_rows} duplicate row(s); load_csv deduplicates before splitting.",
        })

    for col in df.columns:
        col_name = str(col)
        s = df[col]
        detected_type = _detect_col_type(s)
        effective_type = overrides.get(col_name, detected_type)
        missing_count = int(s.isna().sum())
        missing_pct = round(100.0 * missing_count / n_rows, 2)
        unique_count = int(s.nunique(dropna=True))

        if effective_type == "numeric" and pd.api.types.is_numeric_dtype(s):
            clean = s.dropna().astype(float)
            if len(clean) > 0:
                summary = {
                    "kind": "numeric",
                    "min": float(clean.min()),
                    "max": float(clean.max()),
                    "mean": float(clean.mean()),
                    "std": float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
                    "q25": float(np.percentile(clean, 25)),
                    "median": float(np.percentile(clean, 50)),
                    "q75": float(np.percentile(clean, 75)),
                }
            else:
                summary = {"kind": "numeric", "min": None, "max": None, "mean": None, "std": None, "q25": None, "median": None, "q75": None}
        else:
            vc = s.fillna("<MISSING>").astype(str).value_counts().head(10)
            summary = {
                "kind": "categorical",
                "top_values": [{"value": str(k), "count": int(v), "pct": round(100.0 * int(v) / n_rows, 2)} for k, v in vc.items()],
            }

        columns.append({
            "name": col_name,
            "dtype": str(s.dtype),
            "detected_type": detected_type,
            "effective_type": effective_type,
            "dropped": col_name in dropped,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
            "distribution_summary": summary,
        })

        if effective_type == "categorical" and (unique_count > 50 or (n_rows >= 20 and unique_count / n_rows > 0.5)):
            warnings.append({
                "code": "high_cardinality",
                "column": col_name,
                "severity": "warning",
                "message": f"Column '{col_name}' has high cardinality ({unique_count} unique values across {len(df)} rows).",
            })
        if _ID_COL_PATTERN.search(col_name) or (len(df) >= 20 and unique_count == len(df)):
            warnings.append({
                "code": "possible_identifier",
                "column": col_name,
                "severity": "warning",
                "message": f"Column '{col_name}' looks like a unique identifier and may need to be dropped.",
            })
        if missing_pct > 20.0:
            warnings.append({
                "code": "high_missing",
                "column": col_name,
                "severity": "info",
                "message": f"Column '{col_name}' has {missing_pct}% missing values.",
            })

    return {
        "dataset_id": record.id,
        "name": record.name,
        "rows": record.rows,
        "cols": record.cols,
        "file_hash": record.file_hash,
        "duplicate_rows": duplicate_rows,
        "target": schema.get("target"),
        "dropped_columns": sorted(dropped),
        "columns": columns,
        "warnings": warnings,
    }


def patch_dataset_schema(db: Session, dataset_id: str, column_types: dict[str, str] | None, drop_columns: list[str] | None, target: str | None) -> dict[str, Any]:
    record = get_dataset_record(db, dataset_id, require_raw=True)
    df_cols = set(pd.read_csv(record.raw_path, sep=None, engine="python", nrows=5).columns.astype(str))
    schema = _parse_schema(record)

    if column_types is not None:
        bad = [c for c in column_types if c not in df_cols]
        if bad:
            raise HTTPException(status_code=400, detail=f"Unknown columns in column_types: {bad}")
        merged = dict(schema["column_types"])
        merged.update(column_types)
        schema["column_types"] = merged

    if drop_columns is not None:
        bad = [c for c in drop_columns if c not in df_cols]
        if bad:
            raise HTTPException(status_code=400, detail=f"Unknown columns in drop_columns: {bad}")
        schema["drop_columns"] = list(dict.fromkeys(drop_columns))

    if target is not None:
        if target not in df_cols:
            raise HTTPException(status_code=400, detail=f"Target column '{target}' not found in dataset.")
        schema["target"] = target

    if schema.get("target") and schema["target"] in schema["drop_columns"]:
        raise HTTPException(status_code=400, detail=f"Target column '{schema['target']}' cannot also be in drop_columns.")

    record.schema_json = json.dumps(schema)
    _log_audit(db, "update_schema", dataset_id=dataset_id, details={"target": schema.get("target"), "drop_columns": schema["drop_columns"]})
    db.commit()
    return {
        "dataset_id": record.id,
        "target": schema.get("target"),
        "column_types": schema["column_types"],
        "drop_columns": schema["drop_columns"],
    }


def delete_dataset_raw(db: Session, dataset_id: str) -> dict[str, Any]:
    record = get_dataset_record(db, dataset_id, require_raw=False)
    raw_file = Path(record.raw_path)
    if raw_file.exists():
        raw_file.unlink()
    record.raw_deleted = True
    record.deleted_at = utcnow()
    _log_audit(db, "delete_dataset", dataset_id=dataset_id, details={"filename": record.filename})
    db.commit()
    return {"id": record.id, "deleted": True, "message": "Original raw data deleted and audit logged."}
