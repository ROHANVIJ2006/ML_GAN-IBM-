"""Audit-log router: GET /api/audit.

Returns a paginated list of audit events. Each event records:
  - timestamp, user, action, dataset_id, experiment_id, details (JSON)

Actions currently emitted:
  upload_dataset, delete_dataset_raw, start_experiment, cancel_experiment,
  patch_dataset_schema

Query params:
  limit   (default 50, max 500)
  offset  (default 0)
  action  (optional filter)
  dataset_id  (optional filter)
  experiment_id  (optional filter)
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import is_mock_mode
from ..db import get_db
from ..mock_data import load_example
from ..models import AuditLogRecord

router = APIRouter(prefix="/api", tags=["audit"])


class AuditEntry(BaseModel):
    id: int
    timestamp: str
    user: str
    action: str
    dataset_id: str | None
    experiment_id: str | None
    details: dict


class AuditListResponse(BaseModel):
    items: list[AuditEntry]
    total: int
    limit: int
    offset: int


@router.get("/audit", response_model=AuditListResponse)
def list_audit_events(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    action: str | None = Query(None),
    dataset_id: str | None = Query(None),
    experiment_id: str | None = Query(None),
    db: Session = Depends(get_db),
):
    if is_mock_mode():
        # Return a sensible stub in mock mode
        stub = {
            "items": [
                {
                    "id": 1,
                    "timestamp": "2026-11-28T10:00:00+00:00",
                    "user": "local-dev",
                    "action": "upload_dataset",
                    "dataset_id": "demo123",
                    "experiment_id": None,
                    "details": {"name": "demo_bank.csv", "rows": 600},
                },
                {
                    "id": 2,
                    "timestamp": "2026-11-28T10:01:00+00:00",
                    "user": "local-dev",
                    "action": "start_experiment",
                    "dataset_id": "demo123",
                    "experiment_id": "exp123",
                    "details": {"strategy": "grid", "seeds": [0]},
                },
            ],
            "total": 2,
            "limit": limit,
            "offset": offset,
        }
        return stub

    from sqlalchemy import func
    q = select(AuditLogRecord).order_by(AuditLogRecord.timestamp.desc())
    if action:
        q = q.where(AuditLogRecord.action == action)
    if dataset_id:
        q = q.where(AuditLogRecord.dataset_id == dataset_id)
    if experiment_id:
        q = q.where(AuditLogRecord.experiment_id == experiment_id)

    count_q = select(func.count()).select_from(AuditLogRecord)
    if action:
        count_q = count_q.where(AuditLogRecord.action == action)
    if dataset_id:
        count_q = count_q.where(AuditLogRecord.dataset_id == dataset_id)
    if experiment_id:
        count_q = count_q.where(AuditLogRecord.experiment_id == experiment_id)
    total = db.scalar(count_q) or 0

    rows = db.scalars(q.offset(offset).limit(limit)).all()
    import json
    items = []
    for r in rows:
        try:
            details = json.loads(r.details or "{}")
        except Exception:
            details = {}
        items.append(AuditEntry(
            id=r.id,
            timestamp=r.timestamp.isoformat(),
            user=r.user,
            action=r.action,
            dataset_id=r.dataset_id,
            experiment_id=r.experiment_id,
            details=details,
        ))
    return AuditListResponse(items=items, total=total, limit=limit, offset=offset)
