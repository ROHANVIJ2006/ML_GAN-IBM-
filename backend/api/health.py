from __future__ import annotations

import torch
from fastapi import APIRouter, Depends
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from ..config import is_mock_mode
from ..db import get_db
from ..mock_data import load_example
from ..models import ExperimentRecord
from ..schemas import HealthResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)):
    if is_mock_mode():
        data = dict(load_example("health.json"))
        data["mock_mode"] = True
        return data
    db.execute(text("SELECT 1"))
    active = db.scalar(
        select(func.count()).select_from(ExperimentRecord).where(ExperimentRecord.status.in_(["queued", "running", "cancelling"]))
    ) or 0
    return {
        "status": "ok",
        "version": "1.0.0",
        "db_ok": True,
        "mock_mode": False,
        "cuda_available": bool(torch.cuda.is_available()),
        "active_experiments": int(active),
    }
