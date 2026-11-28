from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..config import is_mock_mode
from ..db import get_db
from ..mock_data import load_example
from ..schemas import SettingsPayload
from ..services import runs as runs_service

router = APIRouter(prefix="/api", tags=["reference-and-settings"])


@router.get("/methodology")
def methodology():
    if is_mock_mode():
        return load_example("methodology.json")
    return runs_service.get_methodology()


@router.get("/settings", response_model=SettingsPayload)
def get_settings(db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("settings.json")
    return runs_service.get_settings(db)


@router.put("/settings", response_model=SettingsPayload)
def put_settings(body: SettingsPayload, db: Session = Depends(get_db)):
    if is_mock_mode():
        return body.model_dump()
    return runs_service.update_settings(db, body.model_dump())
