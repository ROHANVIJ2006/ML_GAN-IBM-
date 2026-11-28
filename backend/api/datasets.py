from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from ..config import is_mock_mode
from ..db import get_db
from ..mock_data import load_example
from ..schemas import (
    DatasetDeleteResponse,
    DatasetListResponse,
    DatasetProfileResponse,
    DatasetSchemaPatchRequest,
    DatasetSchemaResponse,
    DatasetSummary,
)
from ..services import datasets as ds_service

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.post("", response_model=DatasetSummary, status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    if is_mock_mode():
        return load_example("dataset_upload.json")
    return await ds_service.upload_dataset(db, file, name=name)


@router.get("", response_model=DatasetListResponse)
def list_datasets(include_deleted: bool = False, db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("datasets_list.json")
    return ds_service.list_datasets(db, include_deleted=include_deleted)


@router.get("/{dataset_id}/profile", response_model=DatasetProfileResponse)
def profile_dataset(dataset_id: str, db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("dataset_profile.json")
    return ds_service.profile_dataset(db, dataset_id)


@router.patch("/{dataset_id}/schema", response_model=DatasetSchemaResponse)
def patch_schema(dataset_id: str, body: DatasetSchemaPatchRequest, db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("dataset_schema.json")
    return ds_service.patch_dataset_schema(db, dataset_id, body.column_types, body.drop_columns, body.target)


@router.delete("/{dataset_id}", response_model=DatasetDeleteResponse)
def delete_dataset(dataset_id: str, db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("dataset_delete.json")
    return ds_service.delete_dataset_raw(db, dataset_id)
