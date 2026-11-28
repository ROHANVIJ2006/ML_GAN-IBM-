from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from ..config import is_mock_mode
from ..db import get_db
from ..mock_data import load_example
from ..schemas import CompareRequest, CompareResponse, RunsListResponse
from ..services import runs as runs_service

router = APIRouter(prefix="/api", tags=["runs-and-evaluation"])


@router.get("/runs", response_model=RunsListResponse)
def list_runs(
    dataset: str | None = None,
    strategy: str | None = None,
    stage: str | None = None,
    generator: str | None = None,
    seed: int | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=500),
):
    if is_mock_mode():
        return load_example("runs_list.json")
    return runs_service.list_runs(
        dataset=dataset,
        strategy=strategy,
        stage=stage,
        generator=generator,
        seed=seed,
        page=page,
        page_size=page_size,
    )


@router.get("/runs.csv")
def export_runs_csv():
    if is_mock_mode():
        csv_text = "run_id,dataset,strategy,stage,generator,seed,params,utility,overall_mia_auc,rare_mia_auc,shadow_mia_auc,validity_raw,near_dup_rate,fidelity,seconds,privacy_budget\n"
        return Response(content=csv_text, media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="runs.csv"'})
    path = runs_service.get_runs_csv_path()
    return FileResponse(path, media_type="text/csv", filename="runs.csv")


@router.post("/compare", response_model=CompareResponse)
def compare(body: CompareRequest, db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("compare.json")
    return runs_service.compare_items(db, body.ids)


@router.get("/attack-validation")
def attack_validation():
    if is_mock_mode():
        return load_example("attack_validation.json")
    return runs_service.get_attack_validation()


@router.get("/controller-comparison")
def controller_comparison():
    if is_mock_mode():
        return load_example("controller_comparison.json")
    return runs_service.get_controller_comparison()
