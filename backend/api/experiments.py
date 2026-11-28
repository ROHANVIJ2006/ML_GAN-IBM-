from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from ..config import is_mock_mode
from ..db import get_db
from ..mock_data import load_example, load_mock_csv
from ..schemas import (
    ConfigDetailResponse,
    DPExperimentCreateRequest,
    ExperimentCancelResponse,
    ExperimentCreateRequest,
    ExperimentListResponse,
    ExperimentReportResponse,
    ExperimentResultsResponse,
    ExperimentSummary,
    NotImplementedDetail,
)
from ..services import experiments as exp_service

router = APIRouter(prefix="/api", tags=["experiments"])


@router.post("/experiments", response_model=ExperimentSummary, status_code=201)
def create_experiment(body: ExperimentCreateRequest, db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("experiment_create.json")
    return exp_service.start_experiment(db, body)


@router.get("/experiments", response_model=ExperimentListResponse)
def list_experiments(db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("experiments_list.json")
    return exp_service.list_experiments(db)


@router.get("/experiments/{exp_id}", response_model=ExperimentSummary)
def get_experiment(exp_id: str, db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("experiment_detail.json")
    return exp_service.get_experiment(db, exp_id)


@router.post("/experiments/{exp_id}/cancel", response_model=ExperimentCancelResponse)
def cancel_experiment(exp_id: str, db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("experiment_cancel.json")
    return exp_service.cancel_experiment(db, exp_id)


@router.get("/experiments/{exp_id}/results", response_model=ExperimentResultsResponse)
def get_experiment_results(exp_id: str, db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("experiment_results.json")
    return exp_service.get_experiment_results(db, exp_id)


@router.get("/experiments/{exp_id}/configs/{config_id}", response_model=ConfigDetailResponse)
def get_config_detail(exp_id: str, config_id: str, db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("config_detail.json")
    return exp_service.get_config_detail(db, exp_id, config_id)


@router.get("/experiments/{exp_id}/synthetic.csv")
def download_synthetic_csv(exp_id: str, db: Session = Depends(get_db)):
    if is_mock_mode():
        return Response(
            content=load_mock_csv(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="synthetic_{exp_id}.csv"'},
        )
    path = exp_service.get_recommended_synthetic_path(db, exp_id)
    return FileResponse(path, media_type="text/csv", filename=f"synthetic_{exp_id}.csv")


@router.get("/experiments/{exp_id}/report.json", response_model=ExperimentReportResponse)
def get_experiment_report(exp_id: str, db: Session = Depends(get_db)):
    if is_mock_mode():
        return load_example("experiment_report.json")
    return exp_service.get_experiment_report(db, exp_id)


@router.get("/experiments/{exp_id}/report.pdf")
def get_experiment_report_pdf(exp_id: str, db: Session = Depends(get_db)):
    """Generate and stream a PDF report for the experiment."""
    if is_mock_mode():
        # Build a minimal stub report and render it
        report = load_example("experiment_report.json")
    else:
        report = exp_service.get_experiment_report(db, exp_id)
    from ..services.pdf_report import build_pdf
    pdf_bytes = build_pdf(report)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="report_{exp_id}.pdf"'},
    )


@router.post("/dp-experiments", response_model=ExperimentSummary, status_code=201)
def create_dp_experiment(body: DPExperimentCreateRequest, db: Session = Depends(get_db)):
    """Start a DP-SGD experiment with verified RDP -> (epsilon, delta) accounting."""
    if is_mock_mode():
        return load_example("experiment_create.json")
    return exp_service.start_dp_experiment(db, body)


@router.post(
    "/tabddpm",
    responses={501: {"model": NotImplementedDetail}},
    tags=["not-implemented"],
)
def run_official_tabddpm():
    raise HTTPException(
        status_code=501,
        detail="Official TabDDPM comparison adapter is not implemented yet (scheduled for Phase 3).",
    )
