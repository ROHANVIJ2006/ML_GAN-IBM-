from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import audit, auth, datasets, experiments, health, legacy, reference, runs
from .config import CORS_ORIGINS, get_paths
from .db import get_session_factory, init_db
from .models import ExperimentRecord, utcnow


def _reconcile_interrupted_experiments() -> None:
    """Mark experiments left in active states from a prior process crash/restart as error."""
    import json
    from sqlalchemy import select

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        stale = db.scalars(
            select(ExperimentRecord).where(ExperimentRecord.status.in_(("queued", "running", "cancelling")))
        ).all()
        for exp in stale:
            exp.status = "error"
            exp.error_message = "Experiment interrupted by server restart."
            exp.completed_at = utcnow()
            exp.progress_json = json.dumps({
                "step": "error",
                "step_index": 0,
                "total_steps": 5,
                "completed_configs": 0,
                "total_configs": 0,
                "eta_seconds": None,
                "message": "Experiment interrupted by server restart.",
            })
        if stale:
            db.commit()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    get_paths().ensure()
    init_db()
    _reconcile_interrupted_experiments()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="PrivSynth API",
        version="2.0.0",
        description=(
            "Privacy-safe synthetic tabular data generation, membership-inference "
            "auditing, and adaptive configuration controller. "
            "Phase 2: PDF reports, MLflow tracking, JWT auth, audit log."
        ),
        lifespan=_lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(datasets.router)
    app.include_router(experiments.router)
    app.include_router(runs.router)
    app.include_router(reference.router)
    app.include_router(audit.router)
    app.include_router(legacy.router)
    return app


app = create_app()
