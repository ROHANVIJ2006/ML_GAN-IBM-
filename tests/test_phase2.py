"""Phase 2 tests: PDF report, MLflow (no-op), Auth JWT, Audit log endpoint."""
from __future__ import annotations

import os
import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_auth(monkeypatch):
    """Keep auth disabled for all Phase 2 tests."""
    monkeypatch.setenv("PRIVSYNTH_AUTH_ENABLED", "0")


# ---------------------------------------------------------------------------
# 1. PDF Report
# ---------------------------------------------------------------------------

STUB_REPORT = {
    "experiment_id": "test001",
    "generated_at": "2026-11-28T10:00:00+00:00",
    "dataset": {"id": "ds1", "name": "demo.csv", "rows": 600, "cols": 17, "file_hash": "abc", "target": "y"},
    "settings": {
        "strategy": "grid", "tau_u": 0.9, "tau_p": 0.55, "tau_r": 0.6, "tau_v": 0.7,
        "budget": 3, "seeds": [0], "device": "cpu", "max_rows": 600,
    },
    "total_configs": 2,
    "feasible_configs": 1,
    "recommended": {
        "id": "cfg001", "model": "ctgan", "params": {"epochs": 10}, "stage": "ctrl",
        "strategy": "grid", "feasible": True, "seconds": 12.3,
        "utility": {"utility": 0.85, "auc": 0.85},
        "privacy_risk": 0.42, "rare_auc": 0.51, "validity": {"validity": 0.78},
        "fidelity": {"fidelity": 0.72},
    },
    "final_confirmation": {
        "id": "cfg002", "model": "ctgan", "params": {"epochs": 10}, "stage": "final",
        "strategy": "grid", "feasible": True, "seconds": 13.1,
        "utility": {"utility": 0.83}, "privacy_risk": 0.44, "rare_auc": 0.52,
        "validity": {"validity": 0.77}, "fidelity": {"fidelity": 0.71},
    },
    "configs": [
        {"id": "cfg001", "model": "ctgan", "stage": "ctrl", "strategy": "grid", "feasible": True,
         "utility": 0.85, "privacy_risk": 0.42, "rare_auc": 0.51, "validity": 0.78, "fidelity": 0.72, "seconds": 12.3},
        {"id": "cfg003", "model": "tvae", "stage": "ctrl", "strategy": "grid", "feasible": False,
         "utility": 0.55, "privacy_risk": 0.6, "rare_auc": 0.6, "validity": 0.6, "fidelity": 0.65, "seconds": 10.1},
    ],
    "limitations": [
        "No formal DP guarantees.",
        "Custom Tabular Diffusion Baseline; no official TabDDPM comparison done.",
    ],
}


def test_pdf_report_generates_valid_bytes():
    from backend.services.pdf_report import build_pdf
    pdf = build_pdf(STUB_REPORT)
    assert isinstance(pdf, bytes), "build_pdf must return bytes"
    assert len(pdf) > 1000, "PDF should be more than 1 KB"
    assert pdf[:4] == b"%PDF", "Output must start with %PDF magic bytes"


def test_pdf_report_empty_configs():
    """build_pdf must not crash when configs list is empty."""
    from backend.services.pdf_report import build_pdf
    report = dict(STUB_REPORT, configs=[], total_configs=0, feasible_configs=0,
                  recommended=None, final_confirmation=None)
    pdf = build_pdf(report)
    assert pdf[:4] == b"%PDF"


# ---------------------------------------------------------------------------
# 2. MLflow tracker (always no-op when MLFLOW_TRACKING_URI unset)
# ---------------------------------------------------------------------------

def test_mlflow_tracker_noop_without_uri(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    # Reset cached _ENABLED
    import backend.services.mlflow_tracker as tracker
    tracker._ENABLED = None

    run_id = tracker.start_experiment_run(
        "exp1", "demo", "grid", [0], 0.9, 0.55, 0.6, 0.7, 3, "cpu"
    )
    assert run_id is None, "No MLFLOW_TRACKING_URI → run_id must be None"
    # These must not raise
    tracker.log_config_result(None, 0, {"utility": {"utility": 0.8}, "privacy_risk": 0.4,
                                         "rare_auc": 0.5, "validity": {"validity": 0.75},
                                         "fidelity": {"fidelity": 0.7}, "feasible": True,
                                         "seconds": 10.0, "model": "ctgan", "params": {}, "stage": "ctrl"})
    tracker.log_final_metrics(None, 2, 1, None, None)
    tracker.end_run_on_error(None, "test error")


# ---------------------------------------------------------------------------
# 3. Auth service
# ---------------------------------------------------------------------------

def test_auth_disabled_by_default(monkeypatch):
    monkeypatch.setenv("PRIVSYNTH_AUTH_ENABLED", "0")
    from backend.services.auth import auth_enabled
    assert not auth_enabled()


def test_auth_token_creation_and_decode(monkeypatch):
    monkeypatch.setenv("PRIVSYNTH_AUTH_SECRET", "super-secret-test-key-32chars!!")
    monkeypatch.setenv("PRIVSYNTH_AUTH_ENABLED", "1")
    # Re-import to pick up new env
    import importlib
    import backend.services.auth as auth_svc
    importlib.reload(auth_svc)

    token = auth_svc.create_access_token("testuser")
    assert isinstance(token, str) and len(token) > 10

    payload = auth_svc.decode_token(token)
    assert payload["sub"] == "testuser"


def test_hash_and_verify_password():
    from backend.services.auth import hash_password, verify_password
    h = hash_password("mypassword")
    assert verify_password("mypassword", h)
    assert not verify_password("wrongpass", h)


# ---------------------------------------------------------------------------
# 4. Auth endpoint (via TestClient, auth disabled)
# ---------------------------------------------------------------------------

def test_auth_status_endpoint_disabled():
    """auth_enabled() must be False when secret is absent, regardless of ENABLED flag."""
    # Ensure secret is not set (env may be polluted by earlier tests)
    os.environ["PRIVSYNTH_AUTH_ENABLED"] = "0"
    os.environ.pop("PRIVSYNTH_AUTH_SECRET", None)
    from backend.services.auth import auth_enabled
    assert not auth_enabled()


def test_auth_token_endpoint_default_credentials():
    os.environ["PRIVSYNTH_AUTH_ENABLED"] = "0"
    os.environ["PRIVSYNTH_AUTH_SECRET"] = "not-enforced-but-set-32-chars!!!"
    os.environ["PRIVSYNTH_DEFAULT_USER"] = "admin"
    os.environ["PRIVSYNTH_DEFAULT_PASSWORD"] = "privsynth-change-me"
    from fastapi.testclient import TestClient
    from backend.main import app
    with TestClient(app) as client:
        r = client.post("/api/auth/token",
                        data={"username": "admin", "password": "privsynth-change-me"})
        assert r.status_code == 200
        assert "access_token" in r.json()


# ---------------------------------------------------------------------------
# 5. Audit endpoint (mock mode)
# ---------------------------------------------------------------------------

def test_audit_endpoint_mock_mode():
    os.environ["MOCK_MODE"] = "1"
    from fastapi.testclient import TestClient
    from backend.main import app
    with TestClient(app) as client:
        r = client.get("/api/audit")
        assert r.status_code == 200
        data = r.json()
        assert "items" in data
        assert isinstance(data["items"], list)
        assert data["total"] >= 0


def test_audit_endpoint_real_mode(tmp_path, monkeypatch):
    monkeypatch.delenv("MOCK_MODE", raising=False)
    monkeypatch.setenv("PRIVSYNTH_DB_PATH", str(tmp_path / "phase2_test.db"))
    monkeypatch.setenv("PRIVSYNTH_DATA_DIR", str(tmp_path))
    from fastapi.testclient import TestClient
    from backend.main import app
    with TestClient(app) as client:
        r = client.get("/api/audit")
        assert r.status_code == 200
        data = r.json()
        # Fresh DB → 0 events
        assert data["total"] == 0
        assert data["items"] == []


# ---------------------------------------------------------------------------
# 6. PDF endpoint via TestClient (mock mode)
# ---------------------------------------------------------------------------

def test_pdf_report_endpoint_mock_mode():
    os.environ["MOCK_MODE"] = "1"
    from fastapi.testclient import TestClient
    from backend.main import app
    with TestClient(app) as client:
        r = client.get("/api/experiments/exp123/report.pdf")
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/pdf"
        assert r.content[:4] == b"%PDF"


def test_reconcile_interrupted_experiments_on_startup(tmp_path, monkeypatch):
    """Experiments left in 'running'/'queued' on prior crash must be marked 'error' on startup."""
    monkeypatch.delenv("MOCK_MODE", raising=False)
    monkeypatch.setenv("PRIVSYNTH_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("PRIVSYNTH_DB_PATH", str(tmp_path / "restart_reconcile.db"))

    from fastapi.testclient import TestClient
    from backend.db import get_session_factory, init_db
    from backend.main import create_app
    from backend.models import DatasetRecord, ExperimentRecord

    init_db()
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        db.add(DatasetRecord(
            id="ds_stale", name="stale", filename="stale.csv", file_hash="0" * 64,
            rows=100, cols=5, size_bytes=100, raw_path=str(tmp_path / "stale.csv"),
        ))
        db.add(ExperimentRecord(
            id="exp_stale", dataset_id="ds_stale", target="y", strategy="random",
            status="running", budget=2,
        ))
        db.commit()

    app = create_app()
    with TestClient(app) as client:
        r = client.get("/api/experiments/exp_stale")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "error"
        assert "server restart" in (data["error_message"] or "").lower()
