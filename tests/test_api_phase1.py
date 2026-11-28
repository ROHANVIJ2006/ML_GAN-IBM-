import json
import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from privsynth.data import demo_bank


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    legacy_dir = tmp_path / "results"
    db_path = data_dir / "privsynth.db"
    monkeypatch.setenv("PRIVSYNTH_DATA_DIR", str(data_dir))
    monkeypatch.setenv("PRIVSYNTH_LEGACY_RESULTS_DIR", str(legacy_dir))
    monkeypatch.setenv("PRIVSYNTH_DB_PATH", str(db_path))
    monkeypatch.setenv("MOCK_MODE", "0")
    legacy_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, legacy_dir


def test_all_endpoints_mock_mode(isolated_env, monkeypatch):
    monkeypatch.setenv("MOCK_MODE", "1")
    app = create_app()
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/health").json()["mock_mode"] is True

        csv_bytes = b"age,y\n25,yes\n30,no\n"
        assert client.post("/api/datasets", files={"file": ("d.csv", csv_bytes, "text/csv")}).status_code == 201
        assert client.get("/api/datasets").status_code == 200
        assert client.get("/api/datasets/mock123/profile").status_code == 200
        assert client.patch("/api/datasets/mock123/schema", json={"target": "y"}).status_code == 200
        assert client.delete("/api/datasets/mock123").status_code == 200

        assert client.post("/api/experiments", json={"dataset_id": "mock123", "target": "y"}).status_code == 201
        assert client.get("/api/experiments").status_code == 200
        assert client.get("/api/experiments/exp123").status_code == 200
        assert client.post("/api/experiments/exp123/cancel").status_code == 200
        assert client.get("/api/experiments/exp123/results").status_code == 200
        assert client.get("/api/experiments/exp123/configs/cfg123").status_code == 200
        syn_r = client.get("/api/experiments/exp123/synthetic.csv")
        assert syn_r.status_code == 200
        assert "text/csv" in syn_r.headers["content-type"]
        assert client.get("/api/experiments/exp123/report.json").status_code == 200

        assert client.get("/api/runs").status_code == 200
        runs_csv = client.get("/api/runs.csv")
        assert runs_csv.status_code == 200
        assert "run_id" in runs_csv.text
        assert client.post("/api/compare", json={"ids": ["a", "b"]}).status_code == 200
        assert client.get("/api/attack-validation").status_code == 200
        assert client.get("/api/controller-comparison").status_code == 200
        assert client.get("/api/methodology").status_code == 200
        assert client.get("/api/settings").status_code == 200
        assert client.put("/api/settings", json={
            "tau_u": 0.85, "tau_p": 0.6, "tau_r": 0.65, "tau_v": 0.7,
            "seeds": [0], "budget": 6, "device": "cpu",
        }).status_code == 200

        # Legacy endpoints still work
        legacy_post = client.post("/api/run", files={"file": ("d.csv", csv_bytes, "text/csv")}, data={"target": "y"})
        assert legacy_post.status_code == 200
        rid = legacy_post.json()["id"]
        assert client.get(f"/api/results/{rid}").status_code == 200
        assert client.get("/").status_code == 200

        # Phase 2 & 3 implemented endpoints return 200 / 201
        pdf_r = client.get("/api/experiments/exp123/report.pdf")
        assert pdf_r.status_code == 200
        assert pdf_r.headers["content-type"] == "application/pdf"
        assert pdf_r.content[:4] == b"%PDF"
        assert client.get("/api/audit").status_code == 200
        assert client.post("/api/dp-experiments", json={"dataset_id": "mock123", "target": "y"}).status_code == 201

        # Unimplemented official TabDDPM adapter returns 501
        assert client.post("/api/tabddpm").status_code == 501


def test_real_dataset_experiment_and_runs_flow(isolated_env, monkeypatch):
    data_dir, legacy_dir = isolated_env
    # Seed legacy runs.csv & validation.json in isolated legacy_dir
    (legacy_dir / "runs.csv").write_text(
        "run_id,dataset,strategy,stage,generator,seed,params,utility,overall_mia_auc,rare_mia_auc,shadow_mia_auc,validity_raw,near_dup_rate,fidelity,seconds,privacy_budget\n"
        "r1,demo,fixed,ctrl,diffusion,0,\"{}\",0.91,0.52,0.51,,0.81,0.01,0.92,2.1,\n"
        "r2,demo,adaptive,final,tvae,0,\"{}\",0.95,0.50,0.48,0.51,0.93,0.02,0.88,3.4,\n",
        encoding="utf-8",
    )
    (legacy_dir / "validation.json").write_text(
        json.dumps({
            "attack_validation": [{"noise": 0.01, "auc": 0.8, "ci": [0.75, 0.85], "null95": 0.55, "detected": True}],
            "controller": {"summary": {"adaptive": {"found_rate": 1.0, "final_feasible_rate": 1.0, "mean_final_utility_when_feasible": 0.95, "n_seeds": 1}}, "rows": []},
        }),
        encoding="utf-8",
    )

    app = create_app()
    with TestClient(app) as client:
        # Health & CORS headers
        h = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert h.status_code == 200
        assert h.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert h.json()["db_ok"] is True

        # Reject non-csv upload
        bad_ext = client.post("/api/datasets", files={"file": ("bad.txt", b"a,b\n1,2\n", "text/plain")})
        assert bad_ext.status_code == 400

        # Upload real CSV (demo_bank with target 'y')
        df = demo_bank(400, seed=0).rename(columns={"subscribed": "y"})
        df["patient_id"] = [f"ID-{i}" for i in range(len(df))]
        csv_bytes = df.to_csv(index=False).encode("utf-8")

        up = client.post("/api/datasets", files={"file": ("bank_y.csv", csv_bytes, "text/csv")}, data={"name": "bank_y"})
        assert up.status_code == 201, up.text
        ds = up.json()
        ds_id = ds["id"]
        assert ds["rows"] == 400
        assert ds["cols"] == 6
        assert (data_dir / "raw" / f"{ds_id}.csv").exists()

        # List & Profile
        assert client.get("/api/datasets").json()["total"] == 1
        prof = client.get(f"/api/datasets/{ds_id}/profile").json()
        assert prof["cols"] == 6
        assert any(w["code"] == "possible_identifier" and w["column"] == "patient_id" for w in prof["warnings"])

        # Schema override: drop patient_id and set target 'y'
        sch = client.patch(f"/api/datasets/{ds_id}/schema", json={"drop_columns": ["patient_id"], "target": "y"})
        assert sch.status_code == 200
        assert sch.json()["target"] == "y"
        assert sch.json()["drop_columns"] == ["patient_id"]

        # Settings GET / PUT
        s_put = client.put("/api/settings", json={
            "tau_u": 0.5, "tau_p": 0.9, "tau_r": 0.9, "tau_v": 0.5,
            "seeds": [0], "budget": 2, "device": "cpu",
        })
        assert s_put.status_code == 200
        assert client.get("/api/settings").json()["budget"] == 2

        # Run tiny random experiment (fast, 2 trials)
        exp_r = client.post("/api/experiments", json={
            "dataset_id": ds_id,
            "strategy": "random",
            "tau_u": 0.5,
            "tau_p": 0.9,
            "tau_r": 0.9,
            "tau_v": 0.5,
            "budget": 2,
            "seeds": [0],
            "device": "cpu",
            "max_rows": 400,
        })
        assert exp_r.status_code == 201, exp_r.text
        exp_id = exp_r.json()["id"]

        exp_state = None
        for _ in range(180):
            exp_state = client.get(f"/api/experiments/{exp_id}").json()
            if exp_state["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.5)
        assert exp_state is not None and exp_state["status"] == "done", exp_state
        assert exp_state["progress"]["step"] == "done"

        # List experiments & fetch results
        assert client.get("/api/experiments").json()["total"] == 1
        results = client.get(f"/api/experiments/{exp_id}/results").json()
        assert len(results["configs"]) >= 2
        assert results["recommended"] is not None
        assert results["final_confirmation"] is not None

        cfg_id = results["configs"][0]["id"]
        detail = client.get(f"/api/experiments/{exp_id}/configs/{cfg_id}").json()
        assert "rf" in detail["utility"] and "lr" in detail["utility"]
        assert set(detail["mia"].keys()) == {"distance_mia", "density_mia", "classifier_mia"}
        assert set(detail["rare_record_groups"].keys()) == {"common", "moderate", "rare"}

        # Synthetic CSV download contains only synthetic data (and dropped patient_id is absent)
        syn_csv = client.get(f"/api/experiments/{exp_id}/synthetic.csv")
        assert syn_csv.status_code == 200
        assert "patient_id" not in syn_csv.text.splitlines()[0]
        assert (data_dir / "synthetic" / exp_id / "recommended.csv").exists()

        # JSON report
        rep = client.get(f"/api/experiments/{exp_id}/report.json")
        assert rep.status_code == 200
        assert rep.json()["experiment_id"] == exp_id
        assert (data_dir / "results" / exp_id / "report.json").exists()

        # Runs, runs.csv, compare, attack-validation, controller-comparison, methodology
        runs_page = client.get("/api/runs?strategy=adaptive&page=1&page_size=10").json()
        assert runs_page["total"] == 1
        assert client.get("/api/runs.csv").status_code == 200

        cmp_resp = client.post("/api/compare", json={"ids": ["r1", "r2"]})
        assert cmp_resp.status_code == 200
        assert cmp_resp.json()["winners"]["utility"] == ["r2"]

        assert len(client.get("/api/attack-validation").json()["attack_validation"]) == 1
        assert "adaptive" in client.get("/api/controller-comparison").json()["summary"]
        meth = client.get("/api/methodology").json()
        assert any(m["name"] == "Custom Tabular Diffusion Baseline" for m in meth["models"])

        # Delete raw dataset and confirm profile returns 410 Gone
        del_r = client.delete(f"/api/datasets/{ds_id}")
        assert del_r.status_code == 200
        assert not (data_dir / "raw" / f"{ds_id}.csv").exists()
        assert client.get(f"/api/datasets/{ds_id}/profile").status_code == 410
