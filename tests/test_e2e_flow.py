import io
import time

from fastapi.testclient import TestClient

from backend.main import create_app
from privsynth.data import demo_bank


def test_e2e_upload_profile_run_results_download(tmp_path, monkeypatch):
    """End-to-end flow: upload CSV -> profile -> start experiment -> poll progress -> results -> synthetic.csv & 501 report.pdf."""
    data_dir = tmp_path / "data"
    legacy_dir = tmp_path / "results"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PRIVSYNTH_DATA_DIR", str(data_dir))
    monkeypatch.setenv("PRIVSYNTH_LEGACY_RESULTS_DIR", str(legacy_dir))
    monkeypatch.setenv("PRIVSYNTH_DB_PATH", str(data_dir / "e2e.db"))
    monkeypatch.setenv("MOCK_MODE", "0")

    app = create_app()
    with TestClient(app) as client:
        # 1. Upload sample_bank_y.csv (target 'y')
        df = demo_bank(500, seed=0).rename(columns={"subscribed": "y"})
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        up = client.post(
            "/api/datasets",
            files={"file": ("sample_bank_y.csv", io.BytesIO(csv_bytes), "text/csv")},
            data={"name": "sample_bank_y"},
        )
        assert up.status_code == 201, up.text
        ds_id = up.json()["id"]

        # 2. Profile and choose target 'y'
        prof = client.get(f"/api/datasets/{ds_id}/profile")
        assert prof.status_code == 200
        assert any(c["name"] == "y" for c in prof.json()["columns"])
        sch = client.patch(f"/api/datasets/{ds_id}/schema", json={"target": "y"})
        assert sch.status_code == 200
        assert sch.json()["target"] == "y"

        # 3. Start small experiment
        exp_resp = client.post(
            "/api/experiments",
            json={
                "dataset_id": ds_id,
                "target": "y",
                "strategy": "random",
                "tau_u": 0.5,
                "tau_p": 0.9,
                "tau_r": 0.9,
                "tau_v": 0.5,
                "budget": 2,
                "seeds": [0],
                "device": "cpu",
                "max_rows": 500,
            },
        )
        assert exp_resp.status_code == 201, exp_resp.text
        exp_id = exp_resp.json()["id"]

        # 4. Poll progress until done
        state = None
        for _ in range(180):
            r = client.get(f"/api/experiments/{exp_id}")
            assert r.status_code == 200
            state = r.json()
            if state["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.5)
        assert state is not None and state["status"] == "done", state
        assert state["progress"]["step"] == "done"

        # 5. Fetch results & config detail
        res = client.get(f"/api/experiments/{exp_id}/results")
        assert res.status_code == 200
        res_json = res.json()
        assert len(res_json["configs"]) >= 2
        assert res_json["recommended"] is not None

        # 6. Download synthetic.csv and report.pdf
        syn = client.get(f"/api/experiments/{exp_id}/synthetic.csv")
        assert syn.status_code == 200
        assert "y" in syn.text.splitlines()[0]

        pdf = client.get(f"/api/experiments/{exp_id}/report.pdf")
        assert pdf.status_code == 200
        assert pdf.headers["content-type"] == "application/pdf"
        assert pdf.content[:4] == b"%PDF"
