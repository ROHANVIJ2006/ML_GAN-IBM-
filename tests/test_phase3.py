"""Phase 3 tests: verified RDP accounting, DPDiffusionGen, multi-seed aggregation, and DP API flow."""
from __future__ import annotations

import io
import json
import time

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models import ConfigRecord
from backend.services.experiments import aggregate_multi_seed
from privsynth.data import cat_cols, demo_bank
from privsynth.dp import (
    DPDiffusionGen,
    account_dp_sgd,
    compute_rdp_subsampled_gaussian,
    rdp_to_dp,
)


def test_rdp_full_batch_matches_analytical_gaussian():
    orders = (2.0, 4.0, 8.0, 16.0)
    sigma = 1.5
    steps = 10
    rdp = compute_rdp_subsampled_gaussian(q=1.0, noise_multiplier=sigma, steps=steps, orders=orders)
    for alpha, val in zip(orders, rdp):
        expected = steps * (alpha / (2.0 * sigma * sigma))
        assert val == pytest.approx(expected, rel=1e-9)


def test_rdp_monotonicity_properties():
    base = account_dp_sgd(sample_rate=0.1, noise_multiplier=1.0, steps=100, delta=1e-5)
    higher_noise = account_dp_sgd(sample_rate=0.1, noise_multiplier=2.0, steps=100, delta=1e-5)
    more_steps = account_dp_sgd(sample_rate=0.1, noise_multiplier=1.0, steps=300, delta=1e-5)
    smaller_delta = account_dp_sgd(sample_rate=0.1, noise_multiplier=1.0, steps=100, delta=1e-7)

    assert base["epsilon"] > 0
    assert higher_noise["epsilon"] < base["epsilon"]
    assert more_steps["epsilon"] > base["epsilon"]
    assert smaller_delta["epsilon"] > base["epsilon"]


def test_rdp_validation_errors():
    with pytest.raises(ValueError):
        compute_rdp_subsampled_gaussian(q=0.0, noise_multiplier=1.0, steps=10)
    with pytest.raises(ValueError):
        compute_rdp_subsampled_gaussian(q=0.1, noise_multiplier=0.0, steps=10)
    with pytest.raises(ValueError):
        rdp_to_dp((2.0,), [1.0], delta=1.0)


def test_dp_diffusion_gen_fit_sample_and_privacy_spent():
    df = demo_bank(80, seed=0)
    cats = cat_cols(df, "subscribed")
    gen = DPDiffusionGen(
        epochs=2,
        T=10,
        hidden=32,
        batch_size=40,
        noise_multiplier=1.2,
        max_grad_norm=1.0,
        delta=1e-5,
        device="cpu",
    ).fit(df, cats)
    syn = gen.sample(30)
    assert list(syn.columns) == list(df.columns)
    assert len(syn) == 30

    spent = gen.privacy_spent()
    assert spent["epsilon"] > 0
    assert spent["delta"] == 1e-5
    assert spent["noise_multiplier"] == 1.2
    assert spent["max_grad_norm"] == 1.0
    assert spent["steps"] == 4


def test_aggregate_multi_seed_statistics():
    params = json.dumps({"epochs": 10, "noise_multiplier": 1.0})
    records = [
        ConfigRecord(
            id="c1", experiment_id="e1", seed=0, model="dp_diffusion", params_json=params,
            stage="ctrl", strategy="dp_sgd", feasible=True, seconds=1.0,
            utility_score=0.80, privacy_risk=0.50, rare_auc=0.51, validity_score=0.90,
            fidelity_score=0.85, near_dup_rate=0.0,
            metrics_json=json.dumps({"privacy_budget": {"epsilon": 3.5, "delta": 1e-5}}),
        ),
        ConfigRecord(
            id="c2", experiment_id="e1", seed=1, model="dp_diffusion", params_json=params,
            stage="ctrl", strategy="dp_sgd", feasible=False, seconds=1.2,
            utility_score=0.70, privacy_risk=0.60, rare_auc=0.55, validity_score=0.80,
            fidelity_score=0.75, near_dup_rate=0.0,
            metrics_json=json.dumps({"privacy_budget": {"epsilon": 3.5, "delta": 1e-5}}),
        ),
    ]
    agg = aggregate_multi_seed(records)
    assert len(agg) == 1
    row = agg[0]
    assert row["n_seeds"] == 2
    assert row["n_runs"] == 2
    assert row["seeds"] == [0, 1]
    assert row["feasible_rate"] == pytest.approx(0.5)
    assert row["utility_mean"] == pytest.approx(0.75)
    assert row["utility_std"] == pytest.approx(0.05)
    assert row["privacy_risk_mean"] == pytest.approx(0.55)
    assert row["privacy_budget"]["epsilon"] == 3.5


def test_dp_experiment_api_end_to_end(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    legacy_dir = tmp_path / "results"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PRIVSYNTH_DATA_DIR", str(data_dir))
    monkeypatch.setenv("PRIVSYNTH_LEGACY_RESULTS_DIR", str(legacy_dir))
    monkeypatch.setenv("PRIVSYNTH_DB_PATH", str(data_dir / "dp_e2e.db"))
    monkeypatch.setenv("MOCK_MODE", "0")
    monkeypatch.setenv("PRIVSYNTH_AUTH_ENABLED", "0")

    app = create_app()
    with TestClient(app) as client:
        df = demo_bank(120, seed=0)
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        up = client.post(
            "/api/datasets",
            files={"file": ("dp_demo.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        assert up.status_code == 201, up.text
        ds_id = up.json()["id"]

        resp = client.post(
            "/api/dp-experiments",
            json={
                "dataset_id": ds_id,
                "target": "subscribed",
                "noise_multipliers": [1.0, 2.0],
                "max_grad_norm": 1.0,
                "delta": 1e-5,
                "epochs": 2,
                "batch_size": 32,
                "hidden": 32,
                "tau_u": 0.1,
                "tau_p": 0.99,
                "tau_r": 0.99,
                "tau_v": 0.1,
                "seeds": [0, 1],
                "device": "cpu",
                "max_rows": 120,
            },
        )
        assert resp.status_code == 201, resp.text
        exp_id = resp.json()["id"]
        assert resp.json()["strategy"] == "dp_sgd"

        state = None
        for _ in range(180):
            r = client.get(f"/api/experiments/{exp_id}")
            assert r.status_code == 200
            state = r.json()
            if state["status"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.25)
        assert state is not None and state["status"] == "done", state

        res = client.get(f"/api/experiments/{exp_id}/results")
        assert res.status_code == 200
        data = res.json()

        ctrl_cfgs = [c for c in data["configs"] if c["stage"] == "ctrl"]
        assert len(ctrl_cfgs) == 4  # 2 noise multipliers * 2 seeds
        assert all(c["privacy_budget"] is not None for c in ctrl_cfgs)

        eps_nm1 = [c["privacy_budget"]["epsilon"] for c in ctrl_cfgs if c["params"]["noise_multiplier"] == 1.0][0]
        eps_nm2 = [c["privacy_budget"]["epsilon"] for c in ctrl_cfgs if c["params"]["noise_multiplier"] == 2.0][0]
        assert eps_nm2 < eps_nm1

        assert len(data["multi_seed_summary"]) == 2
        assert all(row["n_seeds"] == 2 for row in data["multi_seed_summary"])

        # Official TabDDPM adapter remains honest 501
        assert client.post("/api/tabddpm").status_code == 501
