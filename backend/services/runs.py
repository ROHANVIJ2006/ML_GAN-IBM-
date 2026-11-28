from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from sqlalchemy.orm import Session

from ..config import get_paths
from ..models import ConfigRecord, SettingRecord, utcnow

_DEFAULT_SETTINGS = {
    "tau_u": 0.9,
    "tau_p": 0.55,
    "tau_r": 0.6,
    "tau_v": 0.7,
    "seeds": [0],
    "budget": 12,
    "device": "auto",
}

_COMPARE_DIRECTIONS = {
    "utility": "higher",
    "overall_mia_auc": "lower",
    "rare_mia_auc": "lower",
    "shadow_mia_auc": "lower",
    "validity_raw": "higher",
    "near_dup_rate": "lower",
    "fidelity": "higher",
    "seconds": "lower",
}


def _parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _parse_runs_csv() -> list[dict[str, Any]]:
    path = get_paths().legacy_results_dir / "runs.csv"
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                params = json.loads(row.get("params") or "{}")
            except json.JSONDecodeError:
                params = {}
            items.append({
                "run_id": row.get("run_id"),
                "dataset": row.get("dataset"),
                "strategy": row.get("strategy"),
                "stage": row.get("stage"),
                "generator": row.get("generator"),
                "seed": int(row["seed"]) if row.get("seed", "").isdigit() else row.get("seed"),
                "params": params,
                "utility": _parse_float(row.get("utility")),
                "overall_mia_auc": _parse_float(row.get("overall_mia_auc")),
                "rare_mia_auc": _parse_float(row.get("rare_mia_auc")),
                "shadow_mia_auc": _parse_float(row.get("shadow_mia_auc")),
                "validity_raw": _parse_float(row.get("validity_raw")),
                "near_dup_rate": _parse_float(row.get("near_dup_rate")),
                "fidelity": _parse_float(row.get("fidelity")),
                "seconds": _parse_float(row.get("seconds")),
                "privacy_budget": _parse_float(row.get("privacy_budget")),
            })
    return items


def list_runs(
    dataset: str | None = None,
    strategy: str | None = None,
    stage: str | None = None,
    generator: str | None = None,
    seed: int | None = None,
    page: int = 1,
    page_size: int = 50,
) -> dict[str, Any]:
    rows = _parse_runs_csv()
    if dataset is not None:
        rows = [r for r in rows if r["dataset"] == dataset]
    if strategy is not None:
        rows = [r for r in rows if r["strategy"] == strategy]
    if stage is not None:
        rows = [r for r in rows if r["stage"] == stage]
    if generator is not None:
        rows = [r for r in rows if r["generator"] == generator]
    if seed is not None:
        rows = [r for r in rows if r["seed"] == seed]

    total = len(rows)
    total_pages = max(1, math.ceil(total / page_size))
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "items": rows[start:end],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


def get_runs_csv_path() -> Path:
    path = get_paths().legacy_results_dir / "runs.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="results/runs.csv does not exist yet.")
    return path


def compare_items(db: Session, ids: list[str]) -> dict[str, Any]:
    runs_by_id = {r["run_id"]: r for r in _parse_runs_csv() if r.get("run_id")}
    resolved: list[dict[str, Any]] = []

    for item_id in ids:
        cfg = db.get(ConfigRecord, item_id)
        if cfg is not None:
            m = json.loads(cfg.metrics_json)
            resolved.append({
                "id": cfg.id,
                "source": "config",
                "experiment_id": cfg.experiment_id,
                "generator": cfg.model,
                "strategy": cfg.strategy,
                "stage": cfg.stage,
                "seed": cfg.seed,
                "params": json.loads(cfg.params_json),
                "utility": cfg.utility_score,
                "overall_mia_auc": cfg.privacy_risk,
                "rare_mia_auc": cfg.rare_auc,
                "shadow_mia_auc": (m.get("shadow_mia") or {}).get("auc"),
                "validity_raw": cfg.validity_score,
                "near_dup_rate": cfg.near_dup_rate,
                "fidelity": cfg.fidelity_score,
                "seconds": cfg.seconds,
            })
            continue
        if item_id in runs_by_id:
            r = runs_by_id[item_id]
            resolved.append({"id": item_id, "source": "runs.csv", **r})
            continue
        raise HTTPException(status_code=404, detail=f"Run or config ID '{item_id}' not found.")

    winners: dict[str, list[str]] = {}
    for metric, direction in _COMPARE_DIRECTIONS.items():
        vals = [(item["id"], item.get(metric)) for item in resolved if item.get(metric) is not None]
        if not vals:
            winners[metric] = []
            continue
        best_val = max(v for _, v in vals) if direction == "higher" else min(v for _, v in vals)
        winners[metric] = [i for i, v in vals if v == best_val]

    return {"items": resolved, "winners": winners, "directions": _COMPARE_DIRECTIONS}


def _read_validation_json() -> dict[str, Any]:
    path = get_paths().legacy_results_dir / "validation.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="results/validation.json not found. Run run_validation.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


def get_attack_validation() -> dict[str, Any]:
    data = _read_validation_json()
    return {"attack_validation": data.get("attack_validation", [])}


def get_controller_comparison() -> dict[str, Any]:
    data = _read_validation_json()
    return data.get("controller", {"summary": {}, "rows": []})


def get_methodology() -> dict[str, Any]:
    return {
        "models": [
            {"id": "ctgan", "name": "CTGAN", "description": "Conditional Tabular GAN baseline."},
            {"id": "tvae", "name": "TVAE", "description": "Tabular Variational Autoencoder baseline."},
            {"id": "diffusion", "name": "Custom Tabular Diffusion Baseline", "description": "Compact Gaussian DDPM on scaled numerics + one-hot categoricals (not official TabDDPM)."},
            {"id": "memorizer", "name": "Memorizer Control", "description": "Positive-control sampler (resamples training rows with Gaussian noise) for MIA validation."},
        ],
        "threat_model": {
            "adversary_knowledge": "Black-box access to released synthetic dataset and an independent auxiliary real dataset `aux` disjoint from the generator training set `tr`.",
            "encoder_rule": "Attacker-side encoder `Enc` is fit solely on `aux`.",
            "attacks": [
                {"name": "distance_mia", "description": "Nearest-neighbor Euclidean distance from synthetic data to candidate record."},
                {"name": "density_mia", "description": "Mean k-NN distance (k=5) from synthetic data to candidate record."},
                {"name": "classifier_mia", "description": "GradientBoostingClassifier trained on k-NN distance vectors (50/50 attack split)."},
                {"name": "rare_record_mia", "description": "Stratified distance MIA across common (<P50), moderate (P50-P90), and rare (>=P90) records relative to `aux`."},
                {"name": "shadow_mia", "description": "Shadow-generator attack trained on random halves of `aux` using the same generator family and hyperparameters."},
            ],
        },
        "partitions": [
            {"name": "tr", "fraction": 0.20, "role": "Generator training set (first half used as controller MIA members; second half as final MIA members)."},
            {"name": "aux", "fraction": 0.40, "role": "Attacker auxiliary real data (encoder fitting, rarity reference, shadow generators)."},
            {"name": "ho_c", "fraction": 0.08, "role": "Controller non-member holdout for MIA evaluation."},
            {"name": "ho_f", "fraction": 0.08, "role": "Untouched final non-member holdout for winner confirmation."},
            {"name": "te_c", "fraction": 0.12, "role": "Controller downstream utility evaluation split."},
            {"name": "te_f", "fraction": 0.12, "role": "Untouched final downstream utility evaluation split."},
        ],
        "metrics": {
            "utility": "Mean TSTR/TRTR ROC-AUC ratio across RandomForest and LogisticRegression classifiers.",
            "fidelity": "1 - mean(KS_numeric, TVD_categorical, correlation_matrix_L1_diff).",
            "privacy_risk": "Worst-case (maximum) ROC-AUC across distance, density, and classifier MIAs.",
            "rare_auc": "Distance MIA ROC-AUC on rare (>=P90) records (defaults to 0.5 when sample count < 10 per class).",
            "validity": "1 - invalid_row_rate on raw synthetic output (range & unseen-category checks prior to postprocess).",
            "near_dup_rate": "Share of synthetic rows closer to a training row than the 1st percentile of real-real NN distances.",
        },
        "limitations": [
            "An empirical MIA AUC near 0.5 does not prove privacy or provide formal differential privacy guarantees.",
            "Differential privacy accounting is not implemented in Phase 1; no epsilon guarantees are claimed.",
            "The diffusion generator is a Custom Tabular Diffusion Baseline, not the official TabDDPM implementation.",
            "Synthetic data metrics do not substitute for legal or regulatory compliance review.",
        ],
    }


def get_settings(db: Session) -> dict[str, Any]:
    rec = db.get(SettingRecord, "defaults")
    if rec is None:
        return dict(_DEFAULT_SETTINGS)
    saved = json.loads(rec.value_json)
    return {**_DEFAULT_SETTINGS, **saved}


def update_settings(db: Session, payload: dict[str, Any]) -> dict[str, Any]:
    rec = db.get(SettingRecord, "defaults")
    if rec is None:
        rec = SettingRecord(key="defaults", value_json=json.dumps(payload), updated_at=utcnow())
        db.add(rec)
    else:
        rec.value_json = json.dumps(payload)
        rec.updated_at = utcnow()
    db.commit()
    return dict(payload)
