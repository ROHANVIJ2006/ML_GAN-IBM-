from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from privsynth.adaptive import DEFAULT_GRID, _emit_progress, adaptive_search, evaluate_config, feasible, make_ctx
from privsynth.controller import FIXED, search as controller_search
from privsynth.data import cat_cols

from ..config import PROGRESS_STEPS, get_paths
from ..db import get_session_factory
from ..models import AuditLogRecord, ConfigRecord, DatasetRecord, ExperimentRecord, utcnow
from .datasets import _parse_schema, get_dataset_record
from . import mlflow_tracker

_CANCEL_EVENTS: dict[str, threading.Event] = {}
_LOCK = threading.Lock()


class _ExperimentCancelled(Exception):
    pass


def _default_progress(step: str = "queued", message: str = "Queued") -> dict[str, Any]:
    idx = PROGRESS_STEPS.index(step) + 1 if step in PROGRESS_STEPS else 0
    return {
        "step": step,
        "step_index": idx,
        "total_steps": len(PROGRESS_STEPS),
        "completed_configs": 0,
        "total_configs": 0,
        "eta_seconds": None,
        "message": message,
    }


def _normalize_seeds(seeds: int | list[int]) -> list[int]:
    if isinstance(seeds, int):
        if seeds < 1 or seeds > 20:
            raise HTTPException(status_code=400, detail="Integer seeds count must be between 1 and 20.")
        return list(range(seeds))
    if not seeds:
        raise HTTPException(status_code=400, detail="seeds list cannot be empty.")
    return [int(s) for s in seeds]


def _exp_to_summary(exp: ExperimentRecord) -> dict[str, Any]:
    try:
        progress = json.loads(exp.progress_json or "{}")
    except json.JSONDecodeError:
        progress = {}
    if not progress:
        progress = _default_progress(exp.status if exp.status in PROGRESS_STEPS else "queued", exp.status)
    return {
        "id": exp.id,
        "dataset_id": exp.dataset_id,
        "target": exp.target,
        "experiment_type": getattr(exp, "experiment_type", "classification") or "classification",
        "strategy": exp.strategy,
        "status": exp.status,
        "tau_u": exp.tau_u,
        "tau_p": exp.tau_p,
        "tau_r": exp.tau_r,
        "tau_v": exp.tau_v,
        "budget": exp.budget,
        "seeds": json.loads(exp.seeds_json),
        "device": exp.device,
        "max_rows": exp.max_rows,
        "progress": progress,
        "recommended_config_id": exp.recommended_config_id,
        "final_config_id": exp.final_config_id,
        "error_message": exp.error_message,
        "created_at": exp.created_at.isoformat(),
        "started_at": exp.started_at.isoformat() if exp.started_at else None,
        "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
    }


def _cfg_to_summary(cfg: ConfigRecord) -> dict[str, Any]:
    try:
        m = json.loads(cfg.metrics_json or "{}")
    except json.JSONDecodeError:
        m = {}
    return {
        "id": cfg.id,
        "experiment_id": cfg.experiment_id,
        "seed": cfg.seed,
        "model": cfg.model,
        "params": json.loads(cfg.params_json),
        "stage": cfg.stage,
        "strategy": cfg.strategy,
        "feasible": cfg.feasible,
        "seconds": cfg.seconds,
        "utility": cfg.utility_score,
        "privacy_risk": cfg.privacy_risk,
        "rare_auc": cfg.rare_auc,
        "validity": cfg.validity_score,
        "fidelity": cfg.fidelity_score,
        "near_dup_rate": cfg.near_dup_rate,
        "privacy_budget": m.get("privacy_budget"),
    }


def _cfg_to_detail(cfg: ConfigRecord) -> dict[str, Any]:
    m = json.loads(cfg.metrics_json)
    return {
        "id": cfg.id,
        "experiment_id": cfg.experiment_id,
        "seed": cfg.seed,
        "model": cfg.model,
        "params": json.loads(cfg.params_json),
        "stage": cfg.stage,
        "strategy": cfg.strategy,
        "feasible": cfg.feasible,
        "seconds": cfg.seconds,
        "fidelity": m.get("fidelity", {}),
        "utility": m.get("utility", {}),
        "mia": m.get("mia", {}),
        "privacy_risk": cfg.privacy_risk,
        "shadow_mia": m.get("shadow_mia"),
        "rare_record_groups": m.get("rare", {}),
        "rare_auc": cfg.rare_auc,
        "validity": m.get("validity", {}),
        "near_dup_rate": cfg.near_dup_rate,
        "privacy_budget": m.get("privacy_budget"),
    }


def aggregate_multi_seed(cfgs: list[ConfigRecord]) -> list[dict[str, Any]]:
    """Aggregate controller-stage configs across seeds by (model, params)."""
    import statistics

    groups: dict[tuple[str, str], list[ConfigRecord]] = {}
    for c in cfgs:
        if c.stage != "ctrl":
            continue
        groups.setdefault((c.model, c.params_json), []).append(c)

    summary: list[dict[str, Any]] = []
    for (model, params_json), items in groups.items():
        seeds = sorted({c.seed for c in items})
        u_vals = [float(c.utility_score) for c in items]
        p_vals = [float(c.privacy_risk) for c in items]
        r_vals = [float(c.rare_auc) for c in items]
        v_vals = [float(c.validity_score) for c in items]
        f_vals = [float(c.fidelity_score) for c in items]
        dp_budget = None
        for c in items:
            try:
                m = json.loads(c.metrics_json or "{}")
            except json.JSONDecodeError:
                m = {}
            if m.get("privacy_budget"):
                dp_budget = m["privacy_budget"]
                break
        summary.append({
            "model": model,
            "params": json.loads(params_json),
            "n_seeds": len(seeds),
            "n_runs": len(items),
            "seeds": seeds,
            "feasible_rate": round(sum(1 for c in items if c.feasible) / len(items), 4),
            "utility_mean": round(statistics.mean(u_vals), 4),
            "utility_std": round(statistics.pstdev(u_vals), 4) if len(u_vals) > 1 else 0.0,
            "privacy_risk_mean": round(statistics.mean(p_vals), 4),
            "privacy_risk_std": round(statistics.pstdev(p_vals), 4) if len(p_vals) > 1 else 0.0,
            "rare_auc_mean": round(statistics.mean(r_vals), 4),
            "rare_auc_std": round(statistics.pstdev(r_vals), 4) if len(r_vals) > 1 else 0.0,
            "validity_mean": round(statistics.mean(v_vals), 4),
            "fidelity_mean": round(statistics.mean(f_vals), 4),
            "privacy_budget": dp_budget,
        })
    return summary


def _save_config_record(
    exp_id: str,
    seed: int,
    strategy: str,
    result: dict[str, Any],
    syn_df: pd.DataFrame | None,
) -> ConfigRecord:
    cfg_id = uuid.uuid4().hex[:12]
    syn_dir = get_paths().synthetic_dir / exp_id
    syn_dir.mkdir(parents=True, exist_ok=True)
    syn_path_str: str | None = None
    if syn_df is not None:
        syn_path = syn_dir / f"config_{cfg_id}.csv"
        syn_df.to_csv(syn_path, index=False)
        syn_path_str = str(syn_path)

    metrics_payload = {
        "fidelity": result["fidelity"],
        "utility": result["utility"],
        "mia": result["mia"],
        "rare": result["rare"],
        "validity": result["validity"],
        "shadow_mia": result.get("shadow_mia"),
        "privacy_budget": result.get("privacy_budget"),
    }
    rec = ConfigRecord(
        id=cfg_id,
        experiment_id=exp_id,
        seed=seed,
        model=result["model"],
        params_json=json.dumps(result["params"]),
        stage=result["stage"],
        strategy=strategy,
        feasible=bool(result.get("feasible", False)),
        seconds=float(result["seconds"]),
        utility_score=float(result["utility"]["utility"]),
        privacy_risk=float(result["privacy_risk"]),
        rare_auc=float(result["rare_auc"]),
        validity_score=float(result["validity"]["validity"]),
        fidelity_score=float(result["fidelity"]["fidelity"]),
        near_dup_rate=float(result["near_dup_rate"]),
        metrics_json=json.dumps(metrics_payload, default=str),
        synthetic_path=syn_path_str,
    )
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        db.add(rec)
        db.commit()
        db.refresh(rec)
    return rec


def _update_experiment_progress(exp_id: str, payload: dict[str, Any]) -> None:
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        exp = db.get(ExperimentRecord, exp_id)
        if exp is not None:
            exp.progress_json = json.dumps(payload)
            db.commit()


def _run_experiment_worker(
    exp_id: str,
    dataset_name: str,
    df: pd.DataFrame,
    target: str,
    cats: list[str],
    strategy: str,
    tau_u: float,
    tau_p: float,
    tau_r: float,
    tau_v: float,
    budget: int,
    seeds: list[int],
    device: str,
    cancel_event: threading.Event,
    dp_configs: list[tuple[str, dict[str, Any]]] | None = None,
    experiment_type: str = "classification",
) -> None:
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        exp = db.get(ExperimentRecord, exp_id)
        if exp is None:
            return
        exp.status = "running"
        exp.started_at = utcnow()
        exp.progress_json = json.dumps(_default_progress("split_data", "Starting experiment"))
        db.commit()

    def progress_cb(payload: dict[str, Any]) -> None:
        if cancel_event.is_set():
            raise _ExperimentCancelled()
        _update_experiment_progress(exp_id, payload)

    resolved_device = None if device == "auto" else device
    T = (tau_u, tau_p, tau_r, tau_v)

    # Start optional MLflow run (no-op when MLFLOW_TRACKING_URI is not set)
    mlflow_run_id = mlflow_tracker.start_experiment_run(
        exp_id=exp_id, dataset_name=dataset_name, strategy=strategy,
        seeds=seeds, tau_u=tau_u, tau_p=tau_p, tau_r=tau_r, tau_v=tau_v,
        budget=budget, device=device,
    )

    try:
        best_ctrl_pair: tuple[dict[str, Any], ConfigRecord, pd.DataFrame | None, int] | None = None
        ctrl_records: list[tuple[dict[str, Any], ConfigRecord, pd.DataFrame | None, int]] = []

        for seed in seeds:
            if cancel_event.is_set():
                raise _ExperimentCancelled()

            _emit_progress(progress_cb, "split_data", len(ctrl_records), budget * len(seeds), None, f"Splitting partitions (seed={seed})")
            P, ctx = make_ctx(df, target or None, seed, dataset=dataset_name, cats=cats, experiment_type=experiment_type)

            def _record_ctrl(res: dict[str, Any], syn_df: pd.DataFrame | None, s: int = seed) -> None:
                rec = _save_config_record(exp_id, s, strategy, res, syn_df)
                ctrl_records.append((res, rec, syn_df, s))
                mlflow_tracker.log_config_result(mlflow_run_id, len(ctrl_records) - 1, res)
                if cancel_event.is_set():
                    raise _ExperimentCancelled()

            if strategy == "grid":
                total_grid = len(DEFAULT_GRID) * len(seeds)
                for _idx, (name, params) in enumerate(DEFAULT_GRID):
                    syn_holder: dict[str, pd.DataFrame] = {}
                    r = evaluate_config(
                        name, params, P, ctx, "ctrl", seed, "grid",
                        progress=progress_cb, device=resolved_device,
                        on_syn=lambda s_df, h=syn_holder: h.setdefault("syn", s_df),
                        _completed=len(ctrl_records), _total=total_grid,
                    )
                    r["feasible"] = feasible(r, *T)
                    _record_ctrl(r, syn_holder.get("syn"))
            elif strategy == "fixed":
                total_fixed = len(FIXED) * len(seeds)
                for _idx, (name, params) in enumerate(FIXED):
                    syn_holder = {}
                    r = evaluate_config(
                        name, params, P, ctx, "ctrl", seed, "fixed",
                        progress=progress_cb, device=resolved_device,
                        on_syn=lambda s_df, h=syn_holder: h.setdefault("syn", s_df),
                        _completed=len(ctrl_records), _total=total_fixed,
                    )
                    r["feasible"] = feasible(r, *T)
                    _record_ctrl(r, syn_holder.get("syn"))
            elif strategy == "dp_sgd":
                configs_to_run = dp_configs or []
                total_dp = len(configs_to_run) * len(seeds)
                for _idx, (name, params) in enumerate(configs_to_run):
                    syn_holder = {}
                    r = evaluate_config(
                        name, params, P, ctx, "ctrl", seed, "dp_sgd",
                        progress=progress_cb, device=resolved_device,
                        on_syn=lambda s_df, h=syn_holder: h.setdefault("syn", s_df),
                        _completed=len(ctrl_records), _total=total_dp,
                    )
                    r["feasible"] = feasible(r, *T)
                    _record_ctrl(r, syn_holder.get("syn"))
            else:
                controller_search(
                    P, ctx, strategy, budget, T, seed,
                    progress=progress_cb, device=resolved_device,
                    on_config=lambda r, s_df: _record_ctrl(r, s_df),
                )

        feasible_ctrls = [item for item in ctrl_records if item[0]["feasible"]]
        final_rec: ConfigRecord | None = None
        recommended_syn_path: str | None = None

        if feasible_ctrls:
            best_ctrl_pair = max(feasible_ctrls, key=lambda item: item[0]["utility"]["utility"])
            best_res, best_cfg_rec, _best_syn, best_seed = best_ctrl_pair
            P_best, ctx_best = make_ctx(df, target or None, best_seed, dataset=dataset_name, cats=cats, experiment_type=experiment_type)
            final_syn_holder: dict[str, pd.DataFrame] = {}
            final_res = evaluate_config(
                best_res["model"], best_res["params"], P_best, ctx_best,
                stage="final", seed=best_seed, strategy=strategy, shadow=True,
                progress=progress_cb, device=resolved_device,
                on_syn=lambda s_df: final_syn_holder.setdefault("syn", s_df),
                _completed=len(ctrl_records), _total=len(ctrl_records), _eta=0.0,
            )
            final_res["feasible"] = feasible(final_res, *T)
            final_rec = _save_config_record(exp_id, best_seed, strategy, final_res, final_syn_holder.get("syn"))

            syn_to_save = final_syn_holder.get("syn")
            if syn_to_save is not None:
                rec_dir = get_paths().synthetic_dir / exp_id
                rec_dir.mkdir(parents=True, exist_ok=True)
                rec_path = rec_dir / "recommended.csv"
                syn_to_save.to_csv(rec_path, index=False)
                recommended_syn_path = str(rec_path)

        with SessionLocal() as db:
            exp = db.get(ExperimentRecord, exp_id)
            if exp is None:
                return
            ds = db.get(DatasetRecord, exp.dataset_id)
            cfgs = db.scalars(select(ConfigRecord).where(ConfigRecord.experiment_id == exp_id).order_by(ConfigRecord.created_at.asc())).all()
            exp.status = "done"
            exp.completed_at = utcnow()
            exp.recommended_config_id = best_ctrl_pair[1].id if best_ctrl_pair else None
            exp.final_config_id = final_rec.id if final_rec else None
            exp.synthetic_path = recommended_syn_path
            exp.progress_json = json.dumps({
                "step": "done",
                "step_index": len(PROGRESS_STEPS),
                "total_steps": len(PROGRESS_STEPS),
                "completed_configs": len(ctrl_records),
                "total_configs": len(ctrl_records),
                "eta_seconds": 0.0,
                "message": "Experiment completed",
            })

            report_dir = get_paths().results_dir / exp_id
            report_dir.mkdir(parents=True, exist_ok=True)
            report_path = report_dir / "report.json"
            report_payload = build_report_payload(exp, ds, cfgs)
            report_path.write_text(json.dumps(report_payload, indent=2, default=str), encoding="utf-8")
            exp.report_path = str(report_path)
            db.commit()

        # Log final summary to MLflow (no-op when disabled)
        rec_detail = build_report_payload(exp, None, []).get("recommended") if feasible_ctrls else None
        fin_detail = None
        if final_rec:
            fin_detail = _cfg_to_detail(final_rec)
        mlflow_tracker.log_final_metrics(
            mlflow_run_id=mlflow_run_id,
            total_configs=len(ctrl_records),
            feasible_count=sum(1 for item in ctrl_records if item[0].get("feasible")),
            recommended=_cfg_to_detail(best_ctrl_pair[1]) if best_ctrl_pair else None,
            final_confirmation=fin_detail,
        )

    except _ExperimentCancelled:
        with SessionLocal() as db:
            exp = db.get(ExperimentRecord, exp_id)
            if exp is not None:
                exp.status = "cancelled"
                exp.completed_at = utcnow()
                exp.progress_json = json.dumps({
                    "step": "cancelled",
                    "step_index": 0,
                    "total_steps": len(PROGRESS_STEPS),
                    "completed_configs": 0,
                    "total_configs": 0,
                    "eta_seconds": None,
                    "message": "Experiment cancelled by user",
                })
                db.commit()
    except Exception as exc:
        with SessionLocal() as db:
            exp = db.get(ExperimentRecord, exp_id)
            if exp is not None:
                exp.status = "error"
                exp.error_message = str(exc)
                exp.completed_at = utcnow()
                exp.progress_json = json.dumps({
                    "step": "error",
                    "step_index": 0,
                    "total_steps": len(PROGRESS_STEPS),
                    "completed_configs": 0,
                    "total_configs": 0,
                    "eta_seconds": None,
                    "message": str(exc),
                })
                db.commit()
        mlflow_tracker.end_run_on_error(mlflow_run_id, str(exc))
    finally:
        with _LOCK:
            _CANCEL_EVENTS.pop(exp_id, None)


def _prepare_experiment_input(
    db: Session,
    dataset_id: str,
    target_override: str | None,
    device: str,
    max_rows: int,
    seeds_input: int | list[int],
    experiment_type: str = "classification",
) -> tuple[DatasetRecord, pd.DataFrame, str, list[str], list[int]]:
    ds = get_dataset_record(db, dataset_id, require_raw=True)
    schema = _parse_schema(ds)
    target = "" if experiment_type == "unsupervised" else (target_override or schema.get("target") or "")
    if experiment_type != "unsupervised" and not target:
        raise HTTPException(status_code=400, detail="target column must be provided or configured on the dataset schema.")

    if device == "cuda" and not torch.cuda.is_available():
        raise HTTPException(status_code=400, detail="device='cuda' requested, but CUDA is not available on this host.")

    df = pd.read_csv(ds.raw_path, sep=None, engine="python")
    drop_cols = [c for c in schema.get("drop_columns", []) if c in df.columns and c != target]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    df = df.dropna().drop_duplicates().reset_index(drop=True)

    if experiment_type != "unsupervised" and target not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target column '{target}' not found in dataset.")
    if len(df.columns) < 2:
        raise HTTPException(status_code=400, detail="Dataset needs at least 2 usable columns.")
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=0).reset_index(drop=True)
    if len(df) < 50:
        raise HTTPException(status_code=400, detail="Dataset needs at least 50 rows after dropna/dedup for split_nested.")
    if experiment_type == "classification":
        vc = df[target].value_counts()
        if len(vc) < 2 or int(vc.min()) < 10:
            raise HTTPException(status_code=400, detail="Target column must have at least 2 classes with >=10 rows each for stratified nested splitting.")
    elif experiment_type == "regression":
        if not pd.api.types.is_numeric_dtype(df[target]):
            try:
                df[target] = pd.to_numeric(df[target])
            except (ValueError, TypeError) as exc:
                raise HTTPException(status_code=400, detail=f"Regression target '{target}' must be numeric.") from exc
        if df[target].nunique() < 2:
            raise HTTPException(status_code=400, detail=f"Regression target '{target}' must have at least 2 distinct values.")

    seeds = _normalize_seeds(seeds_input)
    default_cats = set(cat_cols(df, target or None))
    overrides = schema.get("column_types", {})
    cats = [
        c for c in df.columns
        if (overrides[c] == "categorical" if c in overrides else c in default_cats)
    ]
    return ds, df, target, cats, seeds


def _launch_experiment_record(
    db: Session,
    ds: DatasetRecord,
    df: pd.DataFrame,
    target: str,
    cats: list[str],
    seeds: list[int],
    strategy: str,
    budget: int,
    tau_u: float,
    tau_p: float,
    tau_r: float,
    tau_v: float,
    device: str,
    max_rows: int,
    audit_action: str,
    audit_details: dict[str, Any],
    dp_configs: list[tuple[str, dict[str, Any]]] | None = None,
    experiment_type: str = "classification",
) -> dict[str, Any]:
    exp_id = uuid.uuid4().hex[:12]
    exp = ExperimentRecord(
        id=exp_id,
        dataset_id=ds.id,
        target=target,
        experiment_type=experiment_type,
        strategy=strategy,
        status="queued",
        tau_u=tau_u,
        tau_p=tau_p,
        tau_r=tau_r,
        tau_v=tau_v,
        budget=budget,
        seeds_json=json.dumps(seeds),
        device=device,
        max_rows=max_rows,
        progress_json=json.dumps(_default_progress("queued", "Experiment queued")),
    )
    db.add(exp)
    db.add(AuditLogRecord(action=audit_action, dataset_id=ds.id, experiment_id=exp_id, details=json.dumps(audit_details)))
    db.commit()
    db.refresh(exp)

    cancel_event = threading.Event()
    with _LOCK:
        _CANCEL_EVENTS[exp_id] = cancel_event

    threading.Thread(
        target=_run_experiment_worker,
        args=(
            exp_id, ds.name, df, target, cats, strategy,
            tau_u, tau_p, tau_r, tau_v,
            budget, seeds, device, cancel_event, dp_configs, experiment_type,
        ),
        daemon=True,
    ).start()

    return _exp_to_summary(exp)


def start_experiment(db: Session, payload: Any) -> dict[str, Any]:
    exp_type = getattr(payload, "experiment_type", "classification") or "classification"
    ds, df, target, cats, seeds = _prepare_experiment_input(
        db, payload.dataset_id, payload.target, payload.device, payload.max_rows, payload.seeds, experiment_type=exp_type,
    )
    return _launch_experiment_record(
        db=db, ds=ds, df=df, target=target, cats=cats, seeds=seeds,
        strategy=payload.strategy, budget=payload.budget,
        tau_u=payload.tau_u, tau_p=payload.tau_p, tau_r=payload.tau_r, tau_v=payload.tau_v,
        device=payload.device, max_rows=payload.max_rows,
        audit_action="start_experiment",
        audit_details={"strategy": payload.strategy, "seeds": seeds, "experiment_type": exp_type},
        experiment_type=exp_type,
    )


def start_dp_experiment(db: Session, payload: Any) -> dict[str, Any]:
    exp_type = getattr(payload, "experiment_type", "classification") or "classification"
    ds, df, target, cats, seeds = _prepare_experiment_input(
        db, payload.dataset_id, payload.target, payload.device, payload.max_rows, payload.seeds, experiment_type=exp_type,
    )
    dp_configs = [
        (
            "dp_diffusion",
            {
                "epochs": payload.epochs,
                "batch_size": payload.batch_size,
                "hidden": payload.hidden,
                "noise_multiplier": float(nm),
                "max_grad_norm": float(payload.max_grad_norm),
                "delta": float(payload.delta),
            },
        )
        for nm in payload.noise_multipliers
    ]
    return _launch_experiment_record(
        db=db, ds=ds, df=df, target=target, cats=cats, seeds=seeds,
        strategy="dp_sgd", budget=len(dp_configs),
        tau_u=payload.tau_u, tau_p=payload.tau_p, tau_r=payload.tau_r, tau_v=payload.tau_v,
        device=payload.device, max_rows=payload.max_rows,
        audit_action="start_dp_experiment",
        audit_details={"noise_multipliers": payload.noise_multipliers, "max_grad_norm": payload.max_grad_norm, "delta": payload.delta, "seeds": seeds, "experiment_type": exp_type},
        dp_configs=dp_configs,
        experiment_type=exp_type,
    )


def list_experiments(db: Session) -> dict[str, Any]:
    rows = db.scalars(select(ExperimentRecord).order_by(ExperimentRecord.created_at.desc())).all()
    items = [_exp_to_summary(r) for r in rows]
    return {"items": items, "total": len(items)}


def get_experiment(db: Session, exp_id: str) -> dict[str, Any]:
    exp = db.get(ExperimentRecord, exp_id)
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found.")
    return _exp_to_summary(exp)


def cancel_experiment(db: Session, exp_id: str) -> dict[str, Any]:
    exp = db.get(ExperimentRecord, exp_id)
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found.")
    if exp.status in ("done", "error", "cancelled"):
        return {"id": exp.id, "status": exp.status, "message": f"Experiment already in terminal state '{exp.status}'."}
    exp.cancel_requested = True
    exp.status = "cancelling"
    db.add(AuditLogRecord(action="cancel_experiment", dataset_id=exp.dataset_id, experiment_id=exp.id, details="{}"))
    db.commit()
    with _LOCK:
        ev = _CANCEL_EVENTS.get(exp_id)
        if ev is not None:
            ev.set()
    return {"id": exp.id, "status": "cancelling", "message": "Cancellation requested."}


def get_experiment_results(db: Session, exp_id: str) -> dict[str, Any]:
    exp = db.get(ExperimentRecord, exp_id)
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found.")
    cfgs = db.scalars(select(ConfigRecord).where(ConfigRecord.experiment_id == exp_id).order_by(ConfigRecord.created_at.asc())).all()
    rec_cfg = next((c for c in cfgs if c.id == exp.recommended_config_id), None)
    fin_cfg = next((c for c in cfgs if c.id == exp.final_config_id), None)
    return {
        "experiment_id": exp.id,
        "status": exp.status,
        "configs": [_cfg_to_summary(c) for c in cfgs],
        "recommended": _cfg_to_detail(rec_cfg) if rec_cfg else None,
        "final_confirmation": _cfg_to_detail(fin_cfg) if fin_cfg else None,
        "multi_seed_summary": aggregate_multi_seed(cfgs),
    }


def get_config_detail(db: Session, exp_id: str, config_id: str) -> dict[str, Any]:
    cfg = db.get(ConfigRecord, config_id)
    if cfg is None or cfg.experiment_id != exp_id:
        raise HTTPException(status_code=404, detail=f"Config '{config_id}' not found for experiment '{exp_id}'.")
    return _cfg_to_detail(cfg)


def get_recommended_synthetic_path(db: Session, exp_id: str) -> Path:
    exp = db.get(ExperimentRecord, exp_id)
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found.")
    if exp.status != "done":
        raise HTTPException(status_code=409, detail=f"Experiment '{exp_id}' is not done (status='{exp.status}').")
    if not exp.synthetic_path or not Path(exp.synthetic_path).exists():
        raise HTTPException(status_code=404, detail="No feasible recommended synthetic dataset was produced for this experiment.")
    return Path(exp.synthetic_path)


def build_report_payload(exp: ExperimentRecord, ds: DatasetRecord | None, cfgs: list[ConfigRecord]) -> dict[str, Any]:
    rec_cfg = next((c for c in cfgs if c.id == exp.recommended_config_id), None)
    fin_cfg = next((c for c in cfgs if c.id == exp.final_config_id), None)
    return {
        "experiment_id": exp.id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "id": exp.dataset_id,
            "name": ds.name if ds else exp.dataset_id,
            "rows": ds.rows if ds else None,
            "cols": ds.cols if ds else None,
            "file_hash": ds.file_hash if ds else None,
            "target": exp.target,
        },
        "settings": {
            "strategy": exp.strategy,
            "tau_u": exp.tau_u,
            "tau_p": exp.tau_p,
            "tau_r": exp.tau_r,
            "tau_v": exp.tau_v,
            "budget": exp.budget,
            "seeds": json.loads(exp.seeds_json),
            "device": exp.device,
            "max_rows": exp.max_rows,
        },
        "total_configs": len(cfgs),
        "feasible_configs": sum(1 for c in cfgs if c.feasible),
        "recommended": _cfg_to_detail(rec_cfg) if rec_cfg else None,
        "final_confirmation": _cfg_to_detail(fin_cfg) if fin_cfg else None,
        "configs": [_cfg_to_summary(c) for c in cfgs],
        "multi_seed_summary": aggregate_multi_seed(cfgs),
        "limitations": [
            "An empirical MIA AUC near 0.5 does not prove formal privacy or differential privacy.",
            (
                "DP-SGD RDP accounting is enabled for generator training steps (Enc normalization is fit on train partition)."
                if exp.strategy == "dp_sgd"
                else "Differential privacy accounting is not enabled in this baseline; no epsilon guarantees are claimed."
            ),
            "Custom Tabular Diffusion Baseline is used unless official TabDDPM comparison is configured.",
            "Synthetic data evaluation does not substitute for legal or regulatory compliance review.",
        ],
    }


def get_experiment_report(db: Session, exp_id: str) -> dict[str, Any]:
    exp = db.get(ExperimentRecord, exp_id)
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{exp_id}' not found.")
    if exp.report_path and Path(exp.report_path).exists():
        return json.loads(Path(exp.report_path).read_text(encoding="utf-8"))
    ds = db.get(DatasetRecord, exp.dataset_id)
    cfgs = db.scalars(select(ConfigRecord).where(ConfigRecord.experiment_id == exp_id).order_by(ConfigRecord.created_at.asc())).all()
    return build_report_payload(exp, ds, cfgs)
