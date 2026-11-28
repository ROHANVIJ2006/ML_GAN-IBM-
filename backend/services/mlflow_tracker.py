"""Optional MLflow tracking for PrivSynth experiments.

Tracking is DISABLED by default.  Enable it by setting:
    MLFLOW_TRACKING_URI=http://localhost:5000   (or any MLflow server / file URI)

When enabled, every PrivSynth experiment becomes an MLflow *run* tagged with:
  • experiment_id, dataset_id, strategy, seeds, tau_* thresholds, device
  • one nested MLflow run per evaluated configuration (utility, privacy_risk, …)
  • the best configuration's params and final metrics logged on the parent run

If MLflow is not installed or tracking URI is not set, every public function is
a no-op — callers never need to guard with try/except.
"""
from __future__ import annotations

import json
import os
from typing import Any

_ENABLED: bool | None = None  # cached after first call


def _enabled() -> bool:
    global _ENABLED
    if _ENABLED is not None:
        return _ENABLED
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if not uri:
        _ENABLED = False
        return False
    try:
        import mlflow  # noqa: F401
        _ENABLED = True
    except ImportError:
        _ENABLED = False
    return _ENABLED


def _mlflow():
    import mlflow
    return mlflow


# ── Public API ─────────────────────────────────────────────────────────────

def start_experiment_run(
    exp_id: str,
    dataset_name: str,
    strategy: str,
    seeds: list[int],
    tau_u: float,
    tau_p: float,
    tau_r: float,
    tau_v: float,
    budget: int,
    device: str,
) -> str | None:
    """Start a top-level MLflow run for a PrivSynth experiment.

    Returns the MLflow run ID string, or None if tracking is disabled.
    """
    if not _enabled():
        return None
    ml = _mlflow()
    ml.set_experiment("PrivSynth")
    run = ml.start_run(run_name=f"exp-{exp_id}", tags={
        "privsynth.experiment_id": exp_id,
        "privsynth.dataset": dataset_name,
        "privsynth.strategy": strategy,
    })
    ml.log_params({
        "strategy": strategy,
        "seeds": json.dumps(seeds),
        "tau_u": tau_u,
        "tau_p": tau_p,
        "tau_r": tau_r,
        "tau_v": tau_v,
        "budget": budget,
        "device": device,
    })
    return run.info.run_id


def log_config_result(
    mlflow_run_id: str | None,
    config_index: int,
    result: dict[str, Any],
) -> None:
    """Log a single evaluated configuration as a nested MLflow run."""
    if not _enabled() or mlflow_run_id is None:
        return
    ml = _mlflow()
    with ml.start_run(nested=True, run_name=f"config-{config_index}",
                      tags={"privsynth.model": result.get("model", "?"),
                            "privsynth.stage": result.get("stage", "ctrl")}):
        params = result.get("params", {})
        ml.log_params({f"param_{k}": v for k, v in params.items()})
        utility_dict = result.get("utility", {})
        utility_val = utility_dict.get("utility") if isinstance(utility_dict, dict) else utility_dict
        ml.log_metrics({
            "utility": float(utility_val) if utility_val is not None else 0.0,
            "privacy_risk": float(result.get("privacy_risk", 0.5)),
            "rare_auc": float(result.get("rare_auc", 0.5)),
            "validity": float(result.get("validity", {}).get("validity", 0.0)
                              if isinstance(result.get("validity"), dict) else result.get("validity", 0.0)),
            "fidelity": float(result.get("fidelity", {}).get("fidelity", 0.0)
                              if isinstance(result.get("fidelity"), dict) else result.get("fidelity", 0.0)),
            "feasible": float(bool(result.get("feasible", False))),
            "seconds": float(result.get("seconds", 0.0)),
        }, step=config_index)


def log_final_metrics(
    mlflow_run_id: str | None,
    total_configs: int,
    feasible_count: int,
    recommended: dict[str, Any] | None,
    final_confirmation: dict[str, Any] | None,
) -> None:
    """Log summary metrics on the parent run and end it."""
    if not _enabled() or mlflow_run_id is None:
        return
    ml = _mlflow()
    with ml.start_run(run_id=mlflow_run_id):
        ml.log_metrics({
            "total_configs": float(total_configs),
            "feasible_configs": float(feasible_count),
        })
        if recommended:
            utility_dict = recommended.get("utility", {})
            utility_val = utility_dict.get("utility") if isinstance(utility_dict, dict) else utility_dict
            ml.log_metrics({
                "recommended_utility": float(utility_val) if utility_val is not None else 0.0,
                "recommended_privacy_risk": float(recommended.get("privacy_risk", 0.5)),
            })
            rec_params = recommended.get("params", {})
            ml.log_params({f"best_{k}": v for k, v in rec_params.items()})
            ml.log_param("best_model", recommended.get("model", "?"))
        if final_confirmation:
            utility_dict = final_confirmation.get("utility", {})
            utility_val = utility_dict.get("utility") if isinstance(utility_dict, dict) else utility_dict
            ml.log_metrics({
                "final_utility": float(utility_val) if utility_val is not None else 0.0,
                "final_privacy_risk": float(final_confirmation.get("privacy_risk", 0.5)),
                "final_feasible": float(bool(final_confirmation.get("feasible", False))),
            })
        ml.end_run()


def end_run_on_error(mlflow_run_id: str | None, error_message: str) -> None:
    """Mark an MLflow run as FAILED with an error tag."""
    if not _enabled() or mlflow_run_id is None:
        return
    ml = _mlflow()
    try:
        with ml.start_run(run_id=mlflow_run_id):
            ml.set_tag("privsynth.error", error_message[:500])
            ml.end_run(status="FAILED")
    except Exception:
        pass  # never let MLflow errors surface to the user
