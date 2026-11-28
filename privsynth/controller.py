"""E5: fixed vs random vs standard-Optuna (penalty) vs constrained-Optuna ('adaptive'), equal trial budget.
Selection uses controller partitions only; each method's winner is confirmed once on untouched final partitions (+ shadow MIA)."""
import time, numpy as np, optuna
from .adaptive import evaluate_config, make_ctx, feasible, _emit_progress
optuna.logging.set_verbosity(optuna.logging.WARNING)
FIXED = [("ctgan", dict(epochs=30, batch_size=500)), ("tvae", dict(epochs=30, batch_size=500)), ("diffusion", dict(epochs=30, hidden=128))]

def _cfg(t):
    m = t.suggest_categorical("model", ["ctgan", "tvae", "diffusion"]); ep = t.suggest_int("epochs", 5, 60, step=5)
    return m, (dict(epochs=ep, hidden=t.suggest_categorical("hidden", [64, 128, 256])) if m == "diffusion" else dict(epochs=ep, batch_size=t.suggest_categorical("bs", [100, 250, 500])))

def _viol(r, T): return [r["privacy_risk"] - T[1], T[0] - r["utility"]["utility"], r["rare_auc"] - T[2], T[3] - r["validity"]["validity"]]

def search(P, ctx, kind, budget, T, seed, progress=None, device=None, on_config=None):
    hist = []; t_start = time.time()
    def obj(t):
        idx = len(hist); eta = ((time.time() - t_start) / idx) * (budget - idx) if idx > 0 else None
        syn_holder = {}
        m, p = _cfg(t); r = evaluate_config(m, p, P, ctx, "ctrl", seed, kind, progress=progress, device=device,
                                             on_syn=lambda s: syn_holder.setdefault("syn", s), _completed=idx, _total=budget, _eta=eta)
        r["feasible"] = feasible(r, *T); hist.append(r); v = _viol(r, T)
        if on_config is not None: on_config(r, syn_holder.get("syn"))
        # Emit constraints via set_constraints (Optuna ≥4.3; replaces deprecated constraints_func)
        try:
            t.set_constraints(v)
        except AttributeError:
            t.set_user_attr("c", v)  # fallback for older Optuna
        return r["utility"]["utility"] - (2 * sum(max(0, x) for x in v) if kind == "tpe_penalty" else 0)
    k = dict(seed=seed, n_startup_trials=max(2, budget // 3))
    sam = {"adaptive": lambda: optuna.samplers.TPESampler(**k),
           "tpe_penalty": lambda: optuna.samplers.TPESampler(**k), "random": lambda: optuna.samplers.RandomSampler(seed=seed)}[kind]()
    optuna.create_study(direction="maximize", sampler=sam).optimize(obj, n_trials=budget); return hist

def compare(df, target, budget=12, seeds=(0, 1, 2, 3, 4), T=(0.9, 0.55, 0.6, 0.7), dataset="demo", progress=None, device=None):
    rows = []
    for s in seeds:
        _emit_progress(progress, "split_data", 0, budget, None, f"Splitting dataset for seed {s}")
        P, ctx = make_ctx(df, target, s, dataset); H = {"fixed": []}
        for idx, (m, p) in enumerate(FIXED):
            r = evaluate_config(m, p, P, ctx, "ctrl", s, "fixed", progress=progress, device=device, _completed=idx, _total=len(FIXED))
            r["feasible"] = feasible(r, *T); H["fixed"].append(r)
        for kind in ("random", "tpe_penalty", "adaptive"): H[kind] = search(P, ctx, kind, budget, T, s, progress=progress, device=device)
        for kind, h in H.items():
            ok = [r for r in h if r["feasible"]]; b = max(ok, key=lambda r: r["utility"]["utility"]) if ok else None
            f = evaluate_config(b["model"], b["params"], P, ctx, "final", s, kind, shadow=True, progress=progress, device=device) if b else None
            rows.append(dict(method=kind, seed=s, found_feasible=bool(b), ctrl_utility=b and b["utility"]["utility"], final_feasible=bool(f and feasible(f, *T)),
                             final_utility=f and f["utility"]["utility"], final_risk=f and f["privacy_risk"], final_shadow_auc=f and f["shadow_mia"]["auc"],
                             final_rare_auc=f and f["rare_auc"], final_validity=f and f["validity"]["validity"]))
    summ = {}
    for k in {r["method"] for r in rows}:
        R = [r for r in rows if r["method"] == k]; fu = [r["final_utility"] for r in R if r["final_feasible"]]
        summ[k] = dict(found_rate=float(np.mean([r["found_feasible"] for r in R])), final_feasible_rate=float(np.mean([r["final_feasible"] for r in R])),
                       mean_final_utility_when_feasible=float(np.mean(fu)) if fu else None, n_seeds=len(R))
    return dict(summary=summ, rows=rows)
