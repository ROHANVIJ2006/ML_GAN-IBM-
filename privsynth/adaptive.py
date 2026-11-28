import time, uuid, json, numpy as np, torch
from .generators import REGISTRY
from .attacks import run_mia, rare_record_mia, shadow_mia
from .evaluate import fidelity, utility
from .validity import validity_report, postprocess, near_dup_rate
from .data import Enc, split_nested, cat_cols
from .store import log_run

DEFAULT_GRID = [("ctgan", dict(epochs=e, batch_size=250)) for e in (30, 100)] + [("tvae", dict(epochs=e)) for e in (30, 100)] + \
               [("diffusion", dict(epochs=e)) for e in (50, 150)]
PROGRESS_STEPS = ("split_data", "train_generators", "privacy_attacks", "evaluate", "confirm_winner")

def _emit_progress(progress, step, completed_configs=0, total_configs=0, eta_seconds=None, message=""):
    if progress is None: return
    progress(dict(step=step, step_index=PROGRESS_STEPS.index(step) + 1, total_steps=len(PROGRESS_STEPS),
                  completed_configs=completed_configs, total_configs=total_configs, eta_seconds=eta_seconds, message=message))

def _make_gen(name, params, device=None):
    kw = dict(params)
    if device in ("cpu", "cuda"):
        if name in ("diffusion", "dp_diffusion") and "device" not in kw: kw["device"] = device
        elif name in ("ctgan", "tvae") and "enable_gpu" not in kw: kw["enable_gpu"] = (device == "cuda")
    return REGISTRY[name](**kw)

def make_ctx(df, target=None, seed=0, dataset="demo", cats=None, experiment_type="classification"):
    P = split_nested(df, target, seed, experiment_type=experiment_type)
    cats = list(cats) if cats is not None else cat_cols(df, target)
    return P, dict(cats=cats, target=target, enc=Enc(P["aux"], cats), dataset=dataset, experiment_type=experiment_type)   # attacker-side encoder fit on aux only

def evaluate_config(name, params, P, ctx, stage="ctrl", seed=0, strategy="-", shadow=False,
                    progress=None, device=None, on_syn=None, _completed=0, _total=0, _eta=None):
    c = "c" if stage == "ctrl" else "f"; tr, cats, enc, target = P["tr"], ctx["cats"], ctx["enc"], ctx["target"]; h = len(tr) // 2
    mem = tr.iloc[:h] if stage == "ctrl" else tr.iloc[h:]; non, te = P["ho_" + c], P["te_" + c]
    np.random.seed(seed); torch.manual_seed(seed); t0 = time.time()
    _emit_progress(progress, "confirm_winner" if stage == "final" else "train_generators", _completed, _total, _eta, f"Training {name} ({stage})")
    gen = _make_gen(name, params, device).fit(tr, cats)
    raw = gen.sample(len(tr))[tr.columns]; val = validity_report(raw, tr, cats); syn = postprocess(raw, tr, cats)
    if on_syn is not None: on_syn(syn)
    _emit_progress(progress, "confirm_winner" if stage == "final" else "privacy_attacks", _completed, _total, _eta, f"Running MIA on {name} ({stage})")
    mia = run_mia(enc, syn, mem, non, seed=seed); rare = rare_record_mia(enc, syn, mem, non, P["aux"])
    _emit_progress(progress, "confirm_winner" if stage == "final" else "evaluate", _completed, _total, _eta, f"Evaluating utility & fidelity for {name} ({stage})")
    u = utility(tr, syn, te, target, cats, experiment_type=ctx.get("experiment_type", "classification"))
    dp_budget = gen.privacy_spent() if hasattr(gen, "privacy_spent") else None
    r = dict(model=name, params=params, stage=stage, seconds=round(time.time() - t0, 1), fidelity=fidelity(tr, syn, cats), utility=u, mia=mia, rare=rare,
             validity=val, near_dup_rate=near_dup_rate(enc, syn, tr), privacy_risk=max(v["auc"] for v in mia.values()),
             rare_auc=(rare["rare"]["auc"] or .5))
    if dp_budget is not None: r["privacy_budget"] = dp_budget
    if shadow: r["shadow_mia"] = shadow_mia(lambda: _make_gen(name, params, device), cats, P["aux"], enc, syn, mem, non, seed=seed)
    log_run(dict(run_id=uuid.uuid4().hex[:8], dataset=ctx["dataset"], strategy=strategy, stage=stage, generator=name, seed=seed, params=json.dumps(params),
                 utility=u["utility"], overall_mia_auc=r["privacy_risk"], rare_mia_auc=r["rare_auc"], shadow_mia_auc=r.get("shadow_mia", {}).get("auc", ""),
                 validity_raw=val["validity"], near_dup_rate=r["near_dup_rate"], fidelity=r["fidelity"]["fidelity"], seconds=r["seconds"],
                 privacy_budget=json.dumps(dp_budget) if dp_budget is not None else ""))
    return r

def feasible(r, tu, tp, tr_, tv): return r["utility"]["utility"] >= tu and r["privacy_risk"] <= tp and r["rare_auc"] <= tr_ and r["validity"]["validity"] >= tv

def adaptive_search(df, target, grid=None, tau_u=0.9, tau_p=0.55, tau_r=0.6, tau_v=0.7, seed=0, log=print,
                    progress=None, device=None, on_config=None, on_final=None):
    """Grid evaluation on the CONTROLLER partitions, then the best feasible config is re-evaluated on untouched FINAL partitions + shadow MIA."""
    items = list(grid or DEFAULT_GRID); total = len(items); t_start = time.time()
    _emit_progress(progress, "split_data", 0, total, None, "Splitting dataset into nested partitions")
    P, ctx = make_ctx(df, target, seed); hist = []
    for idx, (name, p) in enumerate(items):
        eta = ((time.time() - t_start) / idx) * (total - idx) if idx > 0 else None
        syn_holder = {}
        r = evaluate_config(name, p, P, ctx, "ctrl", seed, "grid", progress=progress, device=device,
                            on_syn=lambda s: syn_holder.setdefault("syn", s), _completed=idx, _total=total, _eta=eta)
        r["feasible"] = feasible(r, tau_u, tau_p, tau_r, tau_v); hist.append(r)
        if on_config is not None: on_config(r, syn_holder.get("syn"))
        log(f"{name} {p}: U={r['utility']['utility']:.3f} AUC={r['privacy_risk']:.3f} rare={r['rare_auc']:.3f} V={r['validity']['validity']:.2f} ok={r['feasible']}")
    ok = [r for r in hist if r["feasible"]]; best = max(ok, key=lambda r: r["utility"]["utility"]) if ok else None
    final_syn = {}
    final = evaluate_config(best["model"], best["params"], P, ctx, "final", seed, "grid", shadow=True,
                            progress=progress, device=device, on_syn=lambda s: final_syn.setdefault("syn", s),
                            _completed=total, _total=total, _eta=0.0) if best else None
    if final:
        final["feasible"] = feasible(final, tau_u, tau_p, tau_r, tau_v)
        if on_final is not None: on_final(final, final_syn.get("syn"))
    return dict(results=hist, recommended=best, final_confirmation=final)
