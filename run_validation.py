import argparse, json
from privsynth.data import load_csv, demo_bank
from privsynth.adaptive import make_ctx, evaluate_config
from privsynth.validation import attack_validation
from privsynth.controller import compare
p = argparse.ArgumentParser(); p.add_argument("--csv"); p.add_argument("--target", default="subscribed"); p.add_argument("--dataset", default="demo")
p.add_argument("--rows", type=int, default=10000); p.add_argument("--budget", type=int, default=12); p.add_argument("--seeds", type=int, default=5)
p.add_argument("--out", default="results/validation.json"); a = p.parse_args()
df = load_csv(a.csv) if a.csv else demo_bank(a.rows)
if len(df) > a.rows: df = df.sample(a.rows, random_state=0).reset_index(drop=True)
P, ctx = make_ctx(df, a.target, 0, a.dataset)
av = attack_validation(ctx["enc"], P["tr"], P["ho_f"], ctx["cats"])           # E2: attacker-side encoder, final non-members
for r in av: print("E2", r)
diag = {}
for ep in (10, 60):                                                            # why are rows invalid? raw per-column rates vs epochs
    r = evaluate_config("diffusion", dict(epochs=ep), P, ctx, "ctrl", 0, "diag"); diag[ep] = r["validity"]; print("DIAG diffusion epochs", ep, r["validity"])
cmp = compare(df, a.target, a.budget, tuple(range(a.seeds)), dataset=a.dataset); print("E5", json.dumps(cmp["summary"], indent=1))
json.dump(dict(attack_validation=av, validity_diag=diag, controller=cmp), open(a.out, "w"), indent=1, default=str)
