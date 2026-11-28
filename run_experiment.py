import argparse, json
from privsynth.data import load_csv, demo_bank
from privsynth.adaptive import adaptive_search, DEFAULT_GRID
p = argparse.ArgumentParser(); p.add_argument("--csv"); p.add_argument("--target", default="subscribed")
p.add_argument("--rows", type=int, default=10000); p.add_argument("--out", default="results/latest.json")
p.add_argument("--min-utility", type=float, default=0.9); p.add_argument("--max-risk", type=float, default=0.55)
p.add_argument("--quick", action="store_true"); a = p.parse_args()
df = load_csv(a.csv) if a.csv else demo_bank()
if len(df) > a.rows: df = df.sample(a.rows, random_state=0).reset_index(drop=True)
grid = [("ctgan", dict(epochs=5, batch_size=250)), ("tvae", dict(epochs=5)), ("diffusion", dict(epochs=10)), ("memorizer", {})] if a.quick else DEFAULT_GRID
res = adaptive_search(df, a.target, grid, a.min_utility, a.max_risk); json.dump(res, open(a.out, "w"), indent=1, default=str)
print("Recommended:", res["recommended"] and (res["recommended"]["model"], res["recommended"]["params"]))
