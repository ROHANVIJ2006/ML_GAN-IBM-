import csv, os

FIELDS = [
    "run_id", "dataset", "strategy", "stage", "generator", "seed", "params",
    "utility", "overall_mia_auc", "rare_mia_auc", "shadow_mia_auc",
    "validity_raw", "near_dup_rate", "fidelity", "seconds", "privacy_budget",
]


def log_run(row, path=None):
    if path is None:
        base = os.getenv("PRIVSYNTH_LEGACY_RESULTS_DIR", "results")
        path = os.path.join(base, "runs.csv")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore", restval="")
        new and w.writeheader()
        w.writerow(row)
