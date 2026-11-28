"""Validity report on RAW synthetic output; postprocess() is a separate, documented step (clip to real range, round integer columns)."""
import numpy as np
from sklearn.neighbors import NearestNeighbors

def _isint(s): return bool((s % 1 == 0).all())

def validity_report(syn, real, cats, margin=0.0, rules=None):
    n = len(syn); bad = np.zeros(n, bool); rep = {}
    for c in [c for c in real if c not in cats]:
        lo, hi = real[c].min(), real[c].max(); pad = margin * (hi - lo); v = ((syn[c] < lo - pad) | (syn[c] > hi + pad)).values
        rep[f"range_{c}"] = float(v.mean()); bad |= v
        if _isint(real[c]): v2 = (syn[c] % 1 != 0).values; rep[f"nonint_{c}"] = float(v2.mean())  # informational: decoding artifact, fixed by postprocess()
    for c in cats:
        v = (~syn[c].isin(set(real[c].unique()))).values; rep[f"unseen_cat_{c}"] = float(v.mean()); bad |= v
    for k, f in (rules or {}).items():
        v = (~f(syn)).values; rep[f"rule_{k}"] = float(v.mean()); bad |= v
    rep["missing_rate"] = float(syn.isna().any(axis=1).mean()); rep["duplicate_rate"] = float(syn.duplicated().mean())
    s = postprocess(syn, real, cats); rep["exact_copy_of_real_rate"] = float(len(s.drop_duplicates().merge(real.drop_duplicates())) / max(1, len(s.drop_duplicates())))
    rep["invalid_row_rate"] = float(bad.mean()); rep["validity"] = 1 - rep["invalid_row_rate"]; return rep

def postprocess(syn, real, cats):
    s = syn.copy()
    for c in [c for c in real if c not in cats]:
        s[c] = s[c].clip(real[c].min(), real[c].max())
        if _isint(real[c]): s[c] = s[c].round().astype(real[c].dtype)
    return s

def near_dup_rate(enc, syn, train, q=1.0):
    """Share of synthetic rows closer to a real training row than the q-th percentile of real-real nearest-neighbour spacing (defender-side check)."""
    E = enc(train); nn = NearestNeighbors(n_neighbors=2).fit(E); thr = np.percentile(nn.kneighbors(E)[0][:, 1], q)
    return float((NearestNeighbors(n_neighbors=1).fit(E).kneighbors(enc(syn))[0][:, 0] < thr).mean())
