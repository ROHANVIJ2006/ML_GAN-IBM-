"""Attack validation: does the MIA detect *graded* memorization, and is the signal above a permutation null?"""
import numpy as np
from sklearn.metrics import roc_auc_score
from .generators import MemorizerGen
from .attacks import _knn_feats

def boot_ci(y, s, n=300, seed=0):
    r = np.random.default_rng(seed); a = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: a.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

def null_auc95(y, s, n=300, seed=0):
    r = np.random.default_rng(seed); return float(np.percentile([roc_auc_score(r.permutation(y), s) for _ in range(n)], 97.5))

def attack_validation(enc, tr, ho, cats, noises=(0.01, 0.1, 0.3, 1.0, 3.0), seed=0):
    n = min(len(tr), len(ho)); y = np.r_[np.ones(n), np.zeros(n)]; out = []
    for nz in noises:
        syn = MemorizerGen(nz).fit(tr, cats).sample(len(tr))[tr.columns]
        s = -np.r_[_knn_feats(enc, syn, tr.iloc[:n], 1)[:, 0], _knn_feats(enc, syn, ho.iloc[:n], 1)[:, 0]]
        auc = float(roc_auc_score(y, s)); ci = boot_ci(y, s, seed=seed); nul = null_auc95(y, s, seed=seed)
        out.append(dict(noise=nz, auc=auc, ci=ci, null95=nul, detected=ci[0] > nul))
    return out

def audit_generator(enc, syn, tr, ho, seed=0):
    """AUC + CI + permutation-null for the distance attack on any generator's output."""
    n = min(len(tr), len(ho)); y = np.r_[np.ones(n), np.zeros(n)]
    s = -np.r_[_knn_feats(enc, syn, tr.iloc[:n], 1)[:, 0], _knn_feats(enc, syn, ho.iloc[:n], 1)[:, 0]]
    ci = boot_ci(y, s, seed=seed); return dict(auc=float(roc_auc_score(y, s)), ci=ci, null95=null_auc95(y, s, seed=seed), above_null=ci[0] > null_auc95(y, s, seed=seed))
