import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

def _ci(y, s, n=200, seed=0, fn=roc_auc_score):
    r = np.random.default_rng(seed); a = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: a.append(fn(y[i], s[i]))
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a else None

def _tpr1(y, s): fpr, tpr, _ = roc_curve(y, s); return float(np.interp(0.01, fpr, tpr))

def _metrics(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return dict(auc=float(roc_auc_score(y, s)), auc_ci=_ci(y, s), advantage=float(np.max(tpr - fpr)),
                tpr_at_1fpr=_tpr1(y, s), tpr_at_1fpr_ci=_ci(y, s, fn=_tpr1))

def _knn_feats(enc, syn, cand, k=5):
    nn = NearestNeighbors(n_neighbors=k).fit(enc(syn)); return nn.kneighbors(enc(cand))[0]

def run_mia(enc, syn, members, nonmembers, k=5, seed=0):
    """Black-box MIA. enc must be fit on attacker-side data (aux), not on the target's training set."""
    n = min(len(members), len(nonmembers)); members, nonmembers = members.iloc[:n], nonmembers.iloc[:n]
    y = np.r_[np.ones(n), np.zeros(n)]; D = np.vstack([_knn_feats(enc, syn, members, k), _knn_feats(enc, syn, nonmembers, k)])
    out = {"distance_mia": _metrics(y, -D[:, 0]), "density_mia": _metrics(y, -D.mean(1))}
    Xtr, Xte, ytr, yte = train_test_split(D, y, test_size=.5, random_state=seed, stratify=y)   # attack-train / attack-test split
    out["classifier_mia"] = _metrics(yte, GradientBoostingClassifier(random_state=seed).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
    return out

def shadow_mia(make_gen, cats, aux, enc, syn, members, nonmembers, n_shadow=3, k=5, seed=0):
    """Shadow-generator MIA. Threat model: attacker knows generator family+hyperparameters, owns real data `aux` disjoint from the target's
    training data, sees only released synthetic data. Shadows train on random halves of aux; attack classifier learns member vs non-member
    from k-NN distance features; evaluated on the target's true members/non-members."""
    r = np.random.default_rng(seed); F, Y = [], []; n_in = len(aux) // 2
    for _ in range(n_shadow):
        idx = r.permutation(len(aux)); inn = aux.iloc[idx[:n_in]].reset_index(drop=True); out = aux.iloc[idx[n_in:]]
        s = make_gen().fit(inn, cats).sample(len(inn))[aux.columns]; m = min(len(out), n_in)
        F += [_knn_feats(enc, s, inn.iloc[:m], k), _knn_feats(enc, s, out.iloc[:m], k)]; Y += [np.ones(m), np.zeros(m)]
    clf = GradientBoostingClassifier(random_state=seed).fit(np.vstack(F), np.concatenate(Y))
    n = min(len(members), len(nonmembers)); y = np.r_[np.ones(n), np.zeros(n)]
    D = np.vstack([_knn_feats(enc, syn, members.iloc[:n], k), _knn_feats(enc, syn, nonmembers.iloc[:n], k)])
    return _metrics(y, clf.predict_proba(D)[:, 1])

def rare_record_mia(enc, syn, members, nonmembers, ref, k=5):
    """Rarity = mean distance to k nearest records in attacker-independent reference data `ref` (same score for members and non-members).
    Groups: common (<P50), moderate (P50-P90), rare (>=P90). Reports n and bootstrap CI; small n => wide CI."""
    nn = NearestNeighbors(n_neighbors=k).fit(enc(ref)); n = min(len(members), len(nonmembers))
    rar = np.r_[nn.kneighbors(enc(members.iloc[:n]))[0].mean(1), nn.kneighbors(enc(nonmembers.iloc[:n]))[0].mean(1)]
    y = np.r_[np.ones(n), np.zeros(n)]
    s = -np.r_[_knn_feats(enc, syn, members.iloc[:n], 1)[:, 0], _knn_feats(enc, syn, nonmembers.iloc[:n], 1)[:, 0]]
    q50, q90 = np.quantile(rar, [.5, .9]); res = {}
    for name, m in {"common": rar < q50, "moderate": (rar >= q50) & (rar < q90), "rare": rar >= q90}.items():
        ok = len(set(y[m])) == 2 and min(y[m].sum(), (1 - y[m]).sum()) >= 10
        res[name] = dict(n_members=int(y[m].sum()), n_nonmembers=int((1 - y[m]).sum()), auc=float(roc_auc_score(y[m], s[m])) if ok else None, ci=_ci(y[m], s[m]) if ok else None)
    return res
