import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, f1_score, recall_score, average_precision_score, r2_score, root_mean_squared_error
from .data import Enc

def fidelity(real, syn, cats):
    nums = [c for c in real if c not in cats]
    ks = np.mean([ks_2samp(real[c], syn[c]).statistic for c in nums]) if nums else 0.0
    tvd = np.mean([0.5 * (real[c].value_counts(normalize=True).sub(syn[c].value_counts(normalize=True), fill_value=0)).abs().sum() for c in cats]) if cats else 0.0
    cd = np.abs(real[nums].corr().values - syn[nums].astype(float).corr().values).mean() if len(nums) > 1 else 0.0
    return dict(ks=float(ks), tvd=float(tvd), corr_diff=float(cd), fidelity=float(1 - (ks + tvd + cd) / 3))

def utility(train_real, syn, test, target, cats, experiment_type="classification"):
    if experiment_type == "unsupervised" or not target or target not in train_real.columns:
        fid = max(0.0, min(1.0, fidelity(train_real, syn, cats)["fidelity"]))
        neutral = dict(auc=fid, f1=0.0, recall=0.0, pr_auc=0.0)
        return dict(
            mode="unsupervised",
            rf=dict(real=dict(neutral), syn=dict(neutral), auc_ratio_tstr_trtr=fid),
            lr=dict(real=dict(neutral), syn=dict(neutral), auc_ratio_tstr_trtr=fid),
            utility=float(fid),
        )

    feats = [c for c in train_real if c != target]; enc = Enc(train_real[feats], [c for c in cats if c != target])
    if experiment_type == "regression":
        out = {}
        X_tr_r = enc(train_real[feats]); y_tr_r = train_real[target].astype(float).values
        X_tr_s = enc(syn[feats]); y_tr_s = syn[target].astype(float).values
        X_te = enc(test[feats]); y_te = test[target].astype(float).values
        for name, mk in {"rf": lambda: RandomForestRegressor(200, n_jobs=-1, random_state=0),
                         "lr": lambda: Ridge(alpha=1.0)}.items():
            res = {}
            for tag, X_tr, y_tr in (("real", X_tr_r, y_tr_r), ("syn", X_tr_s, y_tr_s)):
                m = mk().fit(X_tr, y_tr)
                pred = m.predict(X_te)
                r2 = float(r2_score(y_te, pred))
                rmse = float(root_mean_squared_error(y_te, pred))
                score = float(max(0.0, min(1.0, r2)))
                res[tag] = dict(auc=score, f1=0.0, recall=0.0, pr_auc=0.0, r2=r2, rmse=rmse)
            denom = max(res["real"]["rmse"], 1e-6)
            ratio = float(max(0.0, min(1.0, denom / max(res["syn"]["rmse"], 1e-6))))
            res["auc_ratio_tstr_trtr"] = ratio
            out[name] = res
        out["mode"] = "regression"
        out["utility"] = float(np.mean([out[k]["auc_ratio_tstr_trtr"] for k in ("rf", "lr")]))
        return out

    pos = sorted(train_real[target].unique())[-1]; out = {}
    for name, mk in {"rf": lambda: RandomForestClassifier(200, n_jobs=-1, random_state=0),
                     "lr": lambda: LogisticRegression(max_iter=1000)}.items():
        res = {}
        for tag, tr in (("real", train_real), ("syn", syn)):
            ytr = (tr[target] == pos).astype(int)
            if ytr.nunique() < 2: res[tag] = dict(auc=0.5, f1=0.0, pr_auc=0.0); continue
            m = mk().fit(enc(tr[feats]), ytr); yt = (test[target] == pos).astype(int); p = m.predict_proba(enc(test[feats]))[:, 1]
            res[tag] = dict(auc=float(roc_auc_score(yt, p)), f1=float(f1_score(yt, p > .5)), recall=float(recall_score(yt, p > .5)), pr_auc=float(average_precision_score(yt, p)))
        res["auc_ratio_tstr_trtr"] = res["syn"]["auc"] / res["real"]["auc"]; out[name] = res
    out["mode"] = "classification"
    out["utility"] = float(np.mean([out[k]["auc_ratio_tstr_trtr"] for k in ("rf", "lr")]))
    return out
