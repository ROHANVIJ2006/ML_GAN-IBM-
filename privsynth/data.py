import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

def load_csv(path):
    return pd.read_csv(path, sep=None, engine="python").dropna().drop_duplicates().reset_index(drop=True)

def demo_bank(n=6000, seed=0):
    """Offline banking-like demo data (use UCI Bank Marketing for real runs)."""
    r = np.random.default_rng(seed)
    age = r.integers(18, 80, n); bal = r.lognormal(7, 1.2, n).round()
    job = r.choice(["admin", "tech", "retired", "student", "mgmt", "services"], n, p=[.3, .2, .15, .05, .2, .1])
    edu = r.choice(["primary", "secondary", "tertiary"], n, p=[.2, .5, .3])
    z = .03 * (age - 40) + .0004 * bal + (job == "retired") * 1.0 + (edu == "tertiary") * .5 - 2
    y = np.where(r.random(n) < 1 / (1 + np.exp(-z)), "yes", "no")
    return pd.DataFrame(dict(age=age, balance=bal, job=job, education=edu, subscribed=y))

def split(df, target, seed=0):
    tr, rest = train_test_split(df, test_size=0.4, random_state=seed, stratify=df[target])
    ho, te = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest[target])
    return tr.reset_index(drop=True), ho.reset_index(drop=True), te.reset_index(drop=True)  # train / non-member holdout / utility test

def cat_cols(df, target=None):
    return [
        c for c in df.columns
        if pd.api.types.is_string_dtype(df[c])
        or pd.api.types.is_object_dtype(df[c])
        or pd.api.types.is_bool_dtype(df[c])
        or isinstance(df[c].dtype, pd.CategoricalDtype)
        or df[c].nunique() <= 10
    ]

class Enc:
    def __init__(self, df, cats):
        self.cats = [c for c in cats if c in df]; self.nums = [c for c in df if c not in self.cats]
        self.sc = StandardScaler().fit(df[self.nums]) if self.nums else None
        self.oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df[self.cats]) if self.cats else None
    def __call__(self, df):
        p = []
        if self.nums: p.append(self.sc.transform(df[self.nums]))
        if self.cats: p.append(self.oh.transform(df[self.cats]))
        return np.hstack(p).astype("float32")
    def decode(self, X):
        k = len(self.nums); out = {}
        if self.nums: out.update(zip(self.nums, self.sc.inverse_transform(X[:, :k]).T))
        i = k
        for c, cats in zip(self.cats, self.oh.categories_):
            out[c] = cats[X[:, i:i + len(cats)].argmax(1)]; i += len(cats)
        return pd.DataFrame(out)

def split_nested(df, target=None, seed=0, experiment_type="classification"):
    """tr: generator training (members). aux: attacker's own real data (shadow models, attacker encoder, rarity reference).
    ho_c/te_c: controller non-members / utility test. ho_f/te_f: FINAL non-members / utility test (never seen by the controller)."""
    f = dict(tr=.20, aux=.40, ho_c=.08, ho_f=.08, te_c=.12, te_f=.12); rest, out, rem = df, {}, 1.0
    use_stratify = (experiment_type == "classification" and target is not None and target in df.columns)
    for n in list(f)[:-1]:
        strat = rest[target] if use_stratify else None
        a, rest = train_test_split(rest, train_size=f[n] / rem, random_state=seed, stratify=strat); out[n] = a.reset_index(drop=True); rem -= f[n]
    out[list(f)[-1]] = rest.reset_index(drop=True); return out
