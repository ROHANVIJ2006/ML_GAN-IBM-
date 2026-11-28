from __future__ import annotations

import numpy as np
import pandas as pd

from privsynth.data import cat_cols, split_nested
from privsynth.evaluate import utility


def _make_df(n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    x1 = rng.normal(0, 1, n)
    x2 = rng.uniform(0, 10, n)
    cat = rng.choice(["a", "b", "c"], n)
    y_cls = rng.choice(["c0", "c1", "c2"], n)
    y_reg = 2.0 * x1 + 0.5 * x2 + rng.normal(0, 0.2, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "y_cls": y_cls, "y_reg": y_reg})


def test_multiclass_classification_split_and_utility():
    df = _make_df(180)
    P = split_nested(df, target="y_cls", seed=0, experiment_type="classification")
    assert set(P.keys()) == {"tr", "aux", "ho_c", "ho_f", "te_c", "te_f"}
    cats = cat_cols(df, "y_cls")
    u = utility(P["tr"], P["tr"], P["te_c"], "y_cls", cats, experiment_type="classification")
    assert u["mode"] == "classification"
    assert 0.0 <= u["utility"] <= 2.0


def test_regression_split_and_utility():
    df = _make_df(180)
    P = split_nested(df, target="y_reg", seed=0, experiment_type="regression")
    assert set(P.keys()) == {"tr", "aux", "ho_c", "ho_f", "te_c", "te_f"}
    cats = cat_cols(df, "y_reg")
    u = utility(P["tr"], P["tr"], P["te_c"], "y_reg", cats, experiment_type="regression")
    assert u["mode"] == "regression"
    assert 0.0 <= u["utility"] <= 1.0


def test_unsupervised_split_and_utility():
    df = _make_df(180)
    P = split_nested(df, target=None, seed=0, experiment_type="unsupervised")
    assert set(P.keys()) == {"tr", "aux", "ho_c", "ho_f", "te_c", "te_f"}
    cats = cat_cols(df, None)
    u = utility(P["tr"], P["tr"], P["te_c"], None, cats, experiment_type="unsupervised")
    assert u["mode"] == "unsupervised"
    assert 0.0 <= u["utility"] <= 1.0
