import numpy as np
import pandas as pd
import pytest

from privsynth.attacks import rare_record_mia, run_mia, shadow_mia
from privsynth.data import Enc, cat_cols, demo_bank, split_nested
from privsynth.evaluate import utility
from privsynth.generators import MemorizerGen
from privsynth.validity import postprocess, validity_report


def test_split_nested_no_overlap_and_coverage():
    df = demo_bank(n=1000, seed=42)
    df["row_id"] = np.arange(len(df))
    parts = split_nested(df, target="subscribed", seed=0)

    expected_keys = {"tr", "aux", "ho_c", "ho_f", "te_c", "te_f"}
    assert set(parts.keys()) == expected_keys

    id_sets = [set(parts[k]["row_id"]) for k in expected_keys]
    total_rows = sum(len(s) for s in id_sets)
    assert total_rows == len(df)

    # Pairwise disjoint check
    union_ids = set().union(*id_sets)
    assert len(union_ids) == len(df)
    assert union_ids == set(df["row_id"])

    # Approximate partition fractions and stratified class presence
    expected_fracs = {"tr": 0.20, "aux": 0.40, "ho_c": 0.08, "ho_f": 0.08, "te_c": 0.12, "te_f": 0.12}
    for k, frac in expected_fracs.items():
        assert abs(len(parts[k]) / len(df) - frac) < 0.02
        assert set(parts[k]["subscribed"].unique()) == {"yes", "no"}


def test_run_mia_structure_and_memorizer_signal():
    df = demo_bank(n=1500, seed=7)
    parts = split_nested(df, target="subscribed", seed=7)
    cats = cat_cols(df, "subscribed")
    enc = Enc(parts["aux"], cats)

    tr = parts["tr"]
    mem = tr.iloc[: len(tr) // 2]
    non = parts["ho_c"]

    syn_mem = MemorizerGen(noise=0.01).fit(tr, cats).sample(len(tr))[tr.columns]
    res = run_mia(enc, syn_mem, mem, non, k=5, seed=0)

    assert set(res.keys()) == {"distance_mia", "density_mia", "classifier_mia"}
    for metrics in res.values():
        assert 0.0 <= metrics["auc"] <= 1.0
        assert 0.0 <= metrics["advantage"] <= 1.0
        assert 0.0 <= metrics["tpr_at_1fpr"] <= 1.0
        if metrics["auc_ci"] is not None:
            assert len(metrics["auc_ci"]) == 2
            assert metrics["auc_ci"][0] <= metrics["auc_ci"][1]

    # Positive control: memorizer with tiny noise must be detected above chance
    assert res["distance_mia"]["auc"] > 0.65


def test_validity_report_and_postprocess():
    real = pd.DataFrame(
        {
            "age": [20, 30, 40, 50],
            "score": [0.1, 0.5, 0.8, 1.0],
            "city": ["a", "b", "a", "b"],
        }
    )
    cats = ["city"]

    # Row 0: valid
    # Row 1: out-of-range age (10 < 20), non-int age (not here, 10 is int; row 2 has non-int age 25.5)
    # Row 2: non-int age (25.5) -> informational only, unseen city ("c") -> invalid
    # Row 3: duplicate of row 0 -> valid per range/cat, counted in duplicate_rate
    syn = pd.DataFrame(
        {
            "age": [25.0, 10.0, 25.5, 25.0],
            "score": [0.5, 0.5, 1.5, 0.5],
            "city": ["a", "b", "c", "a"],
        }
    )

    rep = validity_report(syn, real, cats, rules={"score_pos": lambda d: d["score"] > 0})
    assert rep["range_age"] == pytest.approx(0.25)
    assert rep["nonint_age"] == pytest.approx(0.25)
    assert rep["range_score"] == pytest.approx(0.25)
    assert rep["unseen_cat_city"] == pytest.approx(0.25)
    assert rep["rule_score_pos"] == pytest.approx(0.0)
    assert rep["missing_rate"] == pytest.approx(0.0)
    assert rep["duplicate_rate"] == pytest.approx(0.25)
    # Rows 1 and 2 are invalid (row 1: range_age; row 2: range_score + unseen_cat_city)
    assert rep["invalid_row_rate"] == pytest.approx(0.5)
    assert rep["validity"] == pytest.approx(0.5)

    syn_orig = syn.copy()
    fixed = postprocess(syn, real, cats)
    # Does not mutate input
    pd.testing.assert_frame_equal(syn, syn_orig)
    # Clipped to [min, max] and integer dtype restored for integer column 'age'
    assert fixed["age"].min() >= 20 and fixed["age"].max() <= 50
    assert fixed["age"].dtype == real["age"].dtype
    assert (fixed["age"] % 1 == 0).all()
    assert fixed["score"].min() >= 0.1 and fixed["score"].max() <= 1.0
    assert fixed.loc[2, "age"] == 26  # 25.5 rounded to nearest even (26)


def test_evaluate_utility_and_single_class_fallback():
    df = demo_bank(n=800, seed=3).rename(columns={"subscribed": "y"})
    parts = split_nested(df, target="y", seed=3)
    cats = cat_cols(df, "y")

    tr = parts["tr"]
    te = parts["te_c"]
    syn = tr.sample(len(tr), replace=True, random_state=0).reset_index(drop=True)

    res = utility(tr, syn, te, target="y", cats=cats)
    assert "rf" in res and "lr" in res and "utility" in res
    for model_key in ("rf", "lr"):
        assert 0.5 <= res[model_key]["real"]["auc"] <= 1.0
        assert 0.5 <= res[model_key]["syn"]["auc"] <= 1.0
        assert res[model_key]["auc_ratio_tstr_trtr"] == pytest.approx(
            res[model_key]["syn"]["auc"] / res[model_key]["real"]["auc"]
        )
    expected_mean = 0.5 * (res["rf"]["auc_ratio_tstr_trtr"] + res["lr"]["auc_ratio_tstr_trtr"])
    assert res["utility"] == pytest.approx(expected_mean)

    # Single-class synthetic target should fall back cleanly without raising
    syn_one_class = syn.copy()
    syn_one_class["y"] = "no"
    res_one = utility(tr, syn_one_class, te, target="y", cats=cats)
    assert res_one["rf"]["syn"]["auc"] == 0.5
    assert res_one["lr"]["syn"]["auc"] == 0.5


def test_shadow_mia_and_rare_record_mia():
    df = demo_bank(n=1500, seed=11)
    parts = split_nested(df, target="subscribed", seed=11)
    cats = cat_cols(df, "subscribed")
    enc = Enc(parts["aux"], cats)

    tr = parts["tr"]
    mem = tr.iloc[len(tr) // 2 :]
    non = parts["ho_f"]
    syn = MemorizerGen(noise=0.05).fit(tr, cats).sample(len(tr))[tr.columns]

    rare = rare_record_mia(enc, syn, mem, non, parts["aux"], k=5)
    assert set(rare.keys()) == {"common", "moderate", "rare"}
    for grp in rare.values():
        assert grp["n_members"] >= 0
        assert grp["n_nonmembers"] >= 0
        if grp["auc"] is not None:
            assert 0.0 <= grp["auc"] <= 1.0
            assert grp["ci"] is not None and len(grp["ci"]) == 2

    sh = shadow_mia(
        lambda: MemorizerGen(noise=0.05),
        cats,
        parts["aux"],
        enc,
        syn,
        mem,
        non,
        n_shadow=2,
        k=5,
        seed=0,
    )
    assert 0.0 <= sh["auc"] <= 1.0
    assert 0.0 <= sh["advantage"] <= 1.0
    assert 0.0 <= sh["tpr_at_1fpr"] <= 1.0
