"""Tests for the explanation evaluation (src/explain_eval.py) and the robustness report."""

import numpy as np
import pandas as pd
import pytest

from src.explain import split_words
from src.explain_eval import _highlight_mask, faithfulness, plausibility_scores, top_k


class AdditiveModel:
    """Score = sum of fixed word weights over both sentences."""

    weights = {"man": 2.0, "guitar": 1.5}

    def predict(self, s1, s2):
        return np.array([sum(self.weights.get(w, 0.0) for w, *_ in split_words(a + " " + b))
                         for a, b in zip(s1, s2)])


def test_top_k_rounds_up_and_keeps_at_least_one_word() -> None:
    order = np.array([3, 1, 0, 2])
    assert top_k(order, 0.1).tolist() == [False, False, False, True]
    assert top_k(order, 0.5).tolist() == [False, True, False, True]


def test_faithfulness_exact_values_on_additive_model() -> None:
    # words: man plays guitar | here ; true ranking puts man, then guitar first
    good, bad = np.array([0, 2, 1, 3]), np.array([3, 1, 0, 2])
    res_good, res_bad = faithfulness(AdditiveModel(), "man plays guitar", "here", [good, bad], bins=(0.25, 0.5))
    # k=1: delete man -> 1.5 (comp 2.0), keep man -> 2.0 (suff 1.5)
    # k=2: delete man+guitar -> 0 (comp 3.5), keep them -> 3.5 (suff 0)
    assert res_good["comprehensiveness"] == pytest.approx(2.75)
    assert res_good["sufficiency"] == pytest.approx(0.75)
    assert res_bad["comprehensiveness"] < res_good["comprehensiveness"]
    assert res_bad["sufficiency"] > res_good["sufficiency"]


def test_highlight_mask_maps_esnli_tokens_to_words() -> None:
    text, mask = _highlight_mask(["A", "man", "pushing", "a", "cart."], [[1, 2], [4, 5]])
    assert text == "A man pushing a cart."
    assert [w for w, *_ in split_words(text)] == ["A", "man", "pushing", "a", "cart", "."]
    assert mask.tolist() == [False, True, False, False, True, False]   # attached "." not counted


def test_plausibility_scores() -> None:
    human = np.array([False, True, False, True])
    # signed: most negative words are the highlighted ones -> perfect
    perfect = plausibility_scores(np.array([0.5, -2.0, 0.1, -1.0]), human, signed=True)
    assert perfect == {"auprc": pytest.approx(1.0), "r_precision": pytest.approx(1.0)}
    # unsigned: largest values are compared directly
    worst = plausibility_scores(np.array([3.0, 0.1, 2.0, 0.2]), human, signed=False)
    assert worst["r_precision"] == 0.0 and worst["auprc"] < 0.6


def test_robustness_metrics_on_synthetic_predictions() -> None:
    from src.report import robustness_metrics

    df = pd.DataFrame({
        "dataset": ["stsb"] * 4 + ["sick"] * 3 + ["paws"] * 4,
        "split": ["test"] * 11,
        "genre": ["news", "news", "news", "forum"] + [None] * 7,
        "entail": [None] * 4 + ["contradiction"] * 3 + [None] * 4,
        "label": [None] * 7 + [1, 1, 0, 0],
        "score": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 0, 0, 0, 0],
        "pred": [1.1, 2.1, 2.9, 4.0, 2.0, 3.0, 4.0, 4.9, 4.5, 4.6, 3.0],
    })
    res = robustness_metrics(df)
    assert res["stsb:news"] == pytest.approx(np.corrcoef([1, 2, 3], [1.1, 2.1, 2.9])[0, 1])
    assert res["sick_bias:contradiction"] == pytest.approx(1.0)
    assert res["paws:fooled"] == pytest.approx(0.5)
    assert res["paws:auc"] == pytest.approx(0.75)
