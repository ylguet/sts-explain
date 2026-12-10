"""Tests for the explanation methods (src/explain.py)."""

import numpy as np
import pytest

from src.explain import (Explanation, agreement, explain_pair, lime, mean_ci, occlusion, rebuild,
                         split_words, to_words, token_to_word)

TINY = "hf-internal-testing/tiny-random-bert"


class WordCountModel:
    """Fake STS model: score = sum of fixed weights of the words present in both sentences."""

    name = "fake"
    weights = {"man": 2.0, "guitar": 1.5, "not": -1.0}

    def predict(self, s1, s2):
        return np.array([sum(self.weights.get(w.lower(), 0.0) for w, *_ in split_words(a + " " + b))
                         for a, b in zip(s1, s2)])


def test_split_and_rebuild_keep_original_spacing() -> None:
    text = "A man's guitar, really."
    spans = split_words(text)
    assert [w for w, *_ in spans] == ["A", "man's", "guitar", ",", "really", "."]
    assert rebuild(text, spans, np.ones(len(spans), bool)) == text
    keep = np.array([True, False, True, True, False, True])
    assert rebuild(text, spans, keep) == "A guitar,."


def test_subword_scores_are_summed_into_words() -> None:
    spans = split_words("playing guitar")
    offsets = [(0, 0), (0, 4), (4, 7), (8, 14), (0, 0)]      # [CLS] play ##ing guitar [SEP]
    idx = token_to_word(offsets, spans)
    assert idx.tolist() == [-1, 0, 0, 1, -1]
    assert to_words(np.array([9.0, 1.0, 2.0, 3.0, 9.0]), idx, 2).tolist() == [3.0, 3.0]


def test_occlusion_recovers_additive_word_weights() -> None:
    exp = occlusion(WordCountModel(), "A man is not here.", "A guitar.")
    assert dict(zip(exp.words_a, exp.attr_a))["man"] == pytest.approx(2.0)
    assert dict(zip(exp.words_a, exp.attr_a))["not"] == pytest.approx(-1.0)
    assert dict(zip(exp.words_b, exp.attr_b))["guitar"] == pytest.approx(1.5)
    assert exp.score == pytest.approx(2.5)


def test_lime_recovers_additive_word_weights() -> None:
    exp = lime(WordCountModel(), "A man is not here.", "A guitar.", n_samples=400, seed=1)
    attr = dict(zip(exp.words_a + exp.words_b, exp.attr))
    assert attr["man"] == pytest.approx(2.0, abs=0.15)
    assert attr["not"] == pytest.approx(-1.0, abs=0.15)
    assert abs(attr["here"]) < 0.15
    assert exp.info["r2"] > 0.95


def test_agreement_and_unsigned_comparison() -> None:
    def make(method, a):
        return Explanation(method, "m", ["w"] * 3, ["v"] * 2, np.array(a[:3]), np.array(a[3:]), 0.0)
    x = make("occlusion", [3.0, -2.0, 1.0, 0.5, -0.1])
    assert agreement(x, x) == pytest.approx(1.0)
    att = make("attention", [3.0, 2.0, 1.0, 0.5, 0.1])        # unsigned: compared with |x|
    assert agreement(x, att) == pytest.approx(1.0)
    assert np.isnan(agreement(make("lime", [1, 1, 1, 1, 1]), x))


def test_mean_ci_brackets_the_mean() -> None:
    mu, lo, hi = mean_ci([0.1, 0.5, 0.9, float("nan")], n_boot=200)
    assert mu == pytest.approx(0.5) and lo <= mu <= hi


def test_unknown_method_rejected() -> None:
    with pytest.raises(ValueError):
        explain_pair(WordCountModel(), "a", "b", "shap")


# ---------------------------------------------------------------- neural models
@pytest.fixture(scope="module", params=["bi_encoder", "cross_encoder", "alignment"])
def tiny_model(request):
    pytest.importorskip("torch")
    from models.advanced import NeuralSTSModel
    try:
        model = NeuralSTSModel(request.param, TINY, device="cpu", max_length=32)
    except OSError:
        pytest.skip("tiny test model not available offline")
    model.net.eval()
    return model


S1, S2 = "a man plays guitar", "the woman sings loudly"


def test_integrated_gradients_completeness(tiny_model) -> None:
    exp = explain_pair(tiny_model, S1, S2, "integrated_gradients", steps=64)
    assert len(exp.attr_a) == 4 and len(exp.attr_b) == 4
    gap = exp.score - exp.info["f_baseline"]
    assert abs(exp.info["delta"]) < 0.02 + 0.05 * abs(gap)
    assert exp.score == pytest.approx(float(tiny_model.predict([S1], [S2])[0]), abs=1e-4)


def test_attention_rollout_is_nonnegative(tiny_model) -> None:
    before = tiny_model.net.encoder.config._attn_implementation
    exp = explain_pair(tiny_model, S1, S2, "attention")
    assert len(exp.attr) == 8 and np.all(exp.attr >= 0) and exp.attr.sum() > 0
    assert tiny_model.net.encoder.config._attn_implementation == before   # fast attention restored


def test_alignment_explanation_is_centred(tiny_model) -> None:
    if tiny_model.kind != "alignment":
        with pytest.raises(ValueError):
            explain_pair(tiny_model, S1, S2, "alignment")
        return
    exp = explain_pair(tiny_model, S1, S2, "alignment")
    # contributions are deviations from the weighted mean match, so each side sums to 0
    assert exp.attr_a.sum() == pytest.approx(0.0, abs=1e-5)
    assert exp.attr_b.sum() == pytest.approx(0.0, abs=1e-5)
