"""Tests for the baseline models (neural model tests are added on day 2)."""

import numpy as np
import pytest
from gensim.models import KeyedVectors

from models.baseline import GloveBaseline, JaccardBaseline, TfidfBaseline, build_baseline
from models.utils import cosine_rows

S1 = ["a cat sits on the mat", "a man plays guitar", "the sky is blue", "dogs run fast"]
S2 = ["a cat sits on the mat", "a woman plays piano", "stocks fell sharply", "the dogs are running"]
Y = np.array([5.0, 2.0, 0.0, 3.5])


@pytest.fixture
def tiny_vectors() -> KeyedVectors:
    """Small random word vectors so the GloVe baseline can be tested offline."""
    vocab = sorted({w for s in S1 + S2 for w in s.split()})
    kv = KeyedVectors(vector_size=8)
    kv.add_vectors(vocab, np.random.default_rng(0).normal(size=(len(vocab), 8)).astype(np.float32))
    return kv


def test_jaccard_identical_and_disjoint() -> None:
    raw = JaccardBaseline(calibrate=False).raw_similarity(["a b c", "a b"], ["c b a", "x y"])
    assert raw.tolist() == [1.0, 0.0]


def test_tfidf_identical_sentence_has_cosine_one() -> None:
    model = TfidfBaseline(calibrate=False).fit(S1, S2)
    assert model.raw_similarity(S1[:1], S2[:1])[0] == pytest.approx(1.0)


@pytest.mark.parametrize("weighting,remove_pc", [("none", False), ("sif", False), ("sif", True)])
def test_glove_predictions_shape_and_range(tiny_vectors: KeyedVectors, weighting: str, remove_pc: bool) -> None:
    model = GloveBaseline(vectors=tiny_vectors, weighting=weighting, remove_pc=remove_pc).fit(S1, S2, Y)
    pred = model.predict(S1, S2)
    assert pred.shape == (len(S1),)
    assert np.all((pred >= 0) & (pred <= 5))


def test_glove_unknown_words_give_zero_similarity(tiny_vectors: KeyedVectors) -> None:
    model = GloveBaseline(vectors=tiny_vectors, calibrate=False).fit(S1, S2)
    assert model.raw_similarity(["zzz qqq"], ["a cat"])[0] == 0.0


def test_calibration_requires_scores() -> None:
    with pytest.raises(ValueError):
        JaccardBaseline(calibrate=True).fit(S1, S2, None)


def test_build_baseline_from_config() -> None:
    model = build_baseline({"name": "my_tfidf", "type": "tfidf", "params": {"ngram_range": [1, 2]}})
    assert isinstance(model, TfidfBaseline) and model.name == "my_tfidf"
    with pytest.raises(ValueError):
        build_baseline({"type": "nope"})


def test_cosine_rows_handles_zero_vectors() -> None:
    a = np.array([[1.0, 0.0], [0.0, 0.0]])
    b = np.array([[1.0, 0.0], [1.0, 1.0]])
    assert cosine_rows(a, b).tolist() == [1.0, 0.0]


# --------------------------------------------------------------------------- neural models
# A 0.1M-parameter random BERT keeps these tests fast; it is downloaded once (~1 MB).
TINY = "hf-internal-testing/tiny-random-bert"


@pytest.fixture(scope="module")
def tiny_models():
    torch = pytest.importorskip("torch")
    from models.advanced import NeuralSTSModel

    torch.manual_seed(0)
    try:
        bi = NeuralSTSModel("bi_encoder", TINY, device="cpu", max_length=32)
        cross = NeuralSTSModel("cross_encoder", TINY, device="cpu", max_length=32)
    except OSError:
        pytest.skip("tiny test model not available offline")
    return bi, cross


@pytest.mark.parametrize("strategy", ["mean", "cls", "max"])
def test_pooling_ignores_padding(strategy: str) -> None:
    torch = pytest.importorskip("torch")
    from models.advanced import pool

    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    expected = {"mean": [2.0, 3.0], "cls": [1.0, 2.0], "max": [3.0, 4.0]}[strategy]
    assert pool(hidden, mask, strategy).tolist() == [expected]


def test_neural_forward_pass_shapes_and_range(tiny_models) -> None:
    for model in tiny_models:
        sims = model.scores(S1, S2)
        assert sims.shape == (len(S1),)
        pred = model.predict(S1, S2, batch_size=3)  # batch smaller than data: tests batching
        assert pred.shape == (len(S1),) and np.all((pred >= 0) & (pred <= 5))


def test_bi_encoder_is_symmetric_and_identical_pairs_score_max(tiny_models) -> None:
    bi, _ = tiny_models
    assert np.allclose(bi.predict(S1, S2), bi.predict(S2, S1), atol=1e-5)
    assert np.allclose(bi.predict(S1, S1), 5.0, atol=1e-4)


def test_one_training_step_reduces_loss(tiny_models) -> None:
    import torch

    _, cross = tiny_models
    cross.net.train()
    target = torch.tensor(Y / 5.0, dtype=torch.float32)
    opt = torch.optim.AdamW(cross.net.parameters(), lr=1e-2)
    losses = []
    for _ in range(5):
        loss = torch.nn.functional.mse_loss(cross.scores(S1, S2), target)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_save_and_load_round_trip(tiny_models, tmp_path) -> None:
    from models.advanced import NeuralSTSModel

    for model in tiny_models:
        before = model.predict(S1, S2)
        model.save(tmp_path / model.kind)
        loaded = NeuralSTSModel.load(tmp_path / model.kind, device="cpu")
        assert loaded.kind == model.kind
        assert np.allclose(before, loaded.predict(S1, S2), atol=1e-5)


# --------------------------------------------------------------------------- alignment model (M3)
@pytest.fixture(scope="module", params=["idf", "uniform", "learned"])
def tiny_alignment(request):
    pytest.importorskip("torch")
    from models.advanced import NeuralSTSModel

    try:
        model = NeuralSTSModel("alignment", TINY, device="cpu", max_length=32, weighting=request.param)
    except OSError:
        pytest.skip("tiny test model not available offline")
    model.prepare(S1, S2, Y)
    return model


def test_alignment_scores_shape_range_and_symmetry(tiny_alignment) -> None:
    pred = tiny_alignment.predict(S1, S2, batch_size=3)
    assert pred.shape == (len(S1),) and np.all((pred >= 0) & (pred <= 5))
    assert np.allclose(pred, tiny_alignment.predict(S2, S1), atol=1e-5)  # (P + R) / 2 is symmetric


def test_alignment_explanation_is_exact(tiny_alignment) -> None:
    """Faithful by construction: token contributions add up to the raw score."""
    e = tiny_alignment.explain(S1[1], S2[1])
    total = e["contrib_a"].sum() + e["contrib_b"].sum()
    assert total == pytest.approx(e["raw"], abs=1e-5)
    assert e["weight_a"].sum() == pytest.approx(1.0, abs=1e-5)
    assert len(e["tokens_a"]) == len(e["contrib_a"]) == e["sim_matrix"].shape[0]
    assert len(e["tokens_b"]) == len(e["contrib_b"]) == e["sim_matrix"].shape[1]
    assert e["score"] == pytest.approx(float(tiny_alignment.predict([S1[1]], [S2[1]])[0]), abs=1e-4)
    assert "[CLS]" not in e["tokens_a"] and "[SEP]" not in e["tokens_b"]  # special tokens ignored


def test_idf_gives_rare_tokens_more_weight(tiny_alignment) -> None:
    net = tiny_alignment.net
    if net.weighting != "idf":
        pytest.skip("idf only")
    saved = net.idf.clone()
    net.fit_idf([[5, 6], [5, 7], [5, 8]])  # token 5 in every sentence, 6 in one, 9 never
    assert net.idf[6] > net.idf[5] and net.idf[9] >= net.idf[6]
    net.idf.copy_(saved)


def test_alignment_save_and_load_round_trip(tiny_alignment, tmp_path) -> None:
    from models.advanced import NeuralSTSModel

    before = tiny_alignment.predict(S1, S2)
    tiny_alignment.save(tmp_path / "m3")
    loaded = NeuralSTSModel.load(tmp_path / "m3", device="cpu")
    assert loaded.net.weighting == tiny_alignment.net.weighting
    assert np.allclose(before, loaded.predict(S1, S2), atol=1e-5)


def test_explain_rejects_other_models(tiny_models) -> None:
    with pytest.raises(ValueError):
        tiny_models[0].explain("a", "b")
