"""Non-neural STS baselines.

B0  Lexical overlap: Jaccard on word sets, and TF-IDF cosine.
B1  Static word embeddings: averaged GloVe vectors, optionally with SIF
    weighting and first-principal-component removal (Arora et al., 2017).

Every model follows the same small interface::

    model.fit(s1, s2, y)   # y = gold scores 0-5 (used only for calibration)
    model.predict(s1, s2)  # -> np.ndarray of scores in [0, 5]
    model.raw_similarity(s1, s2)  # uncalibrated similarity (e.g. cosine)

The raw similarities are unsupervised. ``calibrate=True`` fits a linear map
from raw similarity to the 0-5 scale on the training set; this does not change
Spearman, and Pearson only up to clipping, but it makes MAE / RMSE and the
``|pred - gold| > 1`` error analysis meaningful.
"""

from __future__ import annotations

import os
from collections import Counter
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression

from models.utils import PROJECT_ROOT, cosine_rows, tokenize

MAX_SCORE = 5.0


class BaselineModel:
    """Base class: subclasses implement ``_fit_unsupervised`` and ``raw_similarity``."""

    name = "baseline"

    def __init__(self, calibrate: bool = True) -> None:
        self.calibrate = calibrate
        self._calibrator: LinearRegression | None = None

    def _fit_unsupervised(self, s1: Sequence[str], s2: Sequence[str]) -> None:
        """Fit any corpus statistics (vocabulary, IDF, frequencies). Default: nothing."""

    def raw_similarity(self, s1: Sequence[str], s2: Sequence[str]) -> np.ndarray:
        """Return one uncalibrated similarity per sentence pair."""
        raise NotImplementedError

    def fit(self, s1: Sequence[str], s2: Sequence[str], y: np.ndarray | None = None) -> "BaselineModel":
        """Fit corpus statistics on the training pairs, then the 0-5 calibration."""
        self._fit_unsupervised(s1, s2)
        if self.calibrate:
            if y is None:
                raise ValueError("calibrate=True needs gold scores y")
            raw = self.raw_similarity(s1, s2).reshape(-1, 1)
            self._calibrator = LinearRegression().fit(raw, np.asarray(y, float))
        return self

    def predict(self, s1: Sequence[str], s2: Sequence[str]) -> np.ndarray:
        """Similarity scores on the 0-5 scale."""
        raw = self.raw_similarity(s1, s2)
        if self._calibrator is not None:
            scores = self._calibrator.predict(raw.reshape(-1, 1))
        else:
            scores = raw * MAX_SCORE
        return np.clip(scores, 0.0, MAX_SCORE)


class JaccardBaseline(BaselineModel):
    """B0a: Jaccard index |A ∩ B| / |A ∪ B| between the two sentences' word sets."""

    name = "jaccard"

    def raw_similarity(self, s1: Sequence[str], s2: Sequence[str]) -> np.ndarray:
        """Jaccard overlap of the two word sets, one value per pair."""
        sims = []
        for a, b in zip(s1, s2):
            ta, tb = set(tokenize(a)), set(tokenize(b))
            union = ta | tb
            sims.append(len(ta & tb) / len(union) if union else 0.0)
        return np.array(sims)


class TfidfBaseline(BaselineModel):
    """B0b: cosine similarity between TF-IDF vectors (IDF fitted on training sentences)."""

    name = "tfidf"

    def __init__(self, calibrate: bool = True, **tfidf_kwargs: Any) -> None:
        super().__init__(calibrate)
        if "ngram_range" in tfidf_kwargs:
            tfidf_kwargs["ngram_range"] = tuple(tfidf_kwargs["ngram_range"])
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False,
                                          token_pattern=None, **tfidf_kwargs)

    def _fit_unsupervised(self, s1: Sequence[str], s2: Sequence[str]) -> None:
        self.vectorizer.fit(list(s1) + list(s2))

    def raw_similarity(self, s1: Sequence[str], s2: Sequence[str]) -> np.ndarray:
        """Cosine of the two TF-IDF vectors, one value per pair."""
        a = self.vectorizer.transform(list(s1))
        b = self.vectorizer.transform(list(s2))
        # Rows are L2-normalised by TfidfVectorizer, so the dot product is the cosine.
        return np.asarray(a.multiply(b).sum(axis=1)).ravel()


class GloveBaseline(BaselineModel):
    """B1: (weighted) average of GloVe word vectors, compared with cosine similarity.

    Args:
        vectors: A gensim ``KeyedVectors`` object, or the name of a gensim-data
            model (e.g. ``"glove-wiki-gigaword-300"``) to load.
        weighting: ``"none"`` for a plain average, ``"sif"`` for smooth inverse
            frequency weights ``a / (a + p(w))``.
        sif_a: The SIF smoothing constant ``a``.
        remove_pc: Subtract the projection on the first principal component of
            the training sentence embeddings (the "common discourse" direction).
    """

    name = "glove"

    def __init__(
        self,
        vectors: Any = "glove-wiki-gigaword-300",
        weighting: str = "none",
        sif_a: float = 1e-3,
        remove_pc: bool = False,
        calibrate: bool = True,
    ) -> None:
        super().__init__(calibrate)
        if weighting not in {"none", "sif"}:
            raise ValueError(f"unknown weighting {weighting!r}")
        self.kv = load_word_vectors(vectors) if isinstance(vectors, str) else vectors
        self.weighting = weighting
        self.sif_a = sif_a
        self.remove_pc = remove_pc
        self._word_prob: dict[str, float] = {}
        self._pc: np.ndarray | None = None

    def _fit_unsupervised(self, s1: Sequence[str], s2: Sequence[str]) -> None:
        counts = Counter(tok for s in list(s1) + list(s2) for tok in tokenize(s))
        total = sum(counts.values())
        self._word_prob = {w: c / total for w, c in counts.items()}
        self._pc = None
        if self.remove_pc:
            emb = self._embed_raw(list(s1) + list(s2))
            emb = emb[np.linalg.norm(emb, axis=1) > 0]
            # First right-singular vector = first principal component (uncentred, as in the paper).
            _, _, vt = np.linalg.svd(emb, full_matrices=False)
            self._pc = vt[0]

    def _weight(self, token: str) -> float:
        if self.weighting == "none":
            return 1.0
        # Unseen words get the smallest probability, i.e. the largest weight.
        p = self._word_prob.get(token, 0.0)
        return self.sif_a / (self.sif_a + p)

    def _embed_raw(self, sentences: Sequence[str]) -> np.ndarray:
        """Weighted average embedding per sentence; zero vector if no word is known."""
        dim = self.kv.vector_size
        out = np.zeros((len(sentences), dim), dtype=np.float32)
        for i, s in enumerate(sentences):
            toks = [t for t in tokenize(s) if t in self.kv.key_to_index]
            if not toks:
                continue
            weights = np.array([self._weight(t) for t in toks], dtype=np.float32)
            out[i] = weights @ self.kv[toks] / len(toks)
        return out

    def embed(self, sentences: Sequence[str]) -> np.ndarray:
        """Sentence embeddings after optional principal-component removal."""
        emb = self._embed_raw(sentences)
        if self._pc is not None:
            emb = emb - np.outer(emb @ self._pc, self._pc)
        return emb

    def raw_similarity(self, s1: Sequence[str], s2: Sequence[str]) -> np.ndarray:
        """Cosine of the two sentence embeddings (average or SIF), one value per pair."""
        return cosine_rows(self.embed(s1), self.embed(s2))


_VECTOR_CACHE: dict[str, Any] = {}


def load_word_vectors(name: str) -> Any:
    """Load (and cache in memory) a gensim-data word-vector model by name.

    Vectors are stored under ``data/raw/gensim-data`` (downloaded on first use)
    unless the ``GENSIM_DATA_DIR`` environment variable says otherwise.
    """
    if name not in _VECTOR_CACHE:
        os.environ.setdefault("GENSIM_DATA_DIR", str(PROJECT_ROOT / "data" / "raw" / "gensim-data"))
        import gensim.downloader as api

        _VECTOR_CACHE[name] = api.load(name)
    return _VECTOR_CACHE[name]


def build_baseline(spec: dict[str, Any]) -> BaselineModel:
    """Instantiate a baseline from a config entry ``{type, calibrate, params}``."""
    kind = spec["type"]
    calibrate = spec.get("calibrate", True)
    params = dict(spec.get("params", {}))
    if kind == "jaccard":
        model: BaselineModel = JaccardBaseline(calibrate=calibrate)
    elif kind == "tfidf":
        model = TfidfBaseline(calibrate=calibrate, **params)
    elif kind == "glove":
        model = GloveBaseline(calibrate=calibrate, **params)
    else:
        raise ValueError(f"unknown baseline type {kind!r}")
    model.name = spec.get("name", model.name)
    return model
