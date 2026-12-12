"""Helpers for the Streamlit demo (``app.py``), kept free of Streamlit so they can be tested.

- which models the demo offers and where their checkpoints are
- example pairs (the phenomena studied in the project)
- word highlighting as HTML, tables of the M3 alignment and of the top words
"""

from __future__ import annotations

import html
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models.utils import resolve
from src.explain import SIGNED, Explanation


@dataclass(frozen=True)
class DemoModel:
    """A model offered in the demo: label, checkpoint folder and allowed explanation methods."""
    label: str
    checkpoint: str          # folder name inside the checkpoint directory
    methods: tuple[str, ...]
    description: str


POST_HOC = ("occlusion", "lime", "integrated_gradients", "attention")
MODELS = (
    DemoModel("M3 alignment (explainable)", "m3_minilm-s42", ("alignment", *POST_HOC),
              "MiniLM token alignment: the score is a weighted sum of word matches, so its "
              "explanation is exact."),
    DemoModel("Bi-encoder (MiniLM)", "bi_minilm-s42", POST_HOC,
              "Each sentence is encoded alone (mean pooling); score = cosine similarity."),
    DemoModel("Cross-encoder (DistilRoBERTa)", "cross_distilroberta-s42", POST_HOC,
              "Both sentences are read together; a regression head gives the score."),
)
METHOD_INFO = {
    "alignment": ("M3 exact explanation", "Each word's exact share of M3's score (score points). "
                  "Positive = better matched than average, pulls the score up."),
    "occlusion": ("Occlusion", "Score drop when the word is deleted. Model-agnostic, one forward pass per word."),
    "lime": ("LIME", "Weighted linear model fitted on 300 random word deletions."),
    "integrated_gradients": ("Integrated Gradients", "Gradient path integral from an all-[PAD] input (32 steps)."),
    "attention": ("Attention rollout", "Attention flow through all layers. Unsigned: how much the "
                  "model looks at a word, not whether it raises or lowers the score."),
}
# Measured in the project (README): shown so users know how far to trust each method.
METHOD_QUALITY = {
    "alignment": "exact by construction; e-SNLI AUPRC 0.61",
    "occlusion": "faithful on all models (day 5)",
    "lime": "faithful, slower and slightly noisy",
    "integrated_gradients": "high comprehensiveness, poor sufficiency on siamese models",
    "attention": "worse than random on faithfulness (day 5)",
}
EXAMPLES = (
    ("Paraphrase", "A man is playing a guitar.", "Someone is playing an instrument."),
    ("Negation", "You should do it.", "You should never do it."),
    ("Word order", "The dog chased the cat.", "The cat chased the dog."),
    ("Numbers", "Three people are riding horses.", "Two people are riding horses."),
    ("Antonym", "KL shares higher at mid-afternoon", "KL shares lower at mid-morning"),
    ("Lexical trap", "It's not a good idea.", "It's not just a good idea, it's an excellent idea."),
    ("Unrelated", "A woman is slicing an onion.", "The stock market fell sharply today."),
)
SCALE = ((4.5, "equivalent"), (3.5, "mostly equivalent, minor details differ"),
         (2.5, "roughly equivalent, important details differ"), (1.5, "not equivalent, same topic"),
         (0.5, "not equivalent, few details shared"), (-1.0, "unrelated"))


def checkpoint_dir() -> Path:
    """Folder holding the checkpoints (``STS_CHECKPOINTS`` overrides the default)."""
    return resolve(os.environ.get("STS_CHECKPOINTS", "models/checkpoints"))


def available_models(root: Path | None = None) -> list[DemoModel]:
    """The demo models whose checkpoint is present."""
    root = root or checkpoint_dir()
    return [m for m in MODELS if (root / m.checkpoint / "meta.json").exists()]


def describe_score(score: float) -> str:
    """STS-B annotation guideline wording for a 0-5 score."""
    return next(text for low, text in SCALE if score >= low)


def color(value: float, scale: float, signed: bool) -> str:
    """Background colour: blue = raises similarity, red = lowers it (unsigned: blue only)."""
    if scale <= 0:
        return "rgba(0,0,0,0)"
    x = float(np.clip(value / scale, -1, 1))
    if not signed:
        x = abs(x)
    alpha = round(0.85 * abs(x), 3)
    return f"rgba(33,102,172,{alpha})" if x >= 0 else f"rgba(178,24,43,{alpha})"


def highlight_html(words: list[str], values: np.ndarray, scale: float, signed: bool) -> str:
    """Words as coloured inline boxes; the exact value appears on hover."""
    spans = []
    for w, v in zip(words, values):
        bg = color(float(v), scale, signed)
        dark = scale > 0 and abs(v) / scale > 0.6
        spans.append(f'<span title="{float(v):+.3f}" style="background:{bg};'
                     f'color:{"white" if dark else "inherit"};padding:2px 5px;margin:2px;'
                     f'border-radius:4px;display:inline-block">{html.escape(w)}</span>')
    return "".join(spans)


def explanation_scale(exp: Explanation) -> float:
    """One colour scale for both sentences: the largest |value| of the pair."""
    vals = np.abs(exp.attr)
    return float(vals.max()) if vals.size else 0.0


def top_words(exp: Explanation, k: int = 5) -> pd.DataFrame:
    """The words that raise and lower the score most (by |value| for unsigned methods)."""
    rows = [("Sentence 1", w, float(v)) for w, v in zip(exp.words_a, exp.attr_a)]
    rows += [("Sentence 2", w, float(v)) for w, v in zip(exp.words_b, exp.attr_b)]
    df = pd.DataFrame(rows, columns=["sentence", "word", "value"])
    df = df[df.word.str.contains(r"\w", regex=True)]
    if SIGNED.get(exp.method, True):
        low = df.nsmallest(k, "value").assign(effect="lowers similarity")
        high = df.nlargest(k, "value").assign(effect="raises similarity")
        return pd.concat([low[low.value < 0], high[high.value > 0]], ignore_index=True)
    return df.reindex(df.value.abs().sort_values(ascending=False).index).head(k).assign(effect="attended")


def alignment_table(explanation: dict[str, Any]) -> pd.DataFrame:
    """M3's token alignment for sentence 1: best match in sentence 2, cosine, weight, contribution."""
    sm = explanation["sim_matrix"]
    return pd.DataFrame({
        "token (S1)": explanation["tokens_a"],
        "best match (S2)": explanation["best_match_a"],
        "cosine": sm.max(1).round(3) if sm.size else [],
        "soft match": np.round(explanation["match_a"], 3),
        "IDF weight": np.round(explanation["weight_a"], 3),
    })
