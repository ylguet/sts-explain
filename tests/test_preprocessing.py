"""Tests for text normalisation, rescaling and the per-dataset processors."""

import numpy as np
import pandas as pd
import pytest

from models.utils import tokenize
from src.preprocessing import COLUMNS, normalize_text, process_paws, process_sick, process_stsb, rescale


def test_normalize_collapses_whitespace_and_unicode() -> None:
    assert normalize_text("  A man   is\tplaying. ") == "A man is playing."


def test_normalize_detokenizes_paws_style_text() -> None:
    text = "He was born in Paris , France ( 1990 ) and did n't leave ."
    assert normalize_text(text, detokenize=True) == "He was born in Paris, France (1990) and didn't leave."


def test_tokenize_keeps_numbers_and_contractions() -> None:
    assert tokenize("A man's 3.5 dogs!") == ["a", "man's", "3.5", "dogs"]
    assert tokenize("!!!") == []


def test_rescale_maps_sick_range_to_stsb_range() -> None:
    out = rescale(pd.Series([1.0, 3.0, 5.0]), 1.0, 5.0)
    assert out.tolist() == [0.0, 2.5, 5.0]


def test_process_stsb_schema_and_dedup() -> None:
    raw = pd.DataFrame({
        "sentence1": ["A cat.", "A cat.", "  "],
        "sentence2": ["A dog.", "A dog.", "x"],
        "score": [1.0, 1.0, 3.0],
        "genre": ["main-captions", "main-captions", "main-forums"],
        "dataset": ["MSRvid"] * 3,
    })
    df = process_stsb(raw, "train")
    assert list(df.columns) == COLUMNS
    assert len(df) == 1  # duplicate and empty sentence removed
    assert df.loc[0, "genre"] == "captions" and df.loc[0, "pair_id"] == "stsb-train-0"


def test_process_sick_joins_scores_case_insensitively() -> None:
    raw = pd.DataFrame({"text1": ["A boy runs", "No match"], "text2": ["A kid runs", "here"], "label": [0, 1]})
    scores = pd.DataFrame({"sentence1": ["a boy  runs"], "sentence2": ["A kid runs"], "score": [5.0]})
    df = process_sick(raw, "test", scores=scores)
    assert len(df) == 1
    assert df.loc[0, "score"] == pytest.approx(5.0) and df.loc[0, "entail"] == "entailment"


def test_process_paws_keeps_binary_label_and_nan_score() -> None:
    raw = pd.DataFrame({"sentence1": ["a b ."], "sentence2": ["b a ."], "label": [0]})
    df = process_paws(raw, "test")
    assert df.loc[0, "label"] == 0 and np.isnan(df.loc[0, "score"])
    assert df.loc[0, "s1"] == "a b."


def test_process_stsb_unifies_forum_genre() -> None:
    raw = pd.DataFrame({"sentence1": ["a", "b"], "sentence2": ["c", "d"], "score": [1.0, 2.0],
                        "genre": ["main-forum", "main-forums"], "dataset": ["deft-forum"] * 2})
    assert process_stsb(raw, "test")["genre"].tolist() == ["forum", "forum"]
