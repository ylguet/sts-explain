"""Tests for the rule-based error analysis (src/error_analysis.py)."""

import pandas as pd

from src.error_analysis import (case_studies, content_words, has_negation, numbers, pair_features,
                                proper_names, stem, tag_pairs)


def test_stem_and_content_words() -> None:
    assert stem("dogs") == stem("dog") == "dog"
    assert stem("playing") == "play" and stem("glass") == "glass"
    # stop words, punctuation, negation and numbers are not content words
    assert content_words("The two dogs are not playing.") == ["dog", "play"]


def test_negation_and_numbers() -> None:
    assert has_negation("You shouldn't do it.") and has_negation("There is no rule.")
    assert not has_negation("Emptiness is a word.")
    assert numbers("Shares fell 1.9 percent to $1,200 and three more.") == {"1.9", "1200", "three"}


def test_proper_names_skip_sentence_start_and_title_case() -> None:
    assert proper_names("Obama met Merkel in Berlin.") == {"merkel", "berlin"}
    assert proper_names("Supreme Court to Hear Voting Rights Act Case") == set()


def test_pair_features_tags() -> None:
    f = pair_features("You should do it.", "You should never do it.")
    assert f["negation"] and not f["numbers"] and f["overlap"] == 1.0
    f = pair_features("The dog chased the cat.", "The cat chased the dog.")
    assert f["word_order"] and not f["one_word_swap"]
    f = pair_features("Three people ride horses.", "Two people ride horses.")
    assert f["numbers"] and not f["word_order"]
    f = pair_features("A man plays a guitar.", "A woman plays a guitar.")
    assert f["one_word_swap"] and f["only_a"] == ["man"] and f["only_b"] == ["woman"]


def test_tag_pairs_direction_tags_only_on_errors() -> None:
    df = pd.DataFrame({
        "pair_id": ["a", "b", "c"],
        "s1": ["A man plays a guitar.", "Kids eat lunch.", "A man plays a guitar."],
        "s2": ["A man plays a red guitar.", "Children have a meal.", "A man plays a guitar."],
        "score": [1.0, 4.5, 5.0], "pred": [4.0, 1.0, 4.8],
    })
    t = tag_pairs(df, threshold=1.0).set_index("pair_id")
    assert t.error.tolist() == [True, True, False]
    assert t.loc["a", "lexical_trap"] and not t.loc["a", "paraphrase"]
    assert t.loc["b", "paraphrase"] and not t.loc["b", "lexical_trap"]
    assert not t.loc["c", ["lexical_trap", "paraphrase", "other"]].any()


def test_case_studies_pick_largest_error_without_repeats() -> None:
    df = pd.DataFrame({
        "pair_id": ["a", "b", "c"], "s1": ["x"] * 3, "s2": ["y"] * 3, "score": [0.0, 1.0, 2.0],
        "pred": [3.0, 4.5, 2.1], "negation": [True, True, False], "numbers": [True, False, False],
    })
    df["err"] = df.pred - df.score
    df["error"] = df.err.abs() > 1
    cases = case_studies(df, ["negation", "numbers"])
    assert [c["pair_id"] for c in cases] == ["b", "a"]
