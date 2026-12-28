"""Tests for the demo helpers (src/demo.py) and a smoke test of the Streamlit app."""

import json

import numpy as np
import pytest

from src.demo import (MODELS, available_models, color, describe_score, highlight_html, top_words)
from src.explain import Explanation


def _exp(method="occlusion"):
    return Explanation(method, "m", ["A", "man", "plays", "."], ["A", "man", "never", "plays", "."],
                       np.array([0.1, 0.8, 0.3, 0.0]), np.array([0.1, 0.7, -0.9, 0.2, 0.0]), 3.0)


def test_describe_score_follows_sts_scale() -> None:
    assert describe_score(5.0) == "equivalent"
    assert describe_score(3.0).startswith("roughly equivalent")
    assert describe_score(0.0) == "unrelated"


def test_color_sign_and_unsigned() -> None:
    assert color(1.0, 1.0, True).startswith("rgba(33,102,172")     # blue = raises
    assert color(-1.0, 1.0, True).startswith("rgba(178,24,43")     # red = lowers
    assert color(-1.0, 1.0, False).startswith("rgba(33,102,172")   # unsigned: magnitude only
    assert color(0.5, 0.0, True) == "rgba(0,0,0,0)"


def test_highlight_html_escapes_words() -> None:
    out = highlight_html(["<b>", "ok"], np.array([0.5, -0.5]), 0.5, True)
    assert "&lt;b&gt;" in out and "<b>" not in out
    assert out.count("<span") == 2 and 'title="-0.500"' in out


def test_top_words_signed_and_unsigned() -> None:
    t = top_words(_exp(), k=2)
    lowers = t[t.effect == "lowers similarity"]
    assert lowers.word.tolist() == ["never"]                       # only negative values
    assert t[t.effect == "raises similarity"].word.tolist() == ["man", "man"]
    assert "." not in t.word.tolist()
    u = top_words(_exp("attention"), k=1)
    assert u.word.tolist() == ["never"] and (u.effect == "attended").all()


def test_available_models_checks_meta(tmp_path) -> None:
    (tmp_path / MODELS[1].checkpoint).mkdir()
    (tmp_path / MODELS[1].checkpoint / "meta.json").write_text(json.dumps({}))
    (tmp_path / MODELS[0].checkpoint).mkdir()                      # no meta.json -> not offered
    assert [m.label for m in available_models(tmp_path)] == [MODELS[1].label]


def test_only_m3_offers_the_exact_explanation() -> None:
    assert [m.label for m in MODELS if "alignment" in m.methods] == [MODELS[0].label]


@pytest.mark.skipif(not available_models(), reason="needs the trained seed-42 checkpoints")
def test_app_runs_and_scores_the_default_pair() -> None:
    from streamlit.testing.v1 import AppTest

    from models.utils import resolve

    at = AppTest.from_file(str(resolve("app.py")), default_timeout=120).run()
    assert not at.exception
    assert at.metric[0].label == "Similarity" and at.metric[0].value.endswith("/ 5")
    at.text_area(key="s1").set_value("   ").run()
    assert not at.exception and "Sentence 1 is empty." in [w.value for w in at.warning]
    assert len(at.warning) == 2  # in the score tab and in the comparison tab
    assert any("What to try" in m.value for m in at.markdown)  # the About tab still renders
