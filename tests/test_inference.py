"""Tests for input validation in the inference layer used by the demo."""

import pytest

from src.inference import InvalidInputError, validate_pair


def test_valid_pair_is_cleaned() -> None:
    assert validate_pair("  A  cat. ", "A dog.") == ("A cat.", "A dog.")


@pytest.mark.parametrize("s1,s2,msg", [
    ("", "ok", "Sentence 1 is empty"),
    ("ok", "   ", "Sentence 2 is empty"),
    ("?!...", "ok", "no letters"),
    (None, "ok", "must be text"),
    ("x" * 2000, "ok", "limit"),
])
def test_invalid_inputs_raise_readable_errors(s1, s2, msg) -> None:
    with pytest.raises(InvalidInputError, match=msg):
        validate_pair(s1, s2)
