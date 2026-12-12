"""Score sentence pairs with a trained checkpoint: input checks, timing, model info.

This is the layer the Streamlit demo calls, so it validates inputs and reports
inference time and model size (both required in the demo).

Usage:
    python -m src.inference --model models/checkpoints/bi_minilm \
        --s1 "A man is playing a guitar." --s2 "Someone plays an instrument."
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from models.utils import resolve

if TYPE_CHECKING:
    from models.advanced import NeuralSTSModel

MAX_CHARS = 1000      # longer inputs are rejected with a clear message


class InvalidInputError(ValueError):
    """Raised for inputs the model should not score (empty, too long, not text)."""


@dataclass
class Prediction:
    """One scored pair, with the information the demo displays."""

    score: float            # 0-5
    model: str
    kind: str               # bi_encoder / cross_encoder
    latency_ms: float
    n_parameters: int
    size_mb: float
    truncated: bool         # True if a sentence exceeded max_length subword tokens


def validate_pair(s1: object, s2: object, max_chars: int = MAX_CHARS) -> tuple[str, str]:
    """Check and clean a sentence pair; raise :class:`InvalidInputError` with a readable message."""
    cleaned = []
    for label, s in (("Sentence 1", s1), ("Sentence 2", s2)):
        if not isinstance(s, str):
            raise InvalidInputError(f"{label} must be text, got {type(s).__name__}.")
        s = " ".join(s.split())
        if not s:
            raise InvalidInputError(f"{label} is empty.")
        if len(s) > max_chars:
            raise InvalidInputError(f"{label} is {len(s)} characters long; the limit is {max_chars}.")
        if not any(ch.isalnum() for ch in s):
            raise InvalidInputError(f"{label} contains no letters or digits.")
        cleaned.append(s)
    return cleaned[0], cleaned[1]


@lru_cache(maxsize=4)
def load_model(checkpoint: str, device: str = "auto") -> NeuralSTSModel:
    """Load a checkpoint once and keep it in memory (the demo calls this on every request)."""
    from models.advanced import NeuralSTSModel

    path = resolve(checkpoint)
    if not (Path(path) / "meta.json").exists():
        raise FileNotFoundError(f"No checkpoint at {path}: train it with src.training first.")
    return NeuralSTSModel.load(path, device=device)


def predict_pair(s1: str, s2: str, checkpoint: str, device: str = "auto") -> Prediction:
    """Validate, score and time one sentence pair."""
    s1, s2 = validate_pair(s1, s2)
    model = load_model(checkpoint, device)
    n_tokens = max(len(model.tokenizer.tokenize(s)) for s in (s1, s2))
    t0 = time.perf_counter()
    score = float(model.predict([s1], [s2])[0])
    latency = 1000 * (time.perf_counter() - t0)
    return Prediction(score=score, model=model.name, kind=model.kind, latency_ms=latency,
                      n_parameters=model.n_parameters(), size_mb=model.size_mb(),
                      truncated=n_tokens > model.max_length)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: score one pair and print the result."""
    parser = argparse.ArgumentParser(description="Score one sentence pair (0-5).")
    parser.add_argument("--model", required=True, help="checkpoint folder, e.g. models/checkpoints/bi_minilm")
    parser.add_argument("--s1", required=True)
    parser.add_argument("--s2", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    try:
        p = predict_pair(args.s1, args.s2, args.model, args.device)
    except InvalidInputError as e:
        print(f"Invalid input: {e}", file=sys.stderr)
        return 2
    print(f"score {p.score:.2f} / 5   ({p.model}, {p.latency_ms:.1f} ms, "
          f"{p.n_parameters / 1e6:.1f}M params, {p.size_mb:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
