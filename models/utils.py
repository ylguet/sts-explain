"""Shared helpers: seeding, config loading, tokenisation and small math utilities."""

from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Words, numbers (incl. decimals like 3.5) and single punctuation marks.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*|[^\sa-z0-9]", re.IGNORECASE)


def set_seed(seed: int) -> None:
    """Fix every random number generator we use so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is optional for the day-1 baselines
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config; a ``base:`` key pulls in and merges a shared parent config."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = _deep_merge(load_config(base), cfg)
    return cfg


def resolve(path: str | Path) -> Path:
    """Turn a project-relative path into an absolute one."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def tokenize(text: str, lowercase: bool = True, drop_punct: bool = True) -> list[str]:
    """Simple regex word tokeniser used by the non-neural baselines.

    Args:
        text: Input sentence.
        lowercase: Lower-case tokens before returning them.
        drop_punct: Remove tokens made only of punctuation.

    Returns:
        List of tokens, e.g. ``"A man's 3.5 dogs!" -> ["a", "man's", "3.5", "dogs"]``.
    """
    tokens = _TOKEN_RE.findall(text)
    if drop_punct:
        tokens = [t for t in tokens if any(ch.isalnum() for ch in t)]
    if lowercase:
        tokens = [t.lower() for t in tokens]
    return tokens


def cosine_rows(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Row-wise cosine similarity between two ``(n, d)`` matrices.

    Rows that are all zeros (e.g. sentences with no known word) get similarity 0.
    """
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.where(den > eps, num / np.maximum(den, eps), 0.0)
