"""Figures for the explanation experiments (day 4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

METHOD_LABELS = {"occlusion": "Occlusion", "lime": "LIME", "integrated_gradients": "Integr. Gradients",
                 "attention": "Attention rollout", "alignment": "M3 alignment (exact)"}


def _row(ax: plt.Axes, y: int, words: list[str], values: np.ndarray, x0: float, cmap, scale: float) -> float:
    """Draw one row of coloured word boxes starting at ``x0``; return the end position."""
    x = x0
    for w, v in zip(words, values):
        width = 0.35 + 0.11 * len(w)
        color = cmap(0.5 + 0.5 * v / scale) if scale > 0 else cmap(0.5)
        ax.add_patch(plt.Rectangle((x, y - 0.4), width - 0.05, 0.8, color=color, lw=0))
        ax.text(x + (width - 0.05) / 2, y, w, ha="center", va="center", fontsize=8)
        x += width
    return x


def plot_examples(records: list[dict[str, Any]], cfg: dict[str, Any], fig_dir: Path) -> list[Path]:
    """One figure per example pair: rows = model x method, words coloured by importance.

    Each row is scaled by its own maximum |value| (methods have different units);
    red = lowers similarity, blue = raises it. Attention is unsigned (blue only).
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("RdBu")
    paths = []
    for ex in cfg.get("examples", []):
        recs = [r for r in records if r["pair_id"] == f"example:{ex['name']}"]
        if not recs:
            continue
        width = 1.5 + sum(0.35 + 0.11 * len(w) for w in recs[0]["words_a"] + recs[0]["words_b"]) + 1.0
        fig, ax = plt.subplots(figsize=(max(8, width * 0.9 + 3), 0.42 * len(recs) + 1.2))
        for y, r in enumerate(reversed(recs)):
            vals = np.concatenate([r["attr_a"], r["attr_b"]])
            scale = float(np.max(np.abs(vals))) if len(vals) else 0.0
            end = _row(ax, y, r["words_a"], np.array(r["attr_a"]), 0.0, cmap, scale)
            _row(ax, y, r["words_b"], np.array(r["attr_b"]), end + 0.6, cmap, scale)
            ax.text(-0.2, y, f"{r['model']} · {METHOD_LABELS.get(r['method'], r['method'])}",
                    ha="right", va="center", fontsize=8)
        ax.set_xlim(-0.1, width)
        ax.set_ylim(-0.7, len(recs) - 0.3)
        ax.axis("off")
        gold = f", gold {ex['gold']}" if ex.get("gold") is not None else ""
        scores = ", ".join(dict.fromkeys(f"{r['model']} {r['score']:.2f}" for r in recs))
        ax.set_title(f"S1: {ex['s1']}   |   S2: {ex['s2']}\nscores: {scores}{gold}", fontsize=9, loc="left")
        path = fig_dir / f"explain_{ex['name']}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_alignment_matrix(explanation: dict[str, Any], title: str, path: Path) -> Path:
    """Heatmap of M3's token similarity matrix with each token's best match outlined."""
    sm = explanation["sim_matrix"]
    fig, ax = plt.subplots(figsize=(0.5 * sm.shape[1] + 2, 0.45 * sm.shape[0] + 1.5))
    im = ax.imshow(sm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(sm.shape[1]), explanation["tokens_b"], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(sm.shape[0]), explanation["tokens_a"], fontsize=8)
    for i, j in enumerate(sm.argmax(1)):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="white", lw=1.5))
    fig.colorbar(im, ax=ax, fraction=0.04, label="cosine")
    ax.set_title(f"{title}\nscore {explanation['score']:.2f}, P {explanation['precision']:.2f}, "
                 f"R {explanation['recall']:.2f}", fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
