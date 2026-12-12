"""Evaluation of explanations (day 5): faithfulness and plausibility.

**Faithfulness** (ERASER, DeYoung et al., 2020), on the day-4 attributions of 100
STS-B test pairs. Words of both sentences are ranked by importance (most
similarity-supporting first) and, for each fraction ``k`` of words in ``BINS``:

- comprehensiveness_k = f(pair) - f(pair without its top-k words)   (higher = better)
- sufficiency_k       = f(pair) - f(only its top-k words)           (lower = better)

Both are averaged over the bins (AOPC). ``f`` is the 0-5 score of the model
being explained. A random ranking (mean of 3 draws) is the reference.

**Plausibility** on e-SNLI (ERASER version): humans highlighted the words that
justify the NLI label. For contradiction and neutral pairs these are the words
that make the two sentences differ, i.e. what an STS explanation should flag
as *lowering* similarity. Each method's word scores (negated for signed
methods, as is for unsigned attention) are compared with the highlights by:

- AUPRC (average precision over the words of the pair), and
- R-precision: the share of the top-|highlights| words that are highlighted
  (equal to token-level F1 at that cut-off).

Usage::

    python -m src.explain_eval --config configs/explain_eval.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import zlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from models.advanced import NeuralSTSModel
from models.utils import load_config, resolve, set_seed
from src.explain import SIGNED, explain_pair, mean_ci, rebuild, split_words

BINS = (0.1, 0.2, 0.3, 0.5)
N_RANDOM = 3


# ---------------------------------------------------------------- faithfulness
def top_k(order: np.ndarray, frac: float) -> np.ndarray:
    """Boolean mask of the first ``ceil(frac * n)`` words of ``order`` (at least one)."""
    n = len(order)
    mask = np.zeros(n, dtype=bool)
    mask[order[:max(1, math.ceil(frac * n))]] = True
    return mask


def faithfulness(model: Any, s1: str, s2: str, orders: list[np.ndarray],
                 bins: tuple[float, ...] = BINS) -> list[dict[str, float]]:
    """Comprehensiveness and sufficiency (AOPC over ``bins``) for each word ranking in ``orders``.

    All perturbed pairs of all rankings are scored in one batch.
    """
    sa, sb = split_words(s1), split_words(s2)
    na = len(sa)
    texts_a, texts_b = [s1], [s2]
    for order in orders:
        for frac in bins:
            top = top_k(order, frac)
            for keep in (~top, top):                       # comprehensiveness, sufficiency
                texts_a.append(rebuild(s1, sa, keep[:na]))
                texts_b.append(rebuild(s2, sb, keep[na:]))
    preds = np.asarray(model.predict(texts_a, texts_b), dtype=float)
    full, rest = preds[0], preds[1:].reshape(len(orders), len(bins), 2)
    out = []
    for r in rest:
        out.append({"comprehensiveness": float(np.mean(full - r[:, 0])),
                    "sufficiency": float(np.mean(full - r[:, 1])),
                    **{f"comp@{b}": float(full - r[i, 0]) for i, b in enumerate(bins)},
                    **{f"suff@{b}": float(full - r[i, 1]) for i, b in enumerate(bins)}})
    return out


def run_faithfulness(cfg: dict[str, Any], out_dir: Path) -> pd.DataFrame:
    """Faithfulness of every saved attribution, plus the random reference."""
    from src.preprocessing import load_processed

    records = [json.loads(line) for line in open(resolve(cfg["faithfulness"]["attributions"]))]
    records = [r for r in records if not str(r["pair_id"]).startswith("example:")]
    test = load_processed("stsb", "test", resolve(cfg["paths"]["processed_dir"])).set_index("pair_id")
    bins = tuple(cfg["faithfulness"].get("bins", BINS))
    rows = []
    for spec in cfg["models"]:
        model = NeuralSTSModel.load(resolve(spec["checkpoint"]))
        recs = [r for r in records if r["model"] == spec["name"]]
        print(f"== faithfulness {spec['name']}: {len(recs)} explanations", flush=True)
        by_pair: dict[str, list[dict]] = {}
        for r in recs:
            by_pair.setdefault(r["pair_id"], []).append(r)
        for pid, group in by_pair.items():
            s1, s2 = test.loc[pid, "s1"], test.loc[pid, "s2"]
            n = len(group[0]["attr_a"]) + len(group[0]["attr_b"])
            assert n == len(split_words(s1)) + len(split_words(s2)), pid
            rng = np.random.default_rng(zlib.crc32(str(pid).encode()))
            orders = [np.argsort(-np.array(r["attr_a"] + r["attr_b"]), kind="stable") for r in group]
            orders += [rng.permutation(n) for _ in range(N_RANDOM)]
            res = faithfulness(model, s1, s2, orders, bins)
            for r, f in zip(group, res):
                rows.append({"model": spec["name"], "method": r["method"], "pair_id": pid, **f})
            rand = pd.DataFrame(res[len(group):]).mean().to_dict()
            rows.append({"model": spec["name"], "method": "random", "pair_id": pid, **rand})
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "faithfulness.parquet", index=False)
    return df


def faithfulness_table(df: pd.DataFrame, n_boot: int = 1000) -> str:
    """Markdown table of comprehensiveness and sufficiency per model and method, with 95% CIs."""
    lines = ["## Faithfulness (ERASER AOPC over 10/20/30/50% of words, STS-B test, 100 pairs)", "",
             "Comprehensiveness: score drop when the top words are deleted (higher = more faithful). "
             "Sufficiency: score drop when *only* the top words are kept (lower = more faithful). "
             "Units: STS points (0-5). Mean [95% bootstrap CI].", "",
             "| Model | Method | Comprehensiveness ↑ | Sufficiency ↓ |", "|---|---|---|---|"]
    order = ["alignment", "occlusion", "lime", "integrated_gradients", "attention", "random"]
    for model, g in df.groupby("model", sort=False):
        for meth in [m for m in order if m in set(g.method)]:
            h = g[g.method == meth]
            c, s = mean_ci(h.comprehensiveness.tolist(), n_boot), mean_ci(h.sufficiency.tolist(), n_boot)
            lines.append(f"| {model} | {meth} | {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}] | "
                         f"{s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}] |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- plausibility
def esnli_pairs(raw_path: Path, n_per_class: int, seed: int,
                classes: tuple[str, ...] = ("contradiction", "neutral")) -> pd.DataFrame:
    """Sample e-SNLI test pairs with at least one highlighted word; human masks per word."""
    raw = pd.read_parquet(raw_path)
    rows = []
    for _, r in raw[raw.classification.isin(classes)].iterrows():
        s1, m1 = _highlight_mask(list(r.premise), r.premise_evidence_span)
        s2, m2 = _highlight_mask(list(r.hypothesis), r.hypothesis_evidence_span)
        if m1.any() or m2.any():
            rows.append({"pair_id": r.doc_id, "s1": s1, "s2": s2, "label": r.classification,
                         "human_a": m1.tolist(), "human_b": m2.tolist()})
    df = pd.DataFrame(rows)
    parts = [df[df.label == c].sample(n=min(n_per_class, int((df.label == c).sum())), random_state=seed)
             for c in classes]
    return pd.concat(parts).reset_index(drop=True)


def _highlight_mask(tokens: list[str], spans: Any) -> tuple[str, np.ndarray]:
    """Sentence text and, for each word of ``split_words(text)``, whether a human highlighted it.

    e-SNLI tokens are whitespace-separated and spans are ``[start, end)`` token
    indices. Punctuation attached to a highlighted token ("cart.") is not counted.
    """
    text = " ".join(tokens)
    starts = np.cumsum([0] + [len(t) + 1 for t in tokens[:-1]])
    marked = np.zeros(len(text), dtype=bool)
    for s, e in spans:
        for t in range(int(s), int(e)):
            marked[starts[t]:starts[t] + len(tokens[t])] = True
    words = split_words(text)
    mask = np.array([bool(marked[ws:we].any()) and any(ch.isalnum() for ch in w) for w, ws, we in words])
    return text, mask


def plausibility_scores(attr: np.ndarray, human: np.ndarray, signed: bool) -> dict[str, float]:
    """AUPRC and R-precision of ``attr`` (negated if signed) against the human mask."""
    score = -attr if signed else attr
    k = int(human.sum())
    top = np.argsort(-score, kind="stable")[:k]
    return {"auprc": float(average_precision_score(human, score)), "r_precision": float(human[top].mean())}


def run_plausibility(cfg: dict[str, Any], out_dir: Path) -> pd.DataFrame:
    """Score every method against e-SNLI human highlights; returns one row per pair and method."""
    pcfg = cfg["plausibility"]
    pairs = esnli_pairs(resolve(pcfg["raw"]), pcfg["n_per_class"], cfg["seed"])
    kwargs = cfg.get("method_params", {})
    rows, records = [], []
    for spec in cfg["models"]:
        model = NeuralSTSModel.load(resolve(spec["checkpoint"]))
        model.name = spec["name"]
        methods = [m for m in cfg["methods"] if m != "alignment" or model.kind == "alignment"]
        print(f"== plausibility {spec['name']}: {len(pairs)} e-SNLI pairs x {methods}", flush=True)
        for i, p in pairs.iterrows():
            human = np.array(p.human_a + p.human_b)
            rng = np.random.default_rng(i)
            rand = [plausibility_scores(rng.random(len(human)), human, False) for _ in range(10)]
            rows.append({"model": spec["name"], "method": "random", "pair_id": p.pair_id, "label": p.label,
                         **pd.DataFrame(rand).mean().to_dict()})
            for m in methods:
                exp = explain_pair(model, p.s1, p.s2, m, **kwargs.get(m, {}))
                assert len(exp.attr) == len(human), p.pair_id
                rows.append({"model": spec["name"], "method": m, "pair_id": p.pair_id, "label": p.label,
                             **plausibility_scores(exp.attr, human, SIGNED[m])})
                rec = exp.to_record()
                rec.update(pair_id=p.pair_id, label=p.label, human_a=p.human_a, human_b=p.human_b)
                records.append(rec)
            if (i + 1) % 50 == 0:
                print(f"   {i + 1}/{len(pairs)}", flush=True)
    with open(out_dir / "esnli_attributions.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "plausibility.parquet", index=False)
    return df


def plausibility_table(df: pd.DataFrame, n_boot: int = 1000) -> str:
    """Markdown table of AUPRC and R-precision per model and method, with 95% CIs."""
    n = df.pair_id.nunique()
    lines = [f"## Plausibility (e-SNLI test, {n} contradiction + neutral pairs with human highlights)", "",
             "Do the words a method says *lower* similarity match the words humans highlighted? "
             "Mean [95% bootstrap CI].", "",
             "| Model | Method | AUPRC ↑ | R-precision ↑ | AUPRC contradiction | AUPRC neutral |",
             "|---|---|---|---|---|---|"]
    order = ["alignment", "occlusion", "lime", "integrated_gradients", "attention", "random"]
    for model, g in df.groupby("model", sort=False):
        for meth in [m for m in order if m in set(g.method)]:
            h = g[g.method == meth]
            a, r = mean_ci(h.auprc.tolist(), n_boot), mean_ci(h.r_precision.tolist(), n_boot)
            by = h.groupby("label").auprc.mean()
            lines.append(f"| {model} | {meth} | {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}] | "
                         f"{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}] | {by.get('contradiction', float('nan')):.3f} | "
                         f"{by.get('neutral', float('nan')):.3f} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main
def run(config_path: str, parts: tuple[str, ...] = ("faithfulness", "plausibility")) -> Path:
    """Run the selected evaluation parts from a config and write their tables."""
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    out_dir = resolve(cfg["paths"]["results_dir"]) / cfg.get("output", "explanations")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_boot = cfg.get("evaluation", {}).get("n_bootstrap", 1000)
    sections = []
    if "faithfulness" in parts:
        sections.append(faithfulness_table(run_faithfulness(cfg, out_dir), n_boot))
    elif (out_dir / "faithfulness.parquet").exists():
        sections.append(faithfulness_table(pd.read_parquet(out_dir / "faithfulness.parquet"), n_boot))
    if "plausibility" in parts:
        sections.append(plausibility_table(run_plausibility(cfg, out_dir), n_boot))
    elif (out_dir / "plausibility.parquet").exists():
        sections.append(plausibility_table(pd.read_parquet(out_dir / "plausibility.parquet"), n_boot))
    text = "\n".join(sections)
    (out_dir / "evaluation.md").write_text(text)
    print(text)
    print(f"Results written to {out_dir.relative_to(resolve('.'))}/evaluation.md")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Faithfulness and plausibility of explanations.")
    parser.add_argument("--config", required=True, help="e.g. configs/explain_eval.yaml")
    parser.add_argument("--only", choices=["faithfulness", "plausibility"], help="run one part only")
    args = parser.parse_args(argv)
    run(args.config, (args.only,) if args.only else ("faithfulness", "plausibility"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
