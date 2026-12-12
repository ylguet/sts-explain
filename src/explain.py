"""Word-level explanations of STS predictions (day 4).

Every method returns one importance value per *word* of each sentence, so that
methods, models with different tokenisers and human highlights (e-SNLI, day 5)
can be compared on the same units. Subword scores are summed into their word.

Post-hoc methods (work on any of the three neural models):

- ``occlusion``  Leave-one-word-out: score(pair) - score(pair without the word)
  (Zeiler & Fergus, 2014; Li et al., 2016). Signed, model-agnostic.
- ``lime``  Random word deletions in both sentences, then a weighted linear
  model of the score on word presence (Ribeiro et al., 2016). Signed.
- ``integrated_gradients``  Path integral of the gradient from a baseline where
  every word embedding is replaced by ``[PAD]`` (special tokens kept), to the
  input (Sundararajan et al., 2017). Signed; sums to f(x) - f(baseline).
- ``attention``  Attention rollout through all layers, heads averaged, with the
  residual connection (Abnar & Zuidema, 2020). Unsigned.

By-design explanation (alignment model M3 only):

- ``alignment``  Each word's exact share of the score:
  ``0.5 * w_i * (m_i - P)`` (likewise with ``R`` for the other sentence),
  times the slope of the calibration so the unit is score points. Positive =
  the word is better matched than average and pulls the score up. Because M3's
  score *is* a weighted sum of token matches, this is the ground truth against
  which post-hoc methods applied to M3 can be checked.

Usage::

    python -m src.explain --config configs/explain.yaml
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from models.advanced import MAX_SCORE, NeuralSTSModel
from models.utils import load_config, resolve, set_seed

WORD_RE = re.compile(r"\w+(?:'\w+)?|[^\w\s]")
SIGNED = {"occlusion": True, "lime": True, "integrated_gradients": True, "attention": False, "alignment": True}


# ---------------------------------------------------------------- data types
@dataclass
class Explanation:
    """Word importances for one sentence pair, one model and one method."""

    method: str
    model: str
    words_a: list[str]
    words_b: list[str]
    attr_a: np.ndarray
    attr_b: np.ndarray
    score: float                      # model score of the full pair, 0-5
    seconds: float = 0.0
    info: dict[str, float] = field(default_factory=dict)

    @property
    def attr(self) -> np.ndarray:
        """Both sentences' importances concatenated (A then B)."""
        return np.concatenate([self.attr_a, self.attr_b])

    def to_record(self) -> dict[str, Any]:
        """JSON-serialisable form of the explanation (rounded attributions)."""
        return {"method": self.method, "model": self.model, "words_a": self.words_a, "words_b": self.words_b,
                "attr_a": [round(float(x), 6) for x in self.attr_a],
                "attr_b": [round(float(x), 6) for x in self.attr_b],
                "score": round(self.score, 4), "seconds": round(self.seconds, 4), "info": self.info}


# ---------------------------------------------------------------- words
def split_words(text: str) -> list[tuple[str, int, int]]:
    """Words and punctuation marks with their character spans."""
    return [(m.group(), m.start(), m.end()) for m in WORD_RE.finditer(text)]


def rebuild(text: str, spans: list[tuple[str, int, int]], keep: np.ndarray) -> str:
    """The sentence with the words where ``keep`` is False deleted.

    Original spacing is kept (``"guitar."`` stays ``"guitar."``), so keeping every
    word gives back the (whitespace-normalised) original sentence.
    """
    out: list[str] = []
    for (word, start, _), k in zip(spans, keep):
        if not k:
            continue
        if out and start > 0 and text[start - 1].isspace():
            out.append(" ")
        out.append(word)
    return "".join(out)


def token_to_word(offsets: list[tuple[int, int]], spans: list[tuple[str, int, int]]) -> np.ndarray:
    """Index of the word containing each token (-1 for special tokens)."""
    idx = np.full(len(offsets), -1)
    for t, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        for w, (_, ws, we) in enumerate(spans):
            if ws <= s < we or (s < we and e > ws):
                idx[t] = w
                break
    return idx


def to_words(token_scores: np.ndarray, word_idx: np.ndarray, n_words: int) -> np.ndarray:
    """Sum subword scores into their word."""
    keep = word_idx >= 0
    return np.bincount(word_idx[keep], weights=token_scores[keep], minlength=n_words)[:n_words]


def _encode_single(model: NeuralSTSModel, text: str) -> tuple[dict[str, torch.Tensor], list]:
    enc = model.tokenizer([text], truncation=True, max_length=model.max_length, return_tensors="pt",
                          return_offsets_mapping=True, return_special_tokens_mask=True)
    offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
    return {k: v.to(model.device) for k, v in enc.items()}, offsets


def _encode_pair(model: NeuralSTSModel, s1: str, s2: str
                 ) -> tuple[dict[str, torch.Tensor], list[int | None], list[tuple[int, int]]]:
    """Tokenised pair (cross-encoder) and, per token, (sentence 0/1 or None, offsets)."""
    enc = model.tokenizer([s1], [s2], truncation=True, max_length=model.max_length, return_tensors="pt",
                          return_offsets_mapping=True)
    seq = enc.sequence_ids(0)
    offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
    return {k: v.to(model.device) for k, v in enc.items()}, seq, offsets


def _pair_word_maps(seq: list, offsets: list, spans_a: list, spans_b: list) -> tuple[np.ndarray, np.ndarray]:
    """Word index of each token for sentence A and for sentence B (-1 elsewhere)."""
    off_a = [o if s == 0 else (0, 0) for s, o in zip(seq, offsets)]
    off_b = [o if s == 1 else (0, 0) for s, o in zip(seq, offsets)]
    return token_to_word(off_a, spans_a), token_to_word(off_b, spans_b)


def _score(model: Any, s1: list[str], s2: list[str]) -> np.ndarray:
    return np.asarray(model.predict(s1, s2), dtype=float)


# ---------------------------------------------------------------- methods
def occlusion(model: Any, s1: str, s2: str) -> Explanation:
    """Score drop when each word is deleted (positive = the word supports similarity)."""
    sa, sb = split_words(s1), split_words(s2)
    left = [rebuild(s1, sa, np.arange(len(sa)) != i) for i in range(len(sa))]
    right = [rebuild(s2, sb, np.arange(len(sb)) != j) for j in range(len(sb))]
    preds = _score(model, [s1] + left + [s1] * len(right), [s2] + [s2] * len(left) + right)
    full = preds[0]
    return Explanation("occlusion", getattr(model, "name", "?"), [w for w, *_ in sa], [w for w, *_ in sb],
                       full - preds[1:1 + len(sa)], full - preds[1 + len(sa):], float(full))


def lime(model: Any, s1: str, s2: str, n_samples: int = 300, kernel_width: float = 0.25,
         seed: int = 0) -> Explanation:
    """LIME on word presence in both sentences, with the text-LIME cosine kernel."""
    sa, sb = split_words(s1), split_words(s2)
    na, d = len(sa), len(sa) + len(sb)
    rng = np.random.default_rng(seed)
    z = np.ones((n_samples, d), dtype=bool)
    if d > 1:
        for r in range(1, n_samples):
            off = rng.choice(d, size=rng.integers(1, d), replace=False)  # remove 1..d-1 words
            z[r, off] = False
    texts_a = [rebuild(s1, sa, row[:na]) for row in z]
    texts_b = [rebuild(s2, sb, row[na:]) for row in z]
    y = _score(model, texts_a, texts_b)
    dist = 1.0 - np.sqrt(z.sum(1) / max(d, 1))            # cosine distance to the full pair
    weights = np.sqrt(np.exp(-(dist ** 2) / kernel_width ** 2))
    reg = Ridge(alpha=1.0).fit(z.astype(float), y, sample_weight=weights)
    r2 = float(reg.score(z.astype(float), y, sample_weight=weights))
    coef = reg.coef_
    return Explanation("lime", getattr(model, "name", "?"), [w for w, *_ in sa], [w for w, *_ in sb],
                       coef[:na], coef[na:], float(y[0]), info={"r2": r2})


def _baseline_embeds(model: NeuralSTSModel, ids: torch.Tensor, special: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Input word embeddings and the IG baseline ([PAD] everywhere except special tokens)."""
    emb_layer = model.net.encoder.get_input_embeddings()
    pad = model.tokenizer.pad_token_id if model.tokenizer.pad_token_id is not None else 0
    emb = emb_layer(ids).detach()
    base = emb_layer(torch.full_like(ids, pad)).detach()
    base = torch.where(special.bool().unsqueeze(-1), emb, base)
    return emb, base


def integrated_gradients(model: NeuralSTSModel, s1: str, s2: str, steps: int = 32) -> Explanation:
    """Integrated Gradients in word-embedding space (midpoint Riemann sum).

    ``info["delta"]`` is the completeness error ``sum(attr) - (f(x) - f(baseline))``;
    it shrinks as ``steps`` grows.
    """
    net = model.net
    net.eval()
    sa, sb = split_words(s1), split_words(s2)
    alphas = ((torch.arange(steps, dtype=torch.float32) + 0.5) / steps).view(-1, 1, 1).to(model.device)

    def expand(enc: dict[str, torch.Tensor], x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Repeat the encoding for a batch of interpolated embeddings."""
        out = {k: v.expand(x.shape[0], -1) for k, v in enc.items()}
        out["inputs_embeds"] = x
        return out

    with torch.enable_grad():
        if model.kind == "cross_encoder":
            enc, seq, offsets = _encode_pair(model, s1, s2)
            special = torch.tensor([[s is None for s in seq]], device=model.device)
            emb, base = _baseline_embeds(model, enc["input_ids"], special)
            x = (base + alphas * (emb - base)).requires_grad_(True)
            out = net(expand(enc, x)) * MAX_SCORE
            (grad,) = torch.autograd.grad(out.sum(), x)
            tok = ((emb - base) * grad.mean(0, keepdim=True)).sum(-1)[0].detach().cpu().numpy()
            with torch.no_grad():
                ends = net(expand(enc, torch.cat([emb, base]))) * MAX_SCORE
            map_a, map_b = _pair_word_maps(seq, offsets, sa, sb)
            attr_a, attr_b = to_words(tok, map_a, len(sa)), to_words(tok, map_b, len(sb))
        else:
            (ea, oa), (eb, ob) = _encode_single(model, s1), _encode_single(model, s2)
            emb_a, base_a = _baseline_embeds(model, ea["input_ids"], ea["special_tokens_mask"])
            emb_b, base_b = _baseline_embeds(model, eb["input_ids"], eb["special_tokens_mask"])
            xa = (base_a + alphas * (emb_a - base_a)).requires_grad_(True)
            xb = (base_b + alphas * (emb_b - base_b)).requires_grad_(True)
            out = net(expand(ea, xa), expand(eb, xb)) * MAX_SCORE
            ga, gb = torch.autograd.grad(out.sum(), [xa, xb])
            tok_a = ((emb_a - base_a) * ga.mean(0, keepdim=True)).sum(-1)[0].detach().cpu().numpy()
            tok_b = ((emb_b - base_b) * gb.mean(0, keepdim=True)).sum(-1)[0].detach().cpu().numpy()
            with torch.no_grad():
                ends = net(expand(ea, torch.cat([emb_a, base_a])), expand(eb, torch.cat([emb_b, base_b]))) * MAX_SCORE
            attr_a = to_words(tok_a, token_to_word(oa, sa), len(sa))
            attr_b = to_words(tok_b, token_to_word(ob, sb), len(sb))
    f_x, f_base = float(ends[0]), float(ends[1])
    delta = float(attr_a.sum() + attr_b.sum() - (f_x - f_base))
    return Explanation("integrated_gradients", model.name, [w for w, *_ in sa], [w for w, *_ in sb],
                       attr_a, attr_b, f_x, info={"delta": delta, "f_baseline": f_base})


def _rollout(encoder: torch.nn.Module, enc: dict[str, torch.Tensor]) -> np.ndarray:
    """Attention rollout matrix ``(T, T)``: how much each output token draws on each input token."""
    prev = encoder.config._attn_implementation
    encoder.set_attn_implementation("eager")                # sdpa kernels do not return attention maps
    try:
        keys = ("input_ids", "attention_mask", "token_type_ids")
        out = encoder(**{k: v for k, v in enc.items() if k in keys}, output_attentions=True)
    finally:
        encoder.set_attn_implementation(prev)
    roll = None
    for layer in out.attentions:
        a = layer[0].mean(0)                                  # average heads
        a = 0.5 * a + 0.5 * torch.eye(a.shape[0], device=a.device)  # residual connection
        a = a / a.sum(-1, keepdim=True)
        roll = a if roll is None else a @ roll
    return roll.detach().cpu().numpy()


@torch.no_grad()
def attention(model: NeuralSTSModel, s1: str, s2: str) -> Explanation:
    """Attention rollout, read from the token(s) the model's output is computed from.

    Cross-encoder: the first token (the regression head reads it). Bi-encoder:
    the average over the pooled tokens. Alignment model: the average over
    non-special tokens (those that are aligned).
    """
    model.net.eval()
    sa, sb = split_words(s1), split_words(s2)
    if model.kind == "cross_encoder":
        enc, seq, offsets = _encode_pair(model, s1, s2)
        tok = _rollout(model.net.encoder, enc)[0]
        map_a, map_b = _pair_word_maps(seq, offsets, sa, sb)
        attr_a, attr_b = to_words(tok, map_a, len(sa)), to_words(tok, map_b, len(sb))
    else:
        attrs = []
        for text, spans in ((s1, sa), (s2, sb)):
            enc, offsets = _encode_single(model, text)
            roll = _rollout(model.net.encoder, enc)
            if model.kind == "bi_encoder" and model.pooling == "cls":
                rows = np.zeros(roll.shape[0], dtype=bool)
                rows[0] = True
            elif model.kind == "bi_encoder":
                rows = enc["attention_mask"][0].bool().cpu().numpy()
            else:
                rows = ~enc["special_tokens_mask"][0].bool().cpu().numpy()
            tok = roll[rows].mean(0) if rows.any() else roll[0]
            attrs.append(to_words(tok, token_to_word(offsets, spans), len(spans)))
        attr_a, attr_b = attrs
    score = float(model.predict([s1], [s2])[0])
    return Explanation("attention", model.name, [w for w, *_ in sa], [w for w, *_ in sb], attr_a, attr_b, score)


@torch.no_grad()
def alignment(model: NeuralSTSModel, s1: str, s2: str) -> Explanation:
    """M3's exact explanation: each word's signed share of the score (see module docstring)."""
    if model.kind != "alignment":
        raise ValueError("the 'alignment' explanation exists only for the alignment model (M3)")
    net = model.net
    net.eval()
    sa, sb = split_words(s1), split_words(s2)
    (ea, oa), (eb, ob) = _encode_single(model, s1), _encode_single(model, s2)
    c = net.components(ea, eb)
    sim = float(c["sim"][0])
    slope = MAX_SCORE * float(net.alpha) * sim * (1 - sim) if net.calibrate else MAX_SCORE
    tok_a = (0.5 * c["weight_a"][0] * (c["match_a"][0] - c["precision"][0])).cpu().numpy() * slope
    tok_b = (0.5 * c["weight_b"][0] * (c["match_b"][0] - c["recall"][0])).cpu().numpy() * slope
    return Explanation("alignment", model.name, [w for w, *_ in sa], [w for w, *_ in sb],
                       to_words(tok_a, token_to_word(oa, sa), len(sa)),
                       to_words(tok_b, token_to_word(ob, sb), len(sb)), sim * MAX_SCORE,
                       info={"precision": float(c["precision"][0]), "recall": float(c["recall"][0])})


METHODS: dict[str, Callable[..., Explanation]] = {
    "occlusion": occlusion, "lime": lime, "integrated_gradients": integrated_gradients,
    "attention": attention, "alignment": alignment,
}


def explain_pair(model: Any, s1: str, s2: str, method: str, **kwargs: Any) -> Explanation:
    """Run one method on one pair and record its wall-clock time."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, choose from {sorted(METHODS)}")
    t = time.perf_counter()
    exp = METHODS[method](model, s1, s2, **kwargs)
    exp.seconds = time.perf_counter() - t
    return exp


# ---------------------------------------------------------------- agreement
def agreement(x: Explanation, y: Explanation) -> float:
    """Spearman correlation between two explanations of the same pair.

    If either method is unsigned (attention), signed scores are compared by
    magnitude. NaN when there are fewer than 3 words or a constant explanation.
    """
    a, b = x.attr, y.attr
    if not (SIGNED[x.method] and SIGNED[y.method]):
        a, b = np.abs(a), np.abs(b)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def top_word_agreement(x: Explanation, y: Explanation) -> float:
    """1 if both explanations name the same word as the one lowering similarity the most."""
    return float(np.argmin(x.attr) == np.argmin(y.attr))


def mean_ci(values: list[float], n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI, ignoring NaN."""
    v = np.asarray([x for x in values if np.isfinite(x)])
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    boots = v[np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))].mean(1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(v.mean()), float(lo), float(hi)


# ---------------------------------------------------------------- experiment
def run(config_path: str) -> Path:
    """Explain a sample of test pairs with every model x method; write tables and figures."""
    from src.preprocessing import load_processed

    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    out_dir = resolve(cfg["paths"]["results_dir"]) / cfg.get("output", "explanations")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = cfg["sample"]
    df = load_processed(sample["dataset"], sample["split"], resolve(cfg["paths"]["processed_dir"]))
    df = df.sample(n=min(sample["n_pairs"], len(df)), random_state=cfg["seed"]).reset_index(drop=True)
    method_kwargs = cfg.get("method_params", {})

    records: list[dict[str, Any]] = []
    for spec in cfg["models"]:
        model = NeuralSTSModel.load(resolve(spec["checkpoint"]))
        model.name = spec["name"]
        methods = [m for m in cfg["methods"] if m != "alignment" or model.kind == "alignment"]
        print(f"== {spec['name']}: {len(df)} pairs x {methods}", flush=True)
        for i, row in df.iterrows():
            for m in methods:
                exp = explain_pair(model, row.s1, row.s2, m, **method_kwargs.get(m, {}))
                rec = exp.to_record()
                rec.update(pair_id=row.pair_id, gold=float(row.score))
                records.append(rec)
            if (i + 1) % 20 == 0:
                print(f"   {i + 1}/{len(df)}", flush=True)
        for ex in cfg.get("examples", []):
            for m in methods:
                rec = explain_pair(model, ex["s1"], ex["s2"], m, **method_kwargs.get(m, {})).to_record()
                rec.update(pair_id=f"example:{ex['name']}", gold=ex.get("gold"))
                records.append(rec)
            if model.kind == "alignment":
                from src.explain_plots import plot_alignment_matrix
                plot_alignment_matrix(model.explain(ex["s1"], ex["s2"]), f"{spec['name']}: {ex['name']}",
                                      resolve(cfg["paths"]["results_dir"]) / "figures" / f"m3_matrix_{ex['name']}.png")

    with open(out_dir / "attributions.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    report = agreement_report(records, cfg)
    (out_dir / "agreement.md").write_text(report)
    print(report)
    from src.explain_plots import plot_examples
    plot_examples(records, cfg, resolve(cfg["paths"]["results_dir"]) / "figures")
    print(f"Results written to {out_dir.relative_to(resolve('.'))}/")
    return out_dir


def _from_record(r: dict[str, Any]) -> Explanation:
    return Explanation(r["method"], r["model"], r["words_a"], r["words_b"], np.array(r["attr_a"]),
                       np.array(r["attr_b"]), r["score"], r["seconds"], r.get("info", {}))


def agreement_report(records: list[dict[str, Any]], cfg: dict[str, Any]) -> str:
    """Markdown tables: agreement with M3's exact explanation, method x method agreement, cost."""
    n_boot = cfg.get("evaluation", {}).get("n_bootstrap", 1000)
    by_key: dict[tuple[str, str], dict[str, Explanation]] = {}
    for r in records:
        if str(r["pair_id"]).startswith("example:"):
            continue
        by_key.setdefault((r["model"], r["pair_id"]), {})[r["method"]] = _from_record(r)
    models = list(dict.fromkeys(m for m, _ in by_key))
    post_hoc = [m for m in cfg["methods"] if m != "alignment"]
    lines: list[str] = []

    m3 = [m for m in models if any("alignment" in v for (mm, _), v in by_key.items() if mm == m)]
    if m3:
        lines += ["## Post-hoc methods vs M3's exact explanation", "",
                  "Each post-hoc method is applied to the alignment model, whose true word contributions are "
                  "known. Spearman correlation per pair (mean [95% bootstrap CI]); *top word* = both name "
                  "the same word as the one lowering similarity the most.", "",
                  "| Model | Method | Spearman with truth | Top word agrees | n pairs |", "|---|---|---|---|---|"]
        for m in m3:
            groups = [v for (mm, _), v in by_key.items() if mm == m]
            for meth in post_hoc:
                rho = [agreement(g[meth], g["alignment"]) for g in groups]
                top = [top_word_agreement(g[meth], g["alignment"]) for g in groups if SIGNED[meth]]
                mu, lo, hi = mean_ci(rho, n_boot)
                top_s = f"{np.mean(top):.2f}" if top else "n/a (unsigned)"
                lines.append(f"| {m} | {meth} | {mu:.3f} [{lo:.3f}, {hi:.3f}] | {top_s} | "
                             f"{sum(np.isfinite(rho))} |")
        lines.append("")

    lines += ["## Agreement between methods (mean Spearman over pairs)", ""]
    for m in models:
        groups = [v for (mm, _), v in by_key.items() if mm == m]
        meths = [x for x in cfg["methods"] if x in groups[0]]
        lines += [f"**{m}**", "", "| | " + " | ".join(meths) + " |", "|---" * (len(meths) + 1) + "|"]
        for a in meths:
            cells = []
            for b in meths:
                cells.append("1" if a == b else f"{np.nanmean([agreement(g[a], g[b]) for g in groups]):.2f}")
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Cost and sanity checks", "",
              "| Model | Method | ms / pair | Check |", "|---|---|---|---|"]
    for m in models:
        groups = [v for (mm, _), v in by_key.items() if mm == m]
        for meth in [x for x in cfg["methods"] if x in groups[0]]:
            ms = 1000 * np.mean([g[meth].seconds for g in groups])
            check = ""
            if meth == "integrated_gradients":
                d = [abs(g[meth].info["delta"]) for g in groups]
                check = f"completeness error mean {np.mean(d):.3f}, max {np.max(d):.3f} (score points)"
            elif meth == "lime":
                check = f"local fit R² mean {np.mean([g[meth].info['r2'] for g in groups]):.2f}"
            lines.append(f"| {m} | {meth} | {ms:.0f} | {check} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Explain STS predictions with several methods.")
    parser.add_argument("--config", required=True, help="e.g. configs/explain.yaml")
    args = parser.parse_args(argv)
    run(args.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
