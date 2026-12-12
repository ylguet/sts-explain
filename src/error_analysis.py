"""Error analysis of the final models on STS-B test (day 7).

An *error* is a pair whose prediction is more than ``evaluation.error_threshold``
(1.0) away from the gold score. Predictions are averaged over the three seeds,
so a pair counts as an error only when the model is wrong on average, not
because one seed was unlucky.

Every pair, wrong or right, gets rule-based phenomenon tags (a pair can have
several). Comparing how often a tag appears among errors with how often it
appears overall shows which phenomena actually cause errors:

- ``negation``      a negation word in one sentence only
- ``numbers``       the sentences contain different numbers
- ``word_order``    same content words, different order (who did what to whom)
- ``one_word_swap`` exactly one content word differs on each side
- ``entity``        different proper names (capitalised words not at the start)
- ``length``        one sentence has at least twice the content words of the other
- ``lexical_trap``  high word overlap (Jaccard >= 0.5) but rated too *high*
- ``paraphrase``    low word overlap (Jaccard < 0.25) but rated too *low*
- ``other``         none of the above (errors only)

The tags are defined from the text alone, except ``lexical_trap`` and
``paraphrase``, which also use the direction of the error, so they are only
given to errors.

M3's exact explanation (``src.explain.alignment``) is then computed for every
test pair to ask *why* M3 is wrong: when the sentences differ by some words,
did M3 notice them (negative contribution) and how much did they cost?

Finally, the largest errors are labelled by hand in ``configs/error_labels.yaml``
(including causes rules cannot see: world knowledge, partial information,
questionable gold scores).

Usage::

    python -m src.error_analysis --config configs/error_analysis.yaml
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models.utils import load_config, resolve, set_seed
from src.explain import WORD_RE

NEGATION = {"not", "no", "never", "nobody", "nothing", "none", "neither", "nor", "without",
            "cannot", "nowhere", "n't"}
NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "twenty", "thirty", "forty", "fifty", "hundred", "thousand",
                "million", "billion", "dozen", "half", "single", "couple", "both"}
STOP = {
    "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "am", "has", "have", "had", "do", "does", "did",
    "this", "that", "these", "those", "it", "its", "he", "she", "they", "them", "his", "her", "their",
    "i", "you", "we", "my", "your", "our", "as", "into", "onto", "up", "down", "out", "over", "s", "'s",
    "there", "here", "who", "which", "what", "while", "will", "would", "can", "could", "should", "so",
    "than", "then", "also", "just", "very", "some", "any", "all", "about", "after", "before", "said",
}
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
TAGS = ("negation", "numbers", "word_order", "one_word_swap", "entity", "length", "lexical_trap", "paraphrase")
TAG_LABELS = {
    "negation": "Negation in one sentence", "numbers": "Different numbers", "word_order": "Same words, other order",
    "one_word_swap": "One-word substitution", "entity": "Different proper names", "length": "Length mismatch (×2)",
    "lexical_trap": "Lexical trap (overlap high, over-rated)", "paraphrase": "Paraphrase (overlap low, under-rated)",
    "other": "None of the above",
}
MODEL_LABELS = {"glove_sif": "GloVe SIF", "bi_minilm": "Bi-encoder", "cross_distilroberta": "Cross-encoder",
                "m3_minilm": "M3 alignment"}


# ---------------------------------------------------------------- text features
def stem(word: str) -> str:
    """Very light suffix stripping, enough to match 'dogs'/'dog' and 'playing'/'plays'."""
    w = word.lower()
    for suf, min_len in (("ing", 5), ("ed", 4), ("es", 4), ("s", 3)):
        if w.endswith(suf) and len(w) > min_len and not w.endswith("ss"):
            return w[: -len(suf)]
    return w


def words(text: str) -> list[str]:
    """Word and punctuation tokens of a sentence."""
    return WORD_RE.findall(text)


def content_words(text: str) -> list[str]:
    """Stemmed content words in order (no punctuation, stop words, numbers or negation)."""
    out = []
    for w in words(text):
        lw = w.lower()
        if not w[0].isalnum() or lw in STOP or lw in NEGATION or lw.endswith("n't") or lw in NUMBER_WORDS:
            continue
        if NUMBER_RE.fullmatch(w):
            continue
        out.append(stem(w))
    return out


def has_negation(text: str) -> bool:
    """True if the sentence contains a negation word or an n't contraction."""
    return any(w.lower() in NEGATION or w.lower().endswith("n't") for w in words(text))


def numbers(text: str) -> set[str]:
    """Numbers in a sentence, as digits or number words."""
    found = {n.replace(",", "") for n in NUMBER_RE.findall(text)}
    found |= {w.lower() for w in words(text) if w.lower() in NUMBER_WORDS - {"both", "single", "couple", "half"}}
    return found


def proper_names(text: str) -> set[str]:
    """Capitalised words that are not sentence-initial.

    Title-case headlines ("Supreme Court to Hear Voting Rights Act Case") capitalise
    almost every long word, so names cannot be told apart there: such sentences
    (at least 5 words of 4+ letters, over 60% of them capitalised) return no names.
    Shorter sentences such as "Obama met Merkel in Berlin." are kept.
    """
    ws = words(text)
    long_words = [w for w in ws if w.isalpha() and len(w) > 3]
    if len(long_words) >= 5 and sum(w[0].isupper() for w in long_words) / len(long_words) > 0.6:
        return set()
    return {w.lower() for i, w in enumerate(ws)
            if i > 0 and w[0].isupper() and w.isalpha() and ws[i - 1] not in {".", "!", "?", ":", '"'}}


def jaccard(a: list[str], b: list[str]) -> float:
    """Jaccard overlap of two token lists (1.0 when both are empty)."""
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def pair_features(s1: str, s2: str) -> dict[str, Any]:
    """Text-only features and tags of one pair."""
    ca, cb = content_words(s1), content_words(s2)
    only_a, only_b = set(ca) - set(cb), set(cb) - set(ca)
    na, nb = numbers(s1), numbers(s2)
    ea, eb = proper_names(s1), proper_names(s2)
    short, long_ = sorted((len(ca), len(cb)))
    return {
        "overlap": jaccard(ca, cb),
        "n_content": len(ca) + len(cb),
        "only_a": sorted(only_a), "only_b": sorted(only_b),
        "negation": has_negation(s1) != has_negation(s2),
        "numbers": bool(na or nb) and na != nb,
        "word_order": len(ca) >= 2 and Counter(ca) == Counter(cb) and ca != cb,
        "one_word_swap": len(only_a) == 1 and len(only_b) == 1,
        "entity": bool(ea ^ eb) and bool(ea or eb),
        "length": short > 0 and long_ >= 2 * short and long_ - short >= 3,
    }


def tag_pairs(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Add features, signed error, error flag and the two direction-based tags."""
    feats = pd.DataFrame([pair_features(a, b) for a, b in zip(df.s1, df.s2)], index=df.index)
    out = pd.concat([df, feats], axis=1)
    out["err"] = out.pred - out.score
    out["error"] = out.err.abs() > threshold
    out["lexical_trap"] = out.error & (out.err > 0) & (out.overlap >= 0.5)
    out["paraphrase"] = out.error & (out.err < 0) & (out.overlap < 0.25)
    out["other"] = out.error & ~out[list(TAGS)].any(axis=1)
    return out


# ---------------------------------------------------------------- predictions
def load_predictions(sources: dict[str, str], dataset: str, split: str) -> pd.DataFrame:
    """One row per pair: text, gold and the seed-averaged prediction of every model."""
    merged: pd.DataFrame | None = None
    for name, pred_dir in sources.items():
        files = sorted(resolve(pred_dir).glob(f"{name}.parquet")) + sorted(resolve(pred_dir).glob(f"{name}-s*.parquet"))
        if not files:
            raise FileNotFoundError(f"no predictions for {name} in {pred_dir}")
        frames = [pd.read_parquet(f) for f in files]
        frames = [f[(f.dataset == dataset) & (f.split == split)].set_index("pair_id") for f in frames]
        pred = pd.concat([f.pred for f in frames], axis=1).mean(axis=1).rename(name)
        if merged is None:
            merged = frames[0][["s1", "s2", "score", "genre"]].join(pred)
        else:
            merged = merged.join(pred)
    assert merged is not None
    return merged.reset_index()


# ---------------------------------------------------------------- M3 explanations
def explanation_diagnostics(model: Any, df: pd.DataFrame) -> pd.DataFrame:
    """For each pair, how M3's exact explanation treats the words the sentences do not share.

    - ``diff_noticed``: share of non-shared content words with a negative contribution
    - ``diff_cost``: their summed contribution (score points, negative = lowers the score)
    - ``neg_contrib``: contribution of the negation word(s) when only one sentence has one
    - ``top_neg_word``: the word M3 holds most responsible for lowering the score
    """
    from src.explain import alignment

    rows = []
    for _, r in df.iterrows():
        e = alignment(model, r.s1, r.s2)
        only = {"a": set(r.only_a), "b": set(r.only_b)}
        diff_vals, neg_vals = [], []
        for side, ws, vals in (("a", e.words_a, e.attr_a), ("b", e.words_b, e.attr_b)):
            for w, v in zip(ws, vals):
                if stem(w) in only[side] and w.lower() not in STOP:
                    diff_vals.append(v)
                if w.lower() in NEGATION or w.lower().endswith("n't"):
                    neg_vals.append(v)
        all_words = e.words_a + e.words_b
        all_vals = np.concatenate([e.attr_a, e.attr_b])
        rows.append({
            "pair_id": r.pair_id, "m3_s42": e.score,
            "diff_noticed": float(np.mean(np.array(diff_vals) < 0)) if diff_vals else np.nan,
            "diff_cost": float(np.sum(diff_vals)) if diff_vals else np.nan,
            "neg_contrib": float(np.sum(neg_vals)) if (neg_vals and r.negation) else np.nan,
            "top_neg_word": all_words[int(np.argmin(all_vals))] if len(all_vals) else "",
            "max_abs_attr": float(np.max(np.abs(all_vals))) if len(all_vals) else 0.0,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tables
def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def category_table(tagged: dict[str, pd.DataFrame], focus: str) -> str:
    """Per tag: number of pairs, share of the focus model's errors, error rate of every model."""
    f = tagged[focus]
    n_err = int(f.error.sum())
    models = list(tagged)
    head = ("| Phenomenon | Pairs | Share of M3 errors | "
            + " | ".join(f"Error rate {MODEL_LABELS.get(m, m)}" for m in models) + " |")
    lines = [head, "|" + "---|" * (3 + len(models))]
    base = " | ".join(_pct(tagged[m].error.mean()) for m in models)
    lines.append(f"| *All test pairs* | {len(f)} | 100% ({n_err}) | {base} |")
    for t in ("negation", "numbers", "word_order", "one_word_swap", "entity", "length"):
        mask = f[t]
        rates = " | ".join(_pct(tagged[m].error[mask].mean()) if mask.any() else "–" for m in models)
        lines.append(f"| {TAG_LABELS[t]} | {int(mask.sum())} | {_pct((f.error & mask).sum() / n_err)} | {rates} |")
    for t in ("lexical_trap", "paraphrase", "other"):
        counts = " | ".join(f"{_pct(tagged[m][t].sum() / max(1, tagged[m].error.sum()))} of errors" for m in models)
        lines.append(f"| {TAG_LABELS[t]} | – | {_pct(f[t].sum() / n_err)} | {counts} |")
    return "\n".join(lines)


def direction_table(tagged: dict[str, pd.DataFrame]) -> str:
    """Markdown table: errors per model, split into over- and under-ratings."""
    lines = ["| Model | Errors | Over-rated | Under-rated | Mean signed error on errors |", "|---|---|---|---|---|"]
    for m, t in tagged.items():
        e = t[t.error]
        lines.append(f"| {MODEL_LABELS.get(m, m)} | {len(e)} ({_pct(len(e) / len(t))}) | {int((e.err > 0).sum())} | "
                     f"{int((e.err < 0).sum())} | {e.err.mean():+.2f} |")
    return "\n".join(lines)


def gold_bin_table(tagged: dict[str, pd.DataFrame]) -> str:
    """Mean prediction and error rate per gold-score bin: where on the scale do errors happen?"""
    bins = [0, 1, 2, 3, 4, 5.01]
    names = ["0–1", "1–2", "2–3", "3–4", "4–5"]
    first = next(iter(tagged.values()))
    cut = pd.cut(first.score, bins, right=False, labels=names)
    lines = ["| Gold | Pairs | " + " | ".join(f"{MODEL_LABELS.get(m, m)}: mean pred / error rate" for m in tagged) + " |",
             "|---" * (2 + len(tagged)) + "|"]
    for b in names:
        mask = cut == b
        cells = " | ".join(f"{t.pred[mask].mean():.2f} / {_pct(t.error[mask].mean())}" for t in tagged.values())
        lines.append(f"| {b} | {int(mask.sum())} | {cells} |")
    return "\n".join(lines)


def genre_table(tagged: dict[str, pd.DataFrame]) -> str:
    """Markdown table: error rate per STS-B genre and model."""
    genres = sorted(next(iter(tagged.values())).genre.unique())
    lines = ["| Model | " + " | ".join(genres) + " |", "|---" * (len(genres) + 1) + "|"]
    for m, t in tagged.items():
        lines.append(f"| {MODEL_LABELS.get(m, m)} | "
                     + " | ".join(_pct(t[t.genre == g].error.mean()) for g in genres) + " |")
    return "\n".join(lines)


def overlap_table(tagged: dict[str, pd.DataFrame], neural: list[str]) -> str:
    """How many errors are shared by all neural models vs specific to one."""
    errs = {m: set(tagged[m].pair_id[tagged[m].error]) for m in neural}
    shared = set.intersection(*errs.values())
    lines = ["| Errors made by | Pairs |", "|---|---|", f"| all {len(neural)} neural models | {len(shared)} |"]
    for m in neural:
        others = set.union(*(errs[o] for o in neural if o != m))
        lines.append(f"| {MODEL_LABELS.get(m, m)} only | {len(errs[m] - others)} |")
    return "\n".join(lines), shared


def explanation_table(d: pd.DataFrame) -> str:
    """M3 explanation diagnostics, split by error type."""
    groups = {
        "Correct (\\|error\\| ≤ 1)": ~d.error,
        "Over-rated errors": d.error & (d.err > 0),
        "Under-rated errors": d.error & (d.err < 0),
    }
    lines = ["| Pairs | n | Different words noticed | Cost of different words | Gold − pred |",
             "|---|---|---|---|---|"]
    for name, mask in groups.items():
        g = d[mask]
        lines.append(f"| {name} | {len(g)} | {_pct(g.diff_noticed.mean())} | {g.diff_cost.mean():+.2f} | "
                     f"{(g.score - g.pred).mean():+.2f} |")
    neg = d[d.negation]
    lines += ["", "| Negation pairs | n | Mean contribution of the negation word | Mean gold | Mean M3 |",
              "|---|---|---|---|---|"]
    for name, mask in (("errors", neg.error), ("correct", ~neg.error)):
        g = neg[mask]
        lines.append(f"| {name} | {len(g)} | {g.neg_contrib.mean():+.2f} | {g.score.mean():.2f} | {g.pred.mean():.2f} |")
    return "\n".join(lines)


def rule_check(labels: list[dict[str, Any]], d: pd.DataFrame) -> str:
    """Agreement of two rule tags with the hand labels on the hand-labelled pairs."""
    known = d.set_index("pair_id").loc[[i["pair_id"] for i in labels]]
    hand = {i["pair_id"]: i["labels"] for i in labels}
    lines = ["| Rule tag vs hand label | Rule fires | Hand label | Both |", "|---|---|---|---|"]
    for tag, lab in (("negation", "negation / polarity"), ("numbers", "numbers")):
        rule = set(known.index[known[tag]])
        man = {p for p, ls in hand.items() if lab in ls}
        lines.append(f"| {tag} / {lab} | {len(rule)} | {len(man)} | {len(rule & man)} |")
    return "\n".join(lines)


def manual_table(labels: list[dict[str, Any]], d: pd.DataFrame) -> str:
    """Markdown table: counts and mean signed error of the hand-labelled causes."""
    counts = Counter(lab for item in labels for lab in item["labels"])
    n = len(labels)
    known = d.set_index("pair_id")
    lines = [f"Hand-labelled: the {n} largest M3 errors (a pair can have several labels).", "",
             "| Cause | Pairs | Share | Mean signed error |", "|---|---|---|---|"]
    for lab, c in counts.most_common():
        ids = [i["pair_id"] for i in labels if lab in i["labels"] and i["pair_id"] in known.index]
        lines.append(f"| {lab} | {c} | {_pct(c / n)} | {known.loc[ids].err.mean():+.2f} |")
    return "\n".join(lines)


def worst_examples(d: pd.DataFrame, n: int, labels: dict[str, list[str]]) -> str:
    """Markdown table of the n largest errors with tags, hand labels and M3's most negative word."""
    lines = ["| Gold | M3 | S1 | S2 | Rule tags | Hand label | M3's most negative word |", "|---|---|---|---|---|---|---|"]
    for _, r in d[d.error].reindex(d[d.error].err.abs().sort_values(ascending=False).index).head(n).iterrows():
        tags = ", ".join(t for t in (*TAGS, "other") if r[t])
        esc = lambda s: s.replace("|", "\\|")
        lines.append(f"| {r.score:.1f} | {r.pred:.2f} | {esc(r.s1)} | {esc(r.s2)} | {tags} | "
                     f"{', '.join(labels.get(r.pair_id, []))} | {r.top_neg_word} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- figures
def plot_categories(tagged: dict[str, pd.DataFrame], path: Path) -> Path:
    """Bar chart of the error rate per phenomenon and model; returns the saved path."""
    import matplotlib.pyplot as plt

    tags = ["negation", "numbers", "word_order", "one_word_swap", "entity", "length"]
    f = next(iter(tagged.values()))
    tags = [t for t in tags if f[t].sum() >= 10]   # too few pairs give meaningless rates
    models = list(tagged)
    x = np.arange(len(tags) + 1)
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, m in enumerate(models):
        t = tagged[m]
        rates = [t.error.mean()] + [t.error[t[tag]].mean() for tag in tags]
        ax.bar(x + (i - (len(models) - 1) / 2) * w, rates, w, label=MODEL_LABELS.get(m, m))
    import textwrap
    ax.set_xticks(x, ["All pairs"] + [textwrap.fill(TAG_LABELS[t], 16) + f"\n(n={int(f[t].sum())})" for t in tags],
                  fontsize=8)
    ax.set_ylabel("Error rate (|pred − gold| > 1)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("STS-B test: error rate by phenomenon (seed-averaged predictions)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_overlap_error(d: pd.DataFrame, path: Path) -> Path:
    """Error rate and signed error as a function of word overlap; returns the saved path."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.scatter(d.overlap, d.err, s=6, alpha=0.35, c=np.where(d.error, "#c0392b", "#7f8c8d"), linewidths=0)
    bins = pd.cut(d.overlap, [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    means = d.groupby(bins, observed=True).err.mean()
    ax.plot([iv.mid for iv in means.index], means.values, "k-o", ms=4, label="mean signed error")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Content-word overlap (Jaccard)")
    ax.set_ylabel("M3 prediction − gold")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("M3 over-rates at every overlap level except near-identical pairs", fontsize=10, loc="left")
    ax = axes[1]
    ax.scatter(d.score, d.pred, s=6, alpha=0.35, c=np.where(d.error, "#c0392b", "#7f8c8d"), linewidths=0)
    ax.plot([0, 5], [0, 5], "k-", lw=0.6)
    ax.fill_between([0, 5], [-1, 4], [1, 6], color="k", alpha=0.06)
    ax.set_xlim(-0.1, 5.1)
    ax.set_ylim(-0.1, 5.1)
    ax.set_xlabel("Gold score")
    ax.set_ylabel("M3 prediction (mean of 3 seeds)")
    ax.set_title("Errors (red) lie outside the ±1 band", fontsize=10, loc="left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def case_studies(d: pd.DataFrame, tags: list[str]) -> list[dict[str, Any]]:
    """The largest M3 error of each requested tag (one pair per tag, no repeats)."""
    cases, used = [], set()
    for t in tags:
        cand = d[d.error & d[t] & ~d.pair_id.isin(used)]
        if cand.empty:
            continue
        r = cand.loc[cand.err.abs().idxmax()]
        used.add(r.pair_id)
        cases.append({"name": f"error_{t}", "s1": r.s1, "s2": r.s2, "gold": round(float(r.score), 2),
                      "pair_id": r.pair_id})
    return cases


# ---------------------------------------------------------------- main
def run(config_path: str) -> Path:
    """Run the whole error analysis from a config and write tables, CSV and figures."""
    from models.advanced import NeuralSTSModel
    from src.explain import explain_pair
    from src.explain_plots import plot_alignment_matrix, plot_examples

    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    threshold = float(cfg["evaluation"]["error_threshold"])
    results = resolve(cfg["paths"]["results_dir"])
    out_dir = results / cfg.get("output", "error_analysis")
    fig_dir = results / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    focus = cfg["focus"]

    preds = load_predictions(cfg["models"], cfg["dataset"], cfg["split"])
    tagged = {m: tag_pairs(preds.assign(pred=preds[m]), threshold) for m in cfg["models"]}
    print(f"{len(preds)} pairs; errors: " + ", ".join(f"{m} {int(t.error.sum())}" for m, t in tagged.items()),
          flush=True)

    spec = cfg["explain_model"]
    model = NeuralSTSModel.load(resolve(spec["checkpoint"]))
    model.name = spec["name"]
    diag = explanation_diagnostics(model, tagged[focus])
    d = tagged[focus].merge(diag, on="pair_id")

    labels_cfg = load_config(cfg["labels"]) if cfg.get("labels") and resolve(cfg["labels"]).exists() else {}
    manual = labels_cfg.get("errors", [])
    manual_by_id = {i["pair_id"]: i["labels"] for i in manual}

    neural = [m for m in cfg["models"] if m != "glove_sif"]
    ov_md, shared = overlap_table(tagged, neural)
    keep = ["pair_id", "genre", "s1", "s2", "score", *cfg["models"], "err", "overlap", *TAGS, "other",
            "diff_noticed", "diff_cost", "neg_contrib", "top_neg_word"]
    errors = d.loc[d.error, keep].copy()   # model columns come from ``preds`` (focus column == pred)
    errors["all_neural_wrong"] = errors.pair_id.isin(shared)
    errors["hand_labels"] = errors.pair_id.map(lambda i: ";".join(manual_by_id.get(i, [])))
    errors = errors.reindex(errors.err.abs().sort_values(ascending=False).index)
    errors.to_csv(out_dir / "errors.csv", index=False, float_format="%.3f")

    plot_categories(tagged, fig_dir / "error_categories.png")
    plot_overlap_error(d, fig_dir / "error_overlap.png")

    cases = case_studies(d, cfg.get("case_tags", []))
    records = []
    for c in cases:
        for m in cfg.get("case_models", []):
            other = NeuralSTSModel.load(resolve(m["checkpoint"]))
            other.name = m["name"]
            rec = explain_pair(other, c["s1"], c["s2"], m["method"]).to_record()
            rec.update(pair_id=f"example:{c['name']}")
            records.append(rec)
        plot_alignment_matrix(model.explain(c["s1"], c["s2"]), f"{spec['name']}: {c['name']} (gold {c['gold']})",
                              fig_dir / f"m3_matrix_{c['name']}.png")
    plot_examples(records, {"examples": cases}, fig_dir)

    md = [
        "# Error analysis (STS-B test)", "",
        f"Error = |prediction − gold| > {threshold:g}, predictions averaged over seeds. "
        f"Explanations from the `{spec['name']}` seed-42 checkpoint "
        f"(its scores correlate at r = {np.corrcoef(d.m3_s42, d.pred)[0, 1]:.4f} with the 3-seed mean; "
        f"{int((d.error & ((d.m3_s42 - d.score).abs() > threshold)).sum())} of the {int(d.error.sum())} errors are "
        f"also errors of that checkpoint alone).", "",
        "## How many errors, and in which direction", "", direction_table(tagged), "",
        "## By gold score", "", gold_bin_table(tagged), "",
        "## By genre (error rate)", "", genre_table(tagged), "",
        "## Shared and model-specific errors", "", ov_md, "",
        "## By phenomenon (rule-based tags)", "",
        "Error rate = share of the pairs with the tag that the model gets wrong; compare with the first row.", "",
        category_table(tagged, focus), "",
        "## What M3's explanations say about its errors", "",
        "*Different words* = content words of one sentence that are not in the other. *Noticed* = share of "
        "them with a negative contribution in M3's exact explanation; *cost* = their summed contribution "
        "in score points.", "",
        explanation_table(d), "",
    ]
    if manual:
        md += ["## Hand-labelled causes", "", manual_table(manual, d), "",
               "How well do the text rules match the hand labels on these pairs?", "", rule_check(manual, d), ""]
    md += ["## The 30 largest M3 errors", "", worst_examples(d, 30, manual_by_id), ""]
    (out_dir / "error_analysis.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"Results written to {out_dir.relative_to(resolve('.'))}/")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/error_analysis.yaml")
    run(p.parse_args(argv).config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
