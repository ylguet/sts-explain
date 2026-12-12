"""Build report tables from saved results (no training).

Usage:
    python -m src.report tuning  results/neural results/tune_bi_m3 results/tune_cross
    python -m src.report seeds   results/final results/final_cross
    python -m src.report significance results/baseline results/final results/final_cross

``tuning``       -> ``results/tuning.md``: dev scores and best epoch of every configuration
                    (model selection uses the dev set only).
``seeds``        -> ``results/seeds.md``: mean ± standard deviation over random seeds.
``significance`` -> ``results/significance.md``: paired bootstrap tests on STS-B test
                    between every pair of models (seed 42 for multi-seed models).
``robustness``   -> ``results/robustness.md`` and ``results/figures/paws_scores.png``:
                    results by STS-B genre, SICK entailment label and PAWS label
                    (mean over seeds), e.g.
                    python -m src.report robustness results/baseline results/final results/final_cross
``final-significance`` -> ``results/significance_final.md``: paired bootstrap tests between
                    the final models on STS-B, SICK (Pearson) and PAWS (ROC-AUC), seed 42,
                    Holm-corrected over all comparisons, e.g.
                    python -m src.report final-significance results/baseline results/final results/final_cross
``ablation``     -> ``results/ablation.md``: each ablated model against the full model
                    it changes (seed 42), e.g.
                    python -m src.report ablation results/ablation_a results/ablation_b
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from models.utils import resolve

SEED_RE = re.compile(r"^(?P<base>.+)-s(?P<seed>\d+)$")


def _load(run_dir: Path) -> tuple[dict, dict]:
    metrics = json.loads((run_dir / "metrics.json").read_text())
    hist_path = run_dir / "history.json"
    history = json.loads(hist_path.read_text()) if hist_path.exists() else {}
    return metrics, history


def tuning_table(run_dirs: list[str]) -> str:
    """One row per configuration: dev Pearson / Spearman (with CI) and best epoch."""
    rows = []
    for rd in run_dirs:
        metrics, history = _load(resolve(rd))
        for name, res in metrics.items():
            dev = res.get("stsb/validation")
            if dev is None:
                continue
            hist = history.get(name, [])
            best = max(hist, key=lambda h: h["dev_spearman"]) if hist else None
            rows.append((name, Path(rd).name, dev["pearson"], dev["spearman"],
                         best["epoch"] if best else "-", len(hist) or "-"))
    rows.sort(key=lambda r: (r[0].split("_lr")[0], -r[3]["value"]))
    lines = ["| Configuration | Run | Dev Pearson [95% CI] | Dev Spearman | Best epoch / trained |",
             "|---|---|---|---|---|"]
    for name, run, p, s, best, n in rows:
        lines.append(f"| {name} | {run} | {p['value']:.4f} [{p['ci_low']:.3f}, {p['ci_high']:.3f}] | "
                     f"{s['value']:.4f} | {best} / {n} |")
    lines.append("\nSelection criterion: dev Spearman (official STS metric). The test set is not used. "
                 "Rows without an `_lr` suffix are the day-2 runs (lr 2e-5, 4 epochs).")
    return "\n".join(lines) + "\n"


def seed_table(run_dirs: list[str]) -> str:
    """Mean ± std over seeds of the main metric on every evaluation set."""
    metrics: dict = {}
    for rd in run_dirs:
        metrics.update(_load(resolve(rd))[0])
    groups: dict[str, list[dict]] = defaultdict(list)
    for name, res in metrics.items():
        m = SEED_RE.match(name)
        groups[m.group("base") if m else name].append(res)
    keys = [k for k in next(iter(metrics.values())) if "/" in k]
    head = " | ".join(f"{k} ({'AUC' if k.startswith('paws') else 'Pearson'})" for k in keys)
    lines = [f"| Model | seeds | {head} |", "|---|---|" + "---|" * len(keys)]
    for base, runs in groups.items():
        cells = []
        for k in keys:
            metric = "roc_auc" if k.startswith("paws") else "pearson"
            vals = np.array([r[k][metric]["value"] for r in runs])
            cells.append(f"{vals.mean():.4f} ± {vals.std(ddof=1) if len(vals) > 1 else 0:.4f}")
        lines.append(f"| {base} | {len(runs)} | " + " | ".join(cells) + " |")
    lines.append("\nMean ± sample standard deviation over random seeds (initialisation of new layers "
                 "and data order).")
    return "\n".join(lines) + "\n"


def significance_across_runs(run_dirs: list[str], seed: int = 42, n_boot: int = 1000) -> str:
    """Paired bootstrap tests on STS-B test between models saved in several runs."""
    import pandas as pd

    from src.training import significance_table

    preds: dict[str, np.ndarray] = {}
    gold = None
    for rd in run_dirs:
        for f in sorted((resolve(rd) / "predictions").glob("*.parquet")):
            m = SEED_RE.match(f.stem)
            if m and int(m.group("seed")) != seed:
                continue
            df = pd.read_parquet(f)
            df = df[(df["dataset"] == "stsb") & (df["split"] == "test")]
            name = m.group("base") if m else f.stem
            preds[name] = df["pred"].to_numpy()
            gold = df["score"].to_numpy() if gold is None else gold
    header = f"Paired bootstrap ({n_boot} resamples) on STS-B test, Pearson; multi-seed models: seed {seed}.\n\n"
    return header + significance_table(gold, preds, n_boot, seed)


TEST_SETS = (("stsb", "test", "STS-B test", "pearson"), ("sick", "test", "SICK test", "pearson"),
             ("paws", "test", "PAWS test", "roc_auc"))
FINAL_MODELS = ("glove_sif", "bi_minilm", "cross_distilroberta", "m3_minilm")
ABLATION_REFERENCE = {"m3_": ("m3_minilm", "results/final/predictions/m3_minilm-s42.parquet"),
                      "bi_": ("bi_minilm", "results/final/predictions/bi_minilm-s42.parquet")}
ABLATION_LABELS = {
    "m3_uniform": "uniform word weights (no IDF)",
    "m3_learned_w": "learned word weights instead of IDF",
    "m3_hard_align": "hard alignment (tau = 0.01, fixed)",
    "m3_soft_align": "very soft alignment (tau = 0.5, fixed)",
    "m3_no_calib": "no calibration (score = (P+R)/2)",
    "m3_frozen": "frozen encoder (no fine-tuning)",
    "bi_minilm_cls": "bi-encoder: first-token pooling",
    "bi_minilm_max": "bi-encoder: max pooling",
}


def _paired(df_a: "pd.DataFrame", df_b: "pd.DataFrame", n_boot: int, seed: int) -> list[dict]:
    """Paired bootstrap tests of A vs B on every test set (rows must be aligned)."""
    from src.evaluation import paired_bootstrap_test, pearson, roc_auc

    out = []
    for dataset, split, label, metric in TEST_SETS:
        a = df_a[(df_a.dataset == dataset) & (df_a.split == split)]
        b = df_b[(df_b.dataset == dataset) & (df_b.split == split)]
        assert (a.pair_id.to_numpy() == b.pair_id.to_numpy()).all(), "predictions are not aligned"
        gold = (a.label if metric == "roc_auc" else a.score).to_numpy(dtype=float)
        fn = roc_auc if metric == "roc_auc" else pearson
        t = paired_bootstrap_test(gold, a.pred.to_numpy(), b.pred.to_numpy(), metric=fn, n_boot=n_boot, seed=seed)
        out.append({"set": label, "metric": "AUC" if metric == "roc_auc" else "r", "a": t.metric_a,
                    "b": t.metric_b, "diff": t.diff, "lo": t.ci_low, "hi": t.ci_high, "p": t.p_value})
    return out


def _fmt_p(p: float, n_boot: int) -> str:
    return f"< {1 / n_boot:.3f}" if p == 0 else f"{p:.3f}"


def _holm_bootstrap(p_values: list[float], n_boot: int) -> np.ndarray:
    """Holm correction where a bootstrap p of 0 counts as its upper bound 1 / n_boot."""
    from src.evaluation import holm

    return holm([max(p, 1 / n_boot) for p in p_values])


def _fmt_holm(p_raw: float, p_adj: float) -> str:
    return f"≤ {p_adj:.3f}" if p_raw == 0 else f"{p_adj:.3f}"


def final_significance(run_dirs: list[str], seed: int = 42, n_boot: int = 1000) -> str:
    """Pairwise paired bootstrap tests between the final models on all test sets, Holm-corrected."""
    import itertools

    preds = {name: dfs[0] for name, dfs in _predictions(run_dirs, seed).items() if name in FINAL_MODELS}
    names = [n for n in FINAL_MODELS if n in preds]
    rows = []
    for a, b in itertools.combinations(names, 2):
        for r in _paired(preds[a], preds[b], n_boot, seed):
            rows.append({"A": a, "B": b, **r})
    adj = _holm_bootstrap([r["p"] for r in rows], n_boot)
    lines = [f"Paired bootstrap tests ({n_boot} resamples), seed-{seed} models. *p (Holm)* is corrected "
             f"for the {len(rows)} comparisons in this table; significant = Holm p < 0.05.", "",
             "| Test set | A | B | A | B | Δ = A − B | 95% CI of Δ | p | p (Holm) | significant |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r, pa in zip(rows, adj):
        lines.append(f"| {r['set']} ({r['metric']}) | {r['A']} | {r['B']} | {r['a']:.3f} | {r['b']:.3f} | "
                     f"{r['diff']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {_fmt_p(r['p'], n_boot)} | "
                     f"{_fmt_holm(r['p'], pa)} | {'yes' if pa < 0.05 else 'no'} |")
    return "\n".join(lines) + "\n"


def ablation_table(run_dirs: list[str], seed: int = 42, n_boot: int = 1000) -> str:
    """Each ablated model vs the full model it modifies, on all test sets, Holm-corrected."""
    import pandas as pd

    preds = {name: dfs[0] for name, dfs in _predictions(run_dirs, seed).items()}
    metrics = {}
    for rd in run_dirs:
        metrics.update(_load(resolve(rd))[0])
    rows = []
    for name in [n for n in ABLATION_LABELS if n in preds]:
        prefix = next(p for p in ABLATION_REFERENCE if name.startswith(p))
        ref_name, ref_path = ABLATION_REFERENCE[prefix]
        ref = pd.read_parquet(resolve(ref_path))
        dev = metrics.get(name, {}).get("stsb/validation", {}).get("spearman", {}).get("value", float("nan"))
        for r in _paired(preds[name], ref, n_boot, seed):
            rows.append({"name": name, "ref": ref_name, "dev": dev, **r})
    adj = _holm_bootstrap([r["p"] for r in rows], n_boot)
    for r, pa in zip(rows, adj):
        r["p_holm"] = pa
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["name"]].append(r)
    sets = [label for _, _, label, _ in TEST_SETS]
    lines = [f"Each row changes one component of the full model (seed {seed}). Cells: metric of the ablated "
             f"model, Δ vs the full model, and * when the paired bootstrap difference is significant after "
             f"Holm correction over all {len(rows)} tests (p < 0.05).", "",
             "| Ablation | vs | dev Spearman | " + " | ".join(sets) + " |", "|---|---|---|" + "---|" * len(sets)]
    for name, rs in by_model.items():
        cells = [f"{r['a']:.3f} ({r['diff']:+.3f}{'*' if r['p_holm'] < 0.05 else ''})" for r in rs]
        lines.append(f"| {ABLATION_LABELS[name]} | {rs[0]['ref']} | {rs[0]['dev']:.3f} | " + " | ".join(cells) + " |")
    ref_line = []
    for prefix, (ref_name, ref_path) in ABLATION_REFERENCE.items():
        if any(r["ref"] == ref_name for r in rows):
            ref = pd.read_parquet(resolve(ref_path))
            vals = [r for r in _paired(ref, ref, 10, seed)]
            ref_line.append(f"{ref_name}: " + ", ".join(f"{v['set']} {v['a']:.3f}" for v in vals))
    lines += ["", "Full models (seed 42): " + "; ".join(ref_line) + "."]
    return "\n".join(lines) + "\n"


FOOLED_AT = 4.0   # a PAWS non-paraphrase scored at least this high "fools" the model


def _predictions(run_dirs: list[str], only_seed: int | None = None) -> dict[str, list["pd.DataFrame"]]:
    """All saved predictions, grouped by model (seeds of one model together).

    ``only_seed`` keeps a single seed of multi-seed models (single-seed runs are kept).
    """
    import pandas as pd

    out: dict[str, list[pd.DataFrame]] = defaultdict(list)
    for rd in run_dirs:
        for f in sorted((resolve(rd) / "predictions").glob("*.parquet")):
            m = SEED_RE.match(f.stem)
            if m and only_seed is not None and int(m.group("seed")) != only_seed:
                continue
            out[m.group("base") if m else f.stem].append(pd.read_parquet(f))
    return out


def robustness_metrics(df: "pd.DataFrame") -> dict[str, float]:
    """Subgroup metrics for one model's predictions on all test sets."""
    from src.evaluation import pearson, roc_auc

    res: dict[str, float] = {}
    sts = df[(df.dataset == "stsb") & (df.split == "test")]
    for genre, g in sts.groupby("genre"):
        res[f"stsb:{genre}"] = pearson(g.score.to_numpy(), g.pred.to_numpy())
    sick = df[df.dataset == "sick"]
    for lab, g in sick.groupby("entail"):
        res[f"sick:{lab}"] = pearson(g.score.to_numpy(), g.pred.to_numpy())
        res[f"sick_bias:{lab}"] = float((g.pred - g.score).mean())
    paws = df[df.dataset == "paws"]
    if len(paws):
        res["paws:auc"] = roc_auc(paws.label.to_numpy(), paws.pred.to_numpy())
        res["paws:mean_pos"] = float(paws[paws.label == 1].pred.mean())
        res["paws:mean_neg"] = float(paws[paws.label == 0].pred.mean())
        res["paws:fooled"] = float((paws[paws.label == 0].pred >= FOOLED_AT).mean())
    return res


def robustness_table(run_dirs: list[str], fig_path: Path | None = None) -> str:
    """Markdown tables of subgroup results (mean over seeds) and a PAWS score figure."""
    import pandas as pd

    preds = _predictions(run_dirs)
    table = pd.DataFrame({name: pd.DataFrame([robustness_metrics(d) for d in dfs]).mean()
                          for name, dfs in preds.items()}).T
    seeds = {name: len(dfs) for name, dfs in preds.items()}

    def fmt(cols: list[str], header: list[str], digits: int = 3, pct: set[str] = frozenset()) -> list[str]:
        """Markdown rows of the given columns, formatted as percentages, biases or numbers."""
        lines = ["| Model | seeds | " + " | ".join(header) + " |", "|---|---|" + "---|" * len(cols)]
        for name, row in table.iterrows():
            cells = [f"{100 * row[c]:.1f}%" if c in pct else f"{row[c]:+.2f}" if "bias" in c else
                     f"{row[c]:.{digits}f}" for c in cols]
            lines.append(f"| {name} | {seeds[name]} | " + " | ".join(cells) + " |")
        return lines

    genres = sorted(c.split(":")[1] for c in table.columns if c.startswith("stsb:"))
    labels = ["entailment", "neutral", "contradiction"]
    lines = ["## STS-B test by genre (Pearson)", ""]
    lines += fmt([f"stsb:{g}" for g in genres], genres)
    lines += ["", "## SICK test by entailment label", "",
              "Pearson within each label, and mean signed error (prediction − gold, STS points): "
              "a positive bias means the model rates those pairs as more similar than humans do.", ""]
    lines += fmt([f"sick:{lab}" for lab in labels] + [f"sick_bias:{lab}" for lab in labels],
                 [f"r {lab}" for lab in labels] + [f"bias {lab}" for lab in labels])
    lines += ["", "## PAWS test (paraphrase vs word-scrambled non-paraphrase)", "",
              f"Mean predicted score (0-5) per label; *fooled* = share of non-paraphrases scored ≥ {FOOLED_AT:g}.", ""]
    lines += fmt(["paws:auc", "paws:mean_pos", "paws:mean_neg", "paws:fooled"],
                 ["ROC-AUC", "mean score, paraphrase", "mean score, non-paraphrase", "fooled"], pct={"paws:fooled"})
    lines.append("\nMultiple seeds: each metric is computed per seed, then averaged.")
    if fig_path is not None:
        _plot_paws(preds, fig_path)
    return "\n".join(lines) + "\n"


def _plot_paws(preds: dict[str, list["pd.DataFrame"]], path: Path) -> None:
    """Histograms of PAWS scores by label for each model (first seed)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(preds)
    ncols = min(4, len(names))
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 2.4 * nrows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    bins = np.linspace(3, 5, 21)          # almost every PAWS score is above 3; lower ones go in the first bin
    for ax, name in zip(axes, names):
        paws = preds[name][0]
        paws = paws[paws.dataset == "paws"]
        for lab, label, color in ((1, "paraphrase", "#2166ac"), (0, "non-paraphrase", "#b2182b")):
            ax.hist(paws[paws.label == lab].pred.clip(lower=3), bins, alpha=0.6, density=True,
                    label=label, color=color)
        ax.set_title(name, fontsize=9)
        ax.set_yticks([])
    for ax in axes[len(names):]:
        ax.axis("off")
    for ax in axes[-ncols:]:
        ax.set_xlabel("predicted score (0-5)")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("PAWS: both labels get high scores (word order is mostly ignored)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: build the report named by the first argument."""
    argv = argv if argv is not None else sys.argv[1:]
    if not argv or argv[0] not in {"tuning", "seeds", "significance", "robustness",
                                       "final-significance", "ablation"}:
        print(__doc__)
        return 1
    if argv[0] == "tuning":
        out = resolve("results/tuning.md")
        out.write_text(tuning_table(argv[1:]))
    elif argv[0] == "seeds":
        out = resolve("results/seeds.md")
        out.write_text(seed_table(argv[1:]))
    elif argv[0] == "final-significance":
        out = resolve("results/significance_final.md")
        out.write_text(final_significance(argv[1:]))
    elif argv[0] == "ablation":
        out = resolve("results/ablation.md")
        out.write_text(ablation_table(argv[1:]))
    elif argv[0] == "robustness":
        out = resolve("results/robustness.md")
        out.write_text(robustness_table(argv[1:], resolve("results/figures/paws_scores.png")))
    else:
        out = resolve("results/significance.md")
        out.write_text(significance_across_runs(argv[1:]))
    print(out.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
