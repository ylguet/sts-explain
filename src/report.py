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


FOOLED_AT = 4.0   # a PAWS non-paraphrase scored at least this high "fools" the model


def _predictions(run_dirs: list[str]) -> dict[str, list["pd.DataFrame"]]:
    """All saved predictions, grouped by model (seeds of one model together)."""
    import pandas as pd

    out: dict[str, list[pd.DataFrame]] = defaultdict(list)
    for rd in run_dirs:
        for f in sorted((resolve(rd) / "predictions").glob("*.parquet")):
            m = SEED_RE.match(f.stem)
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
    argv = argv if argv is not None else sys.argv[1:]
    if not argv or argv[0] not in {"tuning", "seeds", "significance", "robustness"}:
        print(__doc__)
        return 1
    if argv[0] == "tuning":
        out = resolve("results/tuning.md")
        out.write_text(tuning_table(argv[1:]))
    elif argv[0] == "seeds":
        out = resolve("results/seeds.md")
        out.write_text(seed_table(argv[1:]))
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
