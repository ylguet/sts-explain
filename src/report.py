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
"""

from __future__ import annotations

import json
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


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv or argv[0] not in {"tuning", "seeds", "significance"}:
        print(__doc__)
        return 1
    if argv[0] == "tuning":
        out = resolve("results/tuning.md")
        out.write_text(tuning_table(argv[1:]))
    elif argv[0] == "seeds":
        out = resolve("results/seeds.md")
        out.write_text(seed_table(argv[1:]))
    else:
        out = resolve("results/significance.md")
        out.write_text(significance_across_runs(argv[1:]))
    print(out.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
