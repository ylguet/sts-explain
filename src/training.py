"""Train and evaluate models described in a YAML config.

Day 1 supports the non-neural baselines; neural models are added on day 2.

Usage:
    python -m src.training --config configs/baseline.yaml

Outputs (under ``results/<run_name>/``):
    metrics.json              every metric with its 95% bootstrap CI
    metrics.md                the same as a Markdown table (paste into the report)
    significance.md           paired bootstrap tests between models on STS-B test
    predictions/<model>.parquet   per-pair predictions on every eval set (error analysis)
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models.baseline import build_baseline
from models.utils import load_config, resolve, set_seed
from src.evaluation import evaluate, paired_bootstrap_test, pearson
from src.preprocessing import load_processed


def run(config_path: str) -> dict[str, Any]:
    """Fit every model in the config, evaluate it and write all outputs.

    Returns:
        ``{model: {"dataset/split": metrics}}``.
    """
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    ev = cfg["evaluation"]
    processed = cfg["paths"]["processed_dir"]
    run_name = Path(config_path).stem
    out_dir = resolve(cfg["paths"]["results_dir"]) / run_name
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)

    train = load_processed(cfg["train_on"], "train", processed)
    eval_sets = {f"{d}/{s}": load_processed(d, s, processed) for d, s in cfg["eval_on"]}

    all_metrics: dict[str, dict[str, Any]] = {}
    stsb_test_preds: dict[str, np.ndarray] = {}

    for spec in cfg["models"]:
        model = build_baseline(spec)
        t0 = time.perf_counter()
        model.fit(train["s1"].tolist(), train["s2"].tolist(), train["score"].to_numpy())
        fit_s = time.perf_counter() - t0
        print(f"\n== {model.name}  (fit {fit_s:.1f}s)")

        all_metrics[model.name] = {"fit_seconds": round(fit_s, 2)}
        pred_frames = []
        for key, df in eval_sets.items():
            t0 = time.perf_counter()
            pred = model.predict(df["s1"].tolist(), df["s2"].tolist())
            ms_per_pair = 1000 * (time.perf_counter() - t0) / len(df)
            binary = df["dataset"].iloc[0] == "paws"
            gold = df["label"].to_numpy() if binary else df["score"].to_numpy()
            metrics = evaluate(gold, pred, binary=binary, n_boot=ev["n_bootstrap"],
                               level=ev["ci_level"], seed=cfg["seed"])
            metrics["ms_per_pair"] = round(ms_per_pair, 4)
            all_metrics[model.name][key] = metrics
            main = metrics["roc_auc" if binary else "pearson"]
            print(f"   {key:<16} {'AUC' if binary else 'r'} = {main['value']:.4f} "
                  f"[{main['ci_low']:.4f}, {main['ci_high']:.4f}]")
            pred_frames.append(df.assign(pred=pred, model=model.name))
            if key == "stsb/test":
                stsb_test_preds[model.name] = pred
        pd.concat(pred_frames, ignore_index=True).to_parquet(
            out_dir / "predictions" / f"{model.name}.parquet", index=False)

    (out_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2))
    (out_dir / "metrics.md").write_text(metrics_table(all_metrics, list(eval_sets)))
    if "stsb/test" in eval_sets and len(stsb_test_preds) > 1:
        gold = eval_sets["stsb/test"]["score"].to_numpy()
        (out_dir / "significance.md").write_text(
            significance_table(gold, stsb_test_preds, ev["n_bootstrap"], cfg["seed"]))
    print(f"\nResults written to {out_dir}/")
    return all_metrics


def metrics_table(all_metrics: dict[str, dict[str, Any]], eval_keys: list[str]) -> str:
    """Markdown table: one row per model, main metric (with CI) per eval set."""
    header = "| Model | " + " | ".join(
        f"{k} ({'AUC' if k.startswith('paws') else 'Pearson / Spearman'})" for k in eval_keys) + " |"
    lines = [header, "|" + "---|" * (len(eval_keys) + 1)]
    for name, res in all_metrics.items():
        cells = []
        for k in eval_keys:
            m = res[k]
            if "roc_auc" in m:
                a = m["roc_auc"]
                cells.append(f"{a['value']:.3f} [{a['ci_low']:.3f}, {a['ci_high']:.3f}]")
            else:
                p, s = m["pearson"], m["spearman"]
                cells.append(f"{p['value']:.3f} [{p['ci_low']:.3f}, {p['ci_high']:.3f}] / {s['value']:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("\nBrackets: 95% percentile bootstrap CI (1,000 resamples).")
    return "\n".join(lines) + "\n"


def _fmt_p(p: float, n_boot: int) -> str:
    """A bootstrap p-value of 0 only means "smaller than the resolution 1/n_boot"."""
    return f"< {1 / n_boot:.3f}" if p == 0 else f"{p:.3f}"


def significance_table(gold: np.ndarray, preds: dict[str, np.ndarray], n_boot: int, seed: int) -> str:
    """Markdown table of paired bootstrap tests (Pearson) for every pair of models."""
    lines = ["| A | B | r(A) | r(B) | Δ = A − B | 95% CI of Δ | p | significant |",
             "|---|---|---|---|---|---|---|---|"]
    for a, b in itertools.combinations(preds, 2):
        t = paired_bootstrap_test(gold, preds[a], preds[b], metric=pearson, n_boot=n_boot, seed=seed)
        lines.append(f"| {a} | {b} | {t.metric_a:.3f} | {t.metric_b:.3f} | {t.diff:+.3f} | "
                     f"[{t.ci_low:+.3f}, {t.ci_high:+.3f}] | {_fmt_p(t.p_value, n_boot)} | "
                     f"{'yes' if t.significant else 'no'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate models from a config.")
    parser.add_argument("--config", required=True, help="e.g. configs/baseline.yaml")
    args = parser.parse_args(argv)
    run(args.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
