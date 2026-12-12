"""Train and evaluate models described in a YAML config.

Handles both the non-neural baselines (day 1) and the neural bi-/cross-encoders
(day 2). Every model is fitted on the training set, evaluated on every
evaluation set with bootstrap confidence intervals, and compared with the
others using paired bootstrap tests.

Usage:
    python -m src.training --config configs/baseline.yaml
    python -m src.training --config configs/neural.yaml

Outputs (under ``results/<config name>/``):
    metrics.json              every metric with its 95% bootstrap CI
    metrics.md                the same as a Markdown table (paste into the report)
    significance.md           paired bootstrap tests between models on STS-B test
    history.json              per-epoch training loss and dev scores (neural models)
    predictions/<model>.parquet   per-pair predictions on every eval set (error analysis)
Neural checkpoints are saved to ``models/checkpoints/<model>/``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models.baseline import build_baseline
from models.utils import load_config, resolve, set_seed
from src.evaluation import evaluate, paired_bootstrap_test, pearson, spearman
from src.preprocessing import load_processed

NEURAL_TYPES = {"bi_encoder", "cross_encoder", "alignment"}

DEFAULT_TRAIN: dict[str, Any] = {
    "epochs": 4,
    "batch_size": 16,
    "lr": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_grad_norm": 1.0,
    "patience": 2,          # stop after this many epochs without dev improvement
    "head_lr": None,        # learning rate for non-encoder parameters (None = same as lr)
}


def train_neural(model: Any, train: pd.DataFrame, dev: pd.DataFrame, hp: dict[str, Any],
                 seed: int) -> list[dict[str, float]]:
    """Fine-tune a :class:`models.advanced.NeuralSTSModel` with MSE on ``score / 5``.

    AdamW with linear warm-up then linear decay, gradient clipping, evaluation
    on ``dev`` after every epoch, and the weights of the best epoch (by dev
    Spearman, the official STS metric) restored at the end.

    Args:
        model: The wrapped model to train (modified in place).
        train: Training pairs (columns s1, s2, score).
        dev: Validation pairs used for model selection and early stopping.
        hp: Hyperparameters, see ``DEFAULT_TRAIN``.
        seed: Seed for the shuffling order.

    Returns:
        One record per epoch: train loss, dev Pearson / Spearman, seconds.
    """
    import torch
    from transformers import get_linear_schedule_with_warmup

    hp = {**DEFAULT_TRAIN, **(hp or {})}
    s1, s2 = train["s1"].tolist(), train["s2"].tolist()
    target = torch.tensor(train["score"].to_numpy() / 5.0, dtype=torch.float32)
    dev_s1, dev_s2, dev_y = dev["s1"].tolist(), dev["s2"].tolist(), dev["score"].to_numpy()

    if hasattr(model, "prepare"):  # IDF table and calibration warm start (alignment model)
        model.prepare(s1, s2, train["score"].to_numpy(), seed=seed)
    named = [(n, p) for n, p in model.net.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    head_lr = hp["head_lr"] or hp["lr"]
    groups = []
    for is_encoder, lr in ((True, hp["lr"]), (False, head_lr)):
        part = [(n, p) for n, p in named if n.startswith("encoder.") == is_encoder]
        # No weight decay on biases, LayerNorm and scalar parameters (tau, calibration).
        groups.append({"params": [p for _, p in part if p.ndim >= 2], "weight_decay": hp["weight_decay"], "lr": lr})
        groups.append({"params": [p for _, p in part if p.ndim < 2], "weight_decay": 0.0, "lr": lr})
    optimizer = torch.optim.AdamW([g for g in groups if g["params"]], lr=hp["lr"])
    steps_per_epoch = math.ceil(len(s1) / hp["batch_size"])
    total = steps_per_epoch * hp["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(hp["warmup_ratio"] * total), total)
    rng = np.random.default_rng(seed)

    history: list[dict[str, float]] = []
    best_score, best_state, bad_epochs = -np.inf, None, 0
    for epoch in range(1, hp["epochs"] + 1):
        model.net.train()
        t0, losses = time.perf_counter(), []
        order = rng.permutation(len(s1))
        for start in range(0, len(order), hp["batch_size"]):
            idx = order[start:start + hp["batch_size"]]
            pred = model.scores([s1[i] for i in idx], [s2[i] for i in idx])
            loss = torch.nn.functional.mse_loss(pred.float(), target[idx].to(pred.device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, hp["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        dev_pred = model.predict(dev_s1, dev_s2)
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "dev_pearson": pearson(dev_y, dev_pred), "dev_spearman": spearman(dev_y, dev_pred),
               "seconds": round(time.perf_counter() - t0, 1)}
        history.append(rec)
        print(f"   epoch {epoch}: loss {rec['train_loss']:.4f}  dev r {rec['dev_pearson']:.4f}  "
              f"rho {rec['dev_spearman']:.4f}  ({rec['seconds']:.0f}s)")
        if rec["dev_spearman"] > best_score:
            best_score, bad_epochs = rec["dev_spearman"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.net.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= hp["patience"]:
                print(f"   early stop: no dev improvement for {bad_epochs} epochs")
                break
    if best_state is not None:
        model.net.load_state_dict(best_state)
    return history


def _build(spec: dict[str, Any]) -> Any:
    """Create a baseline or neural model from its config entry."""
    if spec["type"] in NEURAL_TYPES:
        from models.advanced import build_neural  # torch is only imported when needed

        return build_neural(spec)
    return build_baseline(spec)


def _load_reference(path: str, key: str = "stsb/test") -> tuple[str, np.ndarray]:
    """Load saved STS-B test predictions of an earlier run (to test significance across runs)."""
    df = pd.read_parquet(resolve(path))
    df = df[(df["dataset"] + "/" + df["split"]) == key]  # saved in the same row order as the eval set
    return str(df["model"].iloc[0]), df["pred"].to_numpy()


def run(config_path: str) -> dict[str, Any]:
    """Fit every model in the config, evaluate it and write all outputs.

    Returns:
        ``{model: {"dataset/split": metrics}}``.
    """
    cfg = load_config(config_path)
    ev = cfg["evaluation"]
    processed = cfg["paths"]["processed_dir"]
    run_name = Path(config_path).stem
    out_dir = resolve(cfg["paths"]["results_dir"]) / run_name
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    ckpt_dir = resolve(cfg["paths"]["models_dir"])

    train = load_processed(cfg["train_on"], "train", processed)
    dev = load_processed(cfg["train_on"], "validation", processed)
    eval_sets = {f"{d}/{s}": load_processed(d, s, processed) for d, s in cfg["eval_on"]}

    all_metrics: dict[str, dict[str, Any]] = {}
    histories: dict[str, list[dict[str, float]]] = {}
    stsb_test_preds: dict[str, np.ndarray] = {}
    for ref in cfg.get("compare_with", []):
        name, pred = _load_reference(ref)
        stsb_test_preds[name] = pred

    for spec in cfg["models"]:
        seeds = spec.get("seeds", [cfg["seed"]])
        for seed in seeds:
            set_seed(seed)
            model = _build(spec)
            if len(seeds) > 1:
                model.name = f"{spec.get('name', model.name)}-s{seed}"
            print(f"\n== {model.name}")
            t0 = time.perf_counter()
            if spec["type"] in NEURAL_TYPES:
                histories[model.name] = train_neural(model, train, dev, spec.get("train", {}), seed)
                if spec.get("save", True):
                    model.save(ckpt_dir / model.name)
            else:
                model.fit(train["s1"].tolist(), train["s2"].tolist(), train["score"].to_numpy())
            fit_s = time.perf_counter() - t0
            print(f"   fitted in {fit_s:.1f}s")

            all_metrics[model.name] = {"fit_seconds": round(fit_s, 2), "seed": seed}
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
            del model  # free GPU memory before the next model

    (out_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2))
    (out_dir / "metrics.md").write_text(metrics_table(all_metrics, list(eval_sets)))
    if histories:
        (out_dir / "history.json").write_text(json.dumps(histories, indent=2))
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
    """Command-line entry point: train and evaluate the models of a config."""
    parser = argparse.ArgumentParser(description="Train and evaluate models from a config.")
    parser.add_argument("--config", required=True, help="e.g. configs/baseline.yaml")
    args = parser.parse_args(argv)
    run(args.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
