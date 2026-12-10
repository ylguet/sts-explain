"""Evaluation metrics, bootstrap confidence intervals and paired significance tests.

All STS metrics take gold scores and predictions on the 0-5 scale. Pearson and
Spearman correlations are the standard STS-B metrics; MAE / RMSE are reported
because they are what the error analysis (|pred - gold| > threshold) relies on.
PAWS has binary labels, so it is scored with ROC-AUC of the similarity score.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

Metric = Callable[[np.ndarray, np.ndarray], float]


def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation; returns 0.0 when either input is constant."""
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return 0.0
    return float(stats.pearsonr(y_true, y_pred)[0])


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank correlation; returns 0.0 when either input is constant."""
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return 0.0
    return float(stats.spearmanr(y_true, y_pred)[0])


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error on the 0-5 scale."""
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error on the 0-5 scale."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC-AUC for binary labels (PAWS); 0.5 = chance. Needs both classes present."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


REGRESSION_METRICS: dict[str, Metric] = {
    "pearson": pearson,
    "spearman": spearman,
    "mae": mae,
    "rmse": rmse,
}
BINARY_METRICS: dict[str, Metric] = {"roc_auc": roc_auc}


@dataclass
class Estimate:
    """A metric value with its bootstrap confidence interval."""

    value: float
    ci_low: float
    ci_high: float

    def __str__(self) -> str:
        return f"{self.value:.4f} [{self.ci_low:.4f}, {self.ci_high:.4f}]"


def _bootstrap_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    """``(n_boot, n)`` matrix of resampled indices (sampling with replacement)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: Metric,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 42,
) -> Estimate:
    """Percentile bootstrap confidence interval for ``metric``.

    Args:
        y_true: Gold values, shape ``(n,)``.
        y_pred: Predictions, shape ``(n,)``.
        metric: Function ``(y_true, y_pred) -> float``.
        n_boot: Number of bootstrap resamples.
        level: Confidence level, e.g. 0.95.
        seed: RNG seed so intervals are reproducible.

    Returns:
        Point estimate on the full data and the percentile interval.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    idx = _bootstrap_indices(len(y_true), n_boot, seed)
    samples = np.array([metric(y_true[i], y_pred[i]) for i in idx])
    alpha = (1 - level) / 2
    return Estimate(
        value=metric(y_true, y_pred),
        ci_low=float(np.nanquantile(samples, alpha)),
        ci_high=float(np.nanquantile(samples, 1 - alpha)),
    )


@dataclass
class PairedTest:
    """Result of comparing system A against system B on the same examples."""

    metric_a: float
    metric_b: float
    diff: float          # metric_a - metric_b
    ci_low: float        # CI of the difference
    ci_high: float
    p_value: float       # two-sided

    @property
    def significant(self) -> bool:
        """True when the difference is significant at the 5% level."""
        return self.p_value < 0.05


def paired_bootstrap_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric: Metric = pearson,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 42,
) -> PairedTest:
    """Paired bootstrap test of ``metric(A) - metric(B)``.

    Both systems are scored on the *same* resampled examples each round, which
    accounts for the correlation between their errors. The two-sided p-value is
    the share of resamples whose difference falls on the other side of zero,
    doubled (Efron & Tibshirani, 1993; Koehn, 2004).
    """
    y_true = np.asarray(y_true, float)
    pred_a, pred_b = np.asarray(pred_a, float), np.asarray(pred_b, float)
    idx = _bootstrap_indices(len(y_true), n_boot, seed)
    diffs = np.array([metric(y_true[i], pred_a[i]) - metric(y_true[i], pred_b[i]) for i in idx])
    a, b = metric(y_true, pred_a), metric(y_true, pred_b)
    observed = a - b
    if observed >= 0:
        p = 2 * np.mean(diffs <= 0)
    else:
        p = 2 * np.mean(diffs >= 0)
    alpha = (1 - level) / 2
    return PairedTest(
        metric_a=a,
        metric_b=b,
        diff=observed,
        ci_low=float(np.quantile(diffs, alpha)),
        ci_high=float(np.quantile(diffs, 1 - alpha)),
        p_value=float(min(1.0, p)),
    )


def holm(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate).

    With many comparisons some would be "significant" at 5% by chance; Holm's
    step-down correction multiplies the k-th smallest p-value by (m - k + 1)
    and keeps the adjusted values monotonic.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    binary: bool = False,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute every relevant metric with a bootstrap CI.

    Args:
        y_true: Gold scores (0-5) or binary labels when ``binary`` is True.
        y_pred: Predicted similarity scores.
        binary: Use binary metrics (ROC-AUC) instead of regression metrics.

    Returns:
        ``{metric_name: {"value", "ci_low", "ci_high"}}`` (JSON-serialisable).
    """
    metrics = BINARY_METRICS if binary else REGRESSION_METRICS
    return {
        name: asdict(bootstrap_ci(y_true, y_pred, fn, n_boot=n_boot, level=level, seed=seed))
        for name, fn in metrics.items()
    }


def error_mask(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    """Boolean mask of examples whose absolute error exceeds ``threshold`` (error analysis)."""
    return np.abs(np.asarray(y_true) - np.asarray(y_pred)) > threshold
