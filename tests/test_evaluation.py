"""Tests for metrics, bootstrap intervals and the paired significance test."""

import numpy as np
import pytest
from scipy import stats

from src.evaluation import (
    bootstrap_ci,
    error_mask,
    evaluate,
    mae,
    paired_bootstrap_test,
    pearson,
    roc_auc,
    spearman,
)

RNG = np.random.default_rng(0)
GOLD = RNG.uniform(0, 5, 300)
GOOD = GOLD + RNG.normal(0, 0.5, 300)
BAD = GOLD + RNG.normal(0, 3.0, 300)


def test_correlations_match_scipy() -> None:
    assert pearson(GOLD, GOOD) == pytest.approx(stats.pearsonr(GOLD, GOOD)[0])
    assert spearman(GOLD, GOOD) == pytest.approx(stats.spearmanr(GOLD, GOOD)[0])


def test_constant_prediction_gives_zero_not_nan() -> None:
    assert pearson(GOLD, np.full_like(GOLD, 2.5)) == 0.0
    assert spearman(GOLD, np.full_like(GOLD, 2.5)) == 0.0


def test_mae_and_error_mask() -> None:
    y = np.array([0.0, 2.0, 4.0])
    p = np.array([0.5, 4.0, 4.0])
    assert mae(y, p) == pytest.approx(2.5 / 3)
    assert error_mask(y, p, threshold=1.0).tolist() == [False, True, False]


def test_roc_auc_perfect_and_single_class() -> None:
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert np.isnan(roc_auc(np.array([1, 1]), np.array([0.1, 0.2])))


def test_bootstrap_ci_contains_point_and_is_reproducible() -> None:
    a = bootstrap_ci(GOLD, GOOD, pearson, n_boot=200, seed=1)
    b = bootstrap_ci(GOLD, GOOD, pearson, n_boot=200, seed=1)
    assert a.ci_low <= a.value <= a.ci_high
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)


def test_paired_test_detects_clear_difference() -> None:
    t = paired_bootstrap_test(GOLD, GOOD, BAD, n_boot=300, seed=0)
    assert t.diff > 0 and t.significant and t.ci_low > 0


def test_paired_test_identical_systems_not_significant() -> None:
    t = paired_bootstrap_test(GOLD, GOOD, GOOD.copy(), n_boot=300, seed=0)
    assert t.diff == 0 and not t.significant


def test_evaluate_returns_expected_keys() -> None:
    reg = evaluate(GOLD, GOOD, n_boot=50)
    assert set(reg) == {"pearson", "spearman", "mae", "rmse"}
    assert set(reg["pearson"]) == {"value", "ci_low", "ci_high"}
    binary = evaluate((GOLD > 2.5).astype(int), GOOD, binary=True, n_boot=50)
    assert set(binary) == {"roc_auc"}


def test_holm_correction() -> None:
    from src.evaluation import holm

    adj = holm([0.01, 0.04, 0.03, 0.5])
    # sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> raised to 0.09 (monotonic), 0.5*1=0.5
    assert adj.tolist() == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert holm([0.9, 0.8]).max() <= 1.0
