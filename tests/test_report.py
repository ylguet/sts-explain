"""Tests for the report tables built from saved metrics."""

import json

from src.report import seed_table, tuning_table


def _metric(v: float) -> dict:
    return {"value": v, "ci_low": v - 0.01, "ci_high": v + 0.01}


def test_seed_table_averages_over_seeds(tmp_path) -> None:
    metrics = {f"m3-s{s}": {"seed": s, "stsb/test": {"pearson": _metric(v)}}
               for s, v in [(42, 0.80), (43, 0.82), (44, 0.84)]}
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    table = seed_table([str(tmp_path)])
    assert "| m3 | 3 | 0.8200 ± 0.0200 |" in table


def test_tuning_table_reports_best_epoch(tmp_path) -> None:
    (tmp_path / "metrics.json").write_text(json.dumps(
        {"bi_lr1e-5": {"stsb/validation": {"pearson": _metric(0.9), "spearman": _metric(0.88)}}}))
    (tmp_path / "history.json").write_text(json.dumps(
        {"bi_lr1e-5": [{"epoch": 1, "dev_spearman": 0.85}, {"epoch": 2, "dev_spearman": 0.88},
                       {"epoch": 3, "dev_spearman": 0.87}]}))
    assert "| 2 / 3 |" in tuning_table([str(tmp_path)])
