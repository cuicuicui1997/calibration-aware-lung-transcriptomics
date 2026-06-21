from __future__ import annotations

from stablepath.metrics import binary_metrics, threshold_transfer_gap


def test_binary_metrics_expected_values():
    metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.8, 0.7, 0.9], threshold=0.5)
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 0.5
    assert metrics["balanced_accuracy"] == 0.75


def test_threshold_transfer_gap_definition():
    out = threshold_transfer_gap([0, 0, 1, 1], [0.2, 0.4, 0.35, 0.9], training_threshold=0.5)
    assert out["threshold_transfer_gap"] >= 0
    assert out["threshold_shift"] == abs(out["training_threshold"] - out["oracle_target_threshold"])
