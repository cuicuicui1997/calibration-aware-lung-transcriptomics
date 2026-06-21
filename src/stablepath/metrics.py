from __future__ import annotations

import numpy as np
import pandas as pd


def confusion_counts(y_true, y_prob, threshold: float = 0.5) -> dict[str, int]:
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "tp": int(np.sum((y == 1) & (pred == 1))),
        "tn": int(np.sum((y == 0) & (pred == 0))),
        "fp": int(np.sum((y == 0) & (pred == 1))),
        "fn": int(np.sum((y == 1) & (pred == 0))),
    }


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    c = confusion_counts(y_true, y_prob, threshold)
    tp, tn, fp, fn = c["tp"], c["tn"], c["fp"], c["fn"]
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    return {
        "accuracy": accuracy,
        "f1": f1,
        "precision": precision,
        "sensitivity": sensitivity,
        "recall": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "brier": float(np.mean((np.asarray(y_prob) - np.asarray(y_true)) ** 2)),
    }


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y = np.asarray(y_true).astype(float)
    p = np.asarray(y_prob).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p <= hi if hi == 1 else p < hi)
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(y[mask]) - np.mean(p[mask]))
    return float(ece)


def best_threshold_by_balanced_accuracy(y_true, y_prob) -> tuple[float, float]:
    thresholds = np.unique(np.r_[0.0, np.asarray(y_prob), 1.0])
    best_t, best_ba = 0.5, -1.0
    for threshold in thresholds:
        ba = binary_metrics(y_true, y_prob, float(threshold))["balanced_accuracy"]
        if ba > best_ba:
            best_t, best_ba = float(threshold), float(ba)
    return best_t, best_ba


def youden_threshold(y_true, y_prob) -> tuple[float, float]:
    thresholds = np.unique(np.r_[0.0, np.asarray(y_prob), 1.0])
    best_t, best_j = 0.5, -2.0
    for threshold in thresholds:
        m = binary_metrics(y_true, y_prob, float(threshold))
        j = m["sensitivity"] + m["specificity"] - 1
        if j > best_j:
            best_t, best_j = float(threshold), float(j)
    return best_t, best_j


def threshold_transfer_gap(y_true_target, y_prob_target, training_threshold: float) -> dict[str, float]:
    oracle_t, oracle_ba = best_threshold_by_balanced_accuracy(y_true_target, y_prob_target)
    train_ba = binary_metrics(y_true_target, y_prob_target, training_threshold)["balanced_accuracy"]
    return {
        "oracle_target_threshold": oracle_t,
        "training_threshold": float(training_threshold),
        "threshold_transfer_gap": float(oracle_ba - train_ba),
        "threshold_shift": float(abs(oracle_t - training_threshold)),
    }


def metrics_row(y_true, y_prob, threshold: float) -> pd.Series:
    row = binary_metrics(y_true, y_prob, threshold)
    row["ece"] = expected_calibration_error(y_true, y_prob)
    row["threshold"] = threshold
    return pd.Series(row)
