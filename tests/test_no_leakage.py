from __future__ import annotations

import pandas as pd
import pytest

from stablepath.metrics import youden_threshold
from stablepath.preprocessing import TrainOnlyZScaler
from stablepath.validation import LeakageGuard, leave_one_cohort_out


def test_train_only_scaler_records_training_cohorts_and_ignores_target_fit_values():
    x = pd.DataFrame({"g1": [0.0, 2.0, 1000.0], "g2": [2.0, 4.0, -1000.0]}, index=["a", "b", "t"])
    cohorts = pd.Series(["A", "A", "TARGET"], index=x.index)
    scaler = TrainOnlyZScaler().fit(x.loc[cohorts != "TARGET"], cohorts.loc[cohorts != "TARGET"])
    assert scaler.fitted_cohorts_ == ("A",)
    transformed_target = scaler.transform(x.loc[["t"]])
    assert transformed_target.loc["t", "g1"] == 999.0


def test_leakage_guard_blocks_target_for_selection_stability_threshold_and_calibration():
    guard = LeakageGuard("TARGET")
    safe = pd.Series(["A", "B"])
    unsafe = pd.Series(["A", "TARGET"])
    guard.assert_target_absent(safe, "feature selection")
    for operation in ["feature selection", "pathway stability", "threshold selection", "calibration fitting"]:
        with pytest.raises(AssertionError):
            guard.assert_target_absent(unsafe, operation)


def test_leave_one_cohort_out_masks():
    cohorts = pd.Series(["A", "A", "B", "C"])
    folds = list(leave_one_cohort_out(cohorts))
    assert [f[0] for f in folds] == ["A", "B", "C"]
    assert folds[0][1].sum() == 2
    assert folds[0][2].sum() == 2


def test_threshold_selection_can_be_done_on_training_predictions_only():
    train_y = [0, 0, 1, 1]
    train_p = [0.1, 0.2, 0.8, 0.9]
    target_p = [0.99, 0.98]
    threshold, _ = youden_threshold(train_y, train_p)
    assert threshold in set(train_p) | {0.0, 1.0}
    assert threshold not in set(target_p)
