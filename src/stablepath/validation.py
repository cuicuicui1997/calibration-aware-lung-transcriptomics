from __future__ import annotations

import pandas as pd


def leave_one_cohort_out(cohorts: pd.Series):
    for target in sorted(pd.Series(cohorts).astype(str).unique()):
        train_mask = pd.Series(cohorts).astype(str) != target
        target_mask = ~train_mask
        yield target, train_mask, target_mask


class LeakageGuard:
    def __init__(self, target_cohort: str):
        self.target_cohort = str(target_cohort)

    def assert_target_absent(self, cohorts: pd.Series, operation: str) -> None:
        present = set(pd.Series(cohorts).astype(str).unique())
        if self.target_cohort in present:
            raise AssertionError(f"Leakage risk: target cohort used during {operation}.")
