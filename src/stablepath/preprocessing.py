from __future__ import annotations

import numpy as np
import pandas as pd


class TrainOnlyZScaler:
    """Z-score scaler that must be fitted on meta-training samples only."""

    def __init__(self) -> None:
        self.mean_: pd.Series | None = None
        self.std_: pd.Series | None = None
        self.fitted_cohorts_: tuple[str, ...] = ()

    def fit(self, x: pd.DataFrame, cohorts: pd.Series | None = None) -> "TrainOnlyZScaler":
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0, ddof=0).replace(0, np.nan)
        self.std_ = std.fillna(1.0)
        if cohorts is not None:
            self.fitted_cohorts_ = tuple(sorted(pd.Series(cohorts).astype(str).unique()))
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler must be fitted before transform.")
        cols = [c for c in self.mean_.index if c in x.columns]
        return (x.loc[:, cols] - self.mean_.loc[cols]) / self.std_.loc[cols]

    def fit_transform(self, x: pd.DataFrame, cohorts: pd.Series | None = None) -> pd.DataFrame:
        return self.fit(x, cohorts=cohorts).transform(x)
