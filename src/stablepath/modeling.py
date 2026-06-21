from __future__ import annotations

import numpy as np


def require_sklearn():
    try:
        from sklearn.linear_model import LogisticRegression
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scikit-learn is required for Phase 1 modeling.") from exc
    return LogisticRegression


def fit_balanced_logistic_regression(x, y, seed: int = 20260619):
    LogisticRegression = require_sklearn()
    model = LogisticRegression(class_weight="balanced", penalty="l2", solver="liblinear", random_state=seed)
    return model.fit(x, np.asarray(y).astype(int))
