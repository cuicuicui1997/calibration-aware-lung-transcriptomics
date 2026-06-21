from __future__ import annotations

import pandas as pd

from stablepath.stability import compute_pathway_stability


def test_stability_uses_only_passed_meta_training_cohorts():
    activity = pd.DataFrame(
        {
            "stable": [0, 1, 0, 1, 0.1, 1.1, 100, -100],
            "unstable": [0, 1, 1, 0, 0.2, 1.2, -100, 100],
        },
        index=[f"s{i}" for i in range(8)],
    )
    labels = pd.Series([0, 1, 0, 1, 0, 1, 0, 1], index=activity.index)
    cohorts = pd.Series(["A", "A", "B", "B", "C", "C", "TARGET", "TARGET"], index=activity.index)
    meta = cohorts != "TARGET"
    scores = compute_pathway_stability(activity.loc[meta], labels.loc[meta], cohorts.loc[meta])
    assert "TARGET" not in set(scores.get("cohort", pd.Series(dtype=str)))
    assert scores["n_meta_training_cohorts"].min() == 3
    assert scores["residual_stability_0_1"].between(0, 1).all()


def test_small_sample_edge_case_does_not_crash():
    activity = pd.DataFrame({"P": [1.0, 2.0]}, index=["s1", "s2"])
    labels = pd.Series([0, 1], index=activity.index)
    cohorts = pd.Series(["A", "B"], index=activity.index)
    scores = compute_pathway_stability(activity, labels, cohorts)
    assert len(scores) == 1
