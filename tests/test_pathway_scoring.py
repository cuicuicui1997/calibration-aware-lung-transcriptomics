from __future__ import annotations

import pandas as pd

from stablepath.pathway_scoring import score_pathways


def test_pathway_score_matches_manual_mean_and_handles_missing_genes():
    expr = pd.DataFrame({"A": [1.0, 3.0], "B": [5.0, 7.0], "C": [9.0, 11.0]}, index=["s1", "s2"])
    gene_sets = {"P1": ["A", "B", "MISSING"], "P2": ["MISSING"]}
    scores, coverage = score_pathways(expr, gene_sets, min_genes=2, min_coverage=0.5)
    assert list(scores.columns) == ["P1"]
    assert scores.loc["s1", "P1"] == 3.0
    assert scores.loc["s2", "P1"] == 5.0
    assert coverage.loc[coverage["pathway"] == "P2", "included"].iloc[0] == False
