from __future__ import annotations

import pandas as pd

from stablepath.gene_mapping import aggregate_probes_to_genes


def test_aggregate_probes_to_genes_uses_median_without_labels():
    expr = pd.DataFrame({"S1": [1.0, 3.0, 10.0], "S2": [5.0, 7.0, 20.0]}, index=["p1", "p2", "p3"])
    mapping = pd.DataFrame({"probe_id": ["p1", "p2", "p3"], "gene_symbol": ["GENE1", "GENE1", "GENE2"]})
    gene_expr, summary = aggregate_probes_to_genes(expr, mapping)
    assert gene_expr.loc["GENE1", "S1"] == 2.0
    assert gene_expr.loc["GENE1", "S2"] == 6.0
    assert summary.loc[summary["gene_symbol"] == "GENE1", "probes_collapsed"].iloc[0] == 2
