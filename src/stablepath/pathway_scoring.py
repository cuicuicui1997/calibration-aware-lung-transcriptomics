from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_gmt(path: str | Path) -> dict[str, list[str]]:
    pathways: dict[str, list[str]] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                pathways[parts[0]] = list(dict.fromkeys(g for g in parts[2:] if g))
    return pathways


def score_pathways(
    z_expr: pd.DataFrame,
    gene_sets: dict[str, list[str]],
    min_genes: int = 3,
    min_coverage: float = 0.2,
    method: str = "mean",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores: dict[str, pd.Series] = {}
    coverage_rows: list[dict[str, object]] = []
    genes = set(z_expr.columns)
    for pathway, members in gene_sets.items():
        present = [g for g in members if g in genes]
        coverage = len(present) / len(members) if members else 0.0
        coverage_rows.append(
            {
                "pathway": pathway,
                "pathway_size": len(members),
                "genes_present": len(present),
                "coverage": coverage,
                "included": len(present) >= min_genes and coverage >= min_coverage,
            }
        )
        if len(present) >= min_genes and coverage >= min_coverage:
            if method == "median":
                scores[pathway] = z_expr[present].median(axis=1)
            elif method == "mean":
                scores[pathway] = z_expr[present].mean(axis=1)
            else:
                raise ValueError(f"Unsupported pathway scoring method: {method}")
    return pd.DataFrame(scores, index=z_expr.index), pd.DataFrame(coverage_rows)
