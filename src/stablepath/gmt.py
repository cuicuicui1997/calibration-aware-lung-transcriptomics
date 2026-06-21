from __future__ import annotations

from pathlib import Path

import pandas as pd

from .pathway_scoring import read_gmt


def detect_gmt_files(gene_set_dir: str | Path) -> list[Path]:
    root = Path(gene_set_dir)
    patterns = ["h.all.v*.symbols.gmt", "c2.cp.reactome.v*.symbols.gmt", "c2.cp.kegg*.symbols.gmt", "*.gmt"]
    found: list[Path] = []
    for pattern in patterns:
        found.extend(root.glob(pattern))
    return sorted(set(found))


def pathway_coverage(gmt_files: list[Path], dataset_genes: dict[str, set[str]], min_genes: int = 10, min_coverage: float = 0.30) -> pd.DataFrame:
    rows = []
    for gmt in gmt_files:
        pathways = read_gmt(gmt)
        for dataset_id, genes in dataset_genes.items():
            for pathway_name, members in pathways.items():
                members_upper = [m.upper() for m in members]
                present = [g for g in members_upper if g in genes]
                coverage = len(present) / len(members_upper) if members_upper else 0.0
                usable = len(present) >= min_genes and coverage >= min_coverage
                rows.append(
                    {
                        "gmt_file": gmt.name,
                        "dataset_id": dataset_id,
                        "pathway_name": pathway_name,
                        "pathway_size_original": len(members_upper),
                        "pathway_size_after_gene_intersection": len(present),
                        "coverage_rate": coverage,
                        "usable_pathway": usable,
                        "reason": "passes minimum 10 genes and 0.30 coverage" if usable else "below minimum gene count or coverage",
                    }
                )
    return pd.DataFrame(rows)
