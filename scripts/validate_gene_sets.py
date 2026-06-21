from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stablepath.gmt import detect_gmt_files
from stablepath.pathway_scoring import read_gmt


DATASETS = ["GSE19804", "GSE10072", "GSE19188", "GSE18842", "GSE31210"]
GENE_SETS = ROOT / "data" / "gene_sets"
PROCESSED = ROOT / "data" / "processed" / "geo"
RESULTS = ROOT / "results" / "phase0C_gmt_validation"
DOCS = ROOT / "docs" / "phase0C_gmt_validation"

BIOLOGY_RULES = {
    "ECM_extracellular_matrix": ["EXTRACELLULAR_MATRIX", "ECM"],
    "EMT": ["EPITHELIAL_MESENCHYMAL_TRANSITION"],
    "TGF_beta": ["TGF_BETA", "TGFB"],
    "collagen_stromal_CAF": ["COLLAGEN", "STROMA", "STROMAL", "FIBROBLAST", "CAF"],
    "cell_cycle_proliferation": ["E2F_TARGETS", "G2M_CHECKPOINT", "MITOTIC", "MYC_TARGETS", "CELL_CYCLE"],
    "immune_inflammatory": ["INFLAMMATORY_RESPONSE", "INTERFERON", "ALLOGRAFT_REJECTION", "COMPLEMENT", "IL6_JAK_STAT3", "TNFA_SIGNALING"],
    "metabolism": ["GLYCOLYSIS", "OXIDATIVE_PHOSPHORYLATION", "FATTY_ACID", "BILE_ACID", "CHOLESTEROL", "ADIPOGENESIS", "HEME_METABOLISM", "XENOBIOTIC"],
}

GENE_CONTENT_RULES = {
    "ECM_extracellular_matrix": ["COL1A1", "COL1A2", "COL3A1", "COL4A1", "COL5A1", "FN1", "LAMA1", "LAMB1", "MMP2", "MMP9", "SPARC", "VIM"],
    "collagen_stromal_CAF": ["COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL11A1", "ACTA2", "FAP", "PDGFRB", "TAGLN", "THY1"],
}


def load_dataset_genes() -> dict[str, set[str]]:
    genes = {}
    for dataset_id in DATASETS:
        path = PROCESSED / f"{dataset_id}_gene_expression.csv"
        if path.exists():
            genes[dataset_id] = set(pd.read_csv(path, usecols=["gene_symbol"])["gene_symbol"].astype(str).str.upper())
    return genes


def looks_like_human_symbols(pathways: dict[str, list[str]]) -> tuple[bool, str]:
    all_genes = [g for members in pathways.values() for g in members]
    if not all_genes:
        return False, "no genes found"
    sample = [g for g in all_genes[: min(1000, len(all_genes))] if g]
    uppercase_or_symbolish = sum(1 for g in sample if g.upper() == g and not g.startswith(("ENSG", "NM_")))
    rate = uppercase_or_symbolish / max(len(sample), 1)
    return rate >= 0.80, f"{rate:.3f} sampled genes are uppercase human-symbol-like identifiers"


def classify_biology(pathway_name: str, members: list[str]) -> list[str]:
    name = pathway_name.upper()
    hits = []
    for category, terms in BIOLOGY_RULES.items():
        if any(term in name for term in terms):
            hits.append(category)
    member_set = {m.upper() for m in members}
    for category, marker_genes in GENE_CONTENT_RULES.items():
        if category not in hits and len(member_set.intersection(marker_genes)) >= 2:
            hits.append(category)
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate GMT pathway resources for Phase 0C.")
    parser.add_argument("--min-genes", type=int, default=10)
    parser.add_argument("--min-coverage", type=float, default=0.30)
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    dataset_genes = load_dataset_genes()
    common_genes = set.intersection(*dataset_genes.values()) if dataset_genes else set()
    gmt_files = detect_gmt_files(GENE_SETS)

    detected_rows = []
    coverage_rows = []
    common_rows = []
    summary_rows = []
    biology_rows = []
    parsing_errors = []

    for gmt in gmt_files:
        try:
            pathways = read_gmt(gmt)
            is_human, human_reason = looks_like_human_symbols(pathways)
        except Exception as exc:
            parsing_errors.append({"gmt_file": gmt.name, "error": str(exc)})
            continue
        is_hallmark = gmt.name.lower().startswith("h.all.") or all(name.startswith("HALLMARK_") for name in pathways)
        detected_rows.append(
            {
                "gmt_file": gmt.name,
                "pathway_count": len(pathways),
                "is_hallmark": is_hallmark,
                "human_gene_symbol_like": is_human,
                "human_symbol_check": human_reason,
            }
        )
        usable_common = 0
        for pathway_name, members in pathways.items():
            members_upper = [m.upper() for m in members]
            members_set = set(members_upper)
            common_present = members_set & common_genes
            common_coverage = len(common_present) / len(members_upper) if members_upper else 0.0
            usable = len(common_present) >= args.min_genes and common_coverage >= args.min_coverage
            usable_common += int(usable)
            common_rows.append(
                {
                    "gmt_file": gmt.name,
                    "pathway_name": pathway_name,
                    "pathway_size_original": len(members_upper),
                    "pathway_size_after_common_gene_intersection": len(common_present),
                    "coverage_rate": common_coverage,
                    "usable_pathway": usable,
                    "reason": "passes default rule" if usable else "below minimum 10 common genes or 0.30 coverage",
                }
            )
            for dataset_id, genes in dataset_genes.items():
                present = members_set & genes
                coverage_rows.append(
                    {
                        "gmt_file": gmt.name,
                        "dataset_id": dataset_id,
                        "pathway_name": pathway_name,
                        "pathway_size_original": len(members_upper),
                        "pathway_size_after_dataset_intersection": len(present),
                        "pathway_size_after_common_gene_intersection": len(common_present),
                        "coverage_rate": len(present) / len(members_upper) if members_upper else 0.0,
                        "coverage_rate_common_genes": common_coverage,
                        "usable_pathway_by_common_rule": usable,
                    }
                )
            categories = classify_biology(pathway_name, members_upper)
            if categories:
                biology_rows.append(
                    {
                        "gmt_file": gmt.name,
                        "pathway_name": pathway_name,
                        "biology_category": ";".join(categories),
                        "pathway_size_original": len(members_upper),
                        "pathway_size_after_common_gene_intersection": len(common_present),
                        "coverage_rate": common_coverage,
                        "usable_pathway": usable,
                    }
                )
        summary_rows.append(
            {
                "gmt_file": gmt.name,
                "pathway_count": len(pathways),
                "usable_pathway_count": usable_common,
                "default_min_genes_after_common_intersection": args.min_genes,
                "default_min_coverage_rate": args.min_coverage,
                "is_hallmark": is_hallmark,
                "human_gene_symbol_like": is_human,
            }
        )

    detected = pd.DataFrame(detected_rows)
    coverage = pd.DataFrame(coverage_rows)
    common = pd.DataFrame(common_rows)
    summary = pd.DataFrame(summary_rows)
    biology = pd.DataFrame(biology_rows)
    detected.to_csv(RESULTS / "gmt_files_detected.csv", index=False)
    coverage.to_csv(RESULTS / "pathway_coverage_by_dataset.csv", index=False)
    common.to_csv(RESULTS / "pathway_coverage_common_genes.csv", index=False)
    summary.to_csv(RESULTS / "usable_pathways_summary.csv", index=False)
    biology.to_csv(RESULTS / "hallmark_biology_flags.csv", index=False)
    if parsing_errors:
        pd.DataFrame(parsing_errors).to_csv(RESULTS / "gmt_parsing_errors.csv", index=False)

    hallmark = summary[summary["is_hallmark"]] if not summary.empty else pd.DataFrame()
    hallmark_usable = int(hallmark["usable_pathway_count"].max()) if not hallmark.empty else 0
    valid_gmt = not summary.empty and bool(summary["human_gene_symbol_like"].all())
    all_five = len(dataset_genes) == 5
    coverage_ok = False
    if not coverage.empty:
        usable_by_dataset = coverage[coverage["usable_pathway_by_common_rule"]].groupby("dataset_id")["pathway_name"].nunique()
        coverage_ok = all(usable_by_dataset.get(ds, 0) >= hallmark_usable for ds in DATASETS)
    if not gmt_files or parsing_errors or not valid_gmt or hallmark_usable < 30:
        decision = "DATA_GATE_BLOCKED"
        allowed = "no"
    elif hallmark_usable >= 40 and coverage_ok and all_five:
        decision = "DATA_GATE_READY_WITH_CAUTION"
        allowed = "yes, after explicit user approval"
        # GSE31210 has exactly 20 normal samples, so keep the required caution visible.
    elif hallmark_usable >= 30 and all_five:
        decision = "DATA_GATE_READY_WITH_CAUTION"
        allowed = "yes, after explicit user approval"
    else:
        decision = "DATA_GATE_FAILED"
        allowed = "no"

    category_summary = (
        biology.groupby("biology_category")["pathway_name"].nunique().reset_index(name="pathway_count").to_csv(index=False).strip()
        if not biology.empty
        else "No requested biology categories detected."
    )
    report = f"""# Phase 0C GMT Validation Report

## Detected GMT files
```csv
{detected.to_csv(index=False).strip() if not detected.empty else 'No GMT files detected.'}
```

## Usable pathway summary
```csv
{summary.to_csv(index=False).strip() if not summary.empty else 'No usable GMT summary.'}
```

## Cohort gene context
- datasets loaded: {len(dataset_genes)}
- common genes across loaded cohorts: {len(common_genes)}
- default usable pathway rule: at least {args.min_genes} genes after common-gene intersection and coverage rate >= {args.min_coverage}

## Biology flags
```csv
{category_summary}
```

## Cautions
- GSE31210 has exactly 20 normal samples and should be reported as a class-size caution.
- Pathway coverage filtering here is label-free and uses only gene overlap.

## Phase 1 status
{allowed}
"""
    (DOCS / "PHASE0C_GMT_VALIDATION_REPORT.md").write_text(report, encoding="utf-8")
    (DOCS / "PHASE0C_DECISION.md").write_text(
        f"""# Phase 0C Decision

{decision}

## Phase 1 allowed
{allowed}

## Rationale
Detected GMT files: {len(gmt_files)}. Hallmark usable pathway count: {hallmark_usable}. Common gene count: {len(common_genes)}. Five-cohort leave-one-cohort-out validation is feasible from a data-resource perspective, with GSE31210 class-size caution.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

