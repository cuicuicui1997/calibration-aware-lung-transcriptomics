from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "phase0_dataset_audit"
DOCS = ROOT / "docs" / "phase0_dataset_audit"


DATASETS = [
    {
        "dataset_id": "GSE19804",
        "cancer_type": "lung adenocarcinoma",
        "disease_scope": "paired tumor and normal lung tissues, non-smoking female cohort",
        "platform": "GPL570 Affymetrix Human Genome U133 Plus 2.0",
        "total_samples": 120,
        "tumor_samples": 60,
        "normal_samples": 60,
        "processed_matrix_available": "yes",
        "raw_data_available": "yes",
        "gene_symbol_mapping_available": "yes",
        "estimated_gene_count": 20000,
        "estimated_common_gene_count": "pending_matrix_download",
        "pathway_coverage_rate": "pending_gene_sets",
        "stage_available": "partial",
        "smoking_status_available": "yes",
        "survival_available": "unclear",
        "include_or_exclude": "include_candidate",
        "reason": "Balanced tumor-normal cohort on GPL570; known starting cohort.",
    },
    {
        "dataset_id": "GSE10072",
        "cancer_type": "lung adenocarcinoma",
        "disease_scope": "tumor and non-tumor lung tissue with smoking-related annotations",
        "platform": "GPL96/GPL570 family; verify exact sample-platform mapping before modeling",
        "total_samples": 135,
        "tumor_samples": "approximately_58_to_60",
        "normal_samples": "approximately_58_to_75",
        "processed_matrix_available": "yes",
        "raw_data_available": "yes",
        "gene_symbol_mapping_available": "yes",
        "estimated_gene_count": 12000,
        "estimated_common_gene_count": "pending_matrix_download",
        "pathway_coverage_rate": "pending_gene_sets",
        "stage_available": "yes",
        "smoking_status_available": "yes",
        "survival_available": "yes",
        "include_or_exclude": "include_candidate",
        "reason": "Known starting cohort with sufficient normalized arrays, but class labels and platform subset must be verified.",
    },
    {
        "dataset_id": "GSE19188",
        "cancer_type": "NSCLC / lung cancer",
        "disease_scope": "tumor and adjacent normal lung tissues",
        "platform": "GPL570 Affymetrix Human Genome U133 Plus 2.0",
        "total_samples": 156,
        "tumor_samples": 91,
        "normal_samples": 65,
        "processed_matrix_available": "yes",
        "raw_data_available": "yes",
        "gene_symbol_mapping_available": "yes",
        "estimated_gene_count": 20000,
        "estimated_common_gene_count": "pending_matrix_download",
        "pathway_coverage_rate": "pending_gene_sets",
        "stage_available": "yes",
        "smoking_status_available": "unclear",
        "survival_available": "yes",
        "include_or_exclude": "include_candidate",
        "reason": "Strong third cohort candidate on GPL570 with adequate tumor and normal counts.",
    },
    {
        "dataset_id": "GSE18842",
        "cancer_type": "lung cancer",
        "disease_scope": "tumor and control lung samples",
        "platform": "GPL570 Affymetrix Human Genome U133 Plus 2.0",
        "total_samples": 91,
        "tumor_samples": 46,
        "normal_samples": 45,
        "processed_matrix_available": "yes",
        "raw_data_available": "yes",
        "gene_symbol_mapping_available": "yes",
        "estimated_gene_count": 20000,
        "estimated_common_gene_count": "pending_matrix_download",
        "pathway_coverage_rate": "pending_gene_sets",
        "stage_available": "unclear",
        "smoking_status_available": "unclear",
        "survival_available": "unclear",
        "include_or_exclude": "include_candidate",
        "reason": "Adequate balanced GPL570 cohort reported in lung cancer GEO reuse literature; verify labels from GEO before Phase 1.",
    },
    {
        "dataset_id": "GSE31210",
        "cancer_type": "lung adenocarcinoma",
        "disease_scope": "pathological stage I-II lung adenocarcinoma with normal controls in derivative reports",
        "platform": "GPL570 Affymetrix Human Genome U133 Plus 2.0",
        "total_samples": 246,
        "tumor_samples": 226,
        "normal_samples": 20,
        "processed_matrix_available": "yes",
        "raw_data_available": "yes",
        "gene_symbol_mapping_available": "yes",
        "estimated_gene_count": 20000,
        "estimated_common_gene_count": "pending_matrix_download",
        "pathway_coverage_rate": "pending_gene_sets",
        "stage_available": "yes",
        "smoking_status_available": "yes",
        "survival_available": "yes",
        "include_or_exclude": "include_with_caution",
        "reason": "Large tumor count but only 20 normals; useful sensitivity cohort if labels and controls are confirmed.",
    },
    {
        "dataset_id": "GSE30219",
        "cancer_type": "lung cancer",
        "disease_scope": "tumor and non-tumoral lung samples",
        "platform": "GPL570 Affymetrix Human Genome U133 Plus 2.0",
        "total_samples": 307,
        "tumor_samples": 293,
        "normal_samples": 14,
        "processed_matrix_available": "yes",
        "raw_data_available": "yes",
        "gene_symbol_mapping_available": "yes",
        "estimated_gene_count": 20000,
        "estimated_common_gene_count": "pending_matrix_download",
        "pathway_coverage_rate": "pending_gene_sets",
        "stage_available": "yes",
        "smoking_status_available": "unclear",
        "survival_available": "yes",
        "include_or_exclude": "exclude_initial",
        "reason": "Normal sample count below preferred minimum; reserve only for sensitivity if needed.",
    },
]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(DATASETS)
    df.to_csv(RESULTS / "candidate_datasets.csv", index=False)
    df[df["include_or_exclude"].isin(["include_candidate", "include_with_caution"])].to_csv(RESULTS / "included_datasets.csv", index=False)
    df[df["include_or_exclude"].str.startswith("exclude")].to_csv(RESULTS / "excluded_datasets.csv", index=False)
    df[["dataset_id", "platform", "estimated_gene_count", "estimated_common_gene_count"]].to_csv(RESULTS / "platform_gene_coverage.csv", index=False)
    pd.DataFrame(
        [
            {
                "resource": "MSigDB Hallmark GMT",
                "status": "missing_manual_download_required",
                "expected_location": "data/gene_sets/",
                "pathway_coverage_rate": "not_computable_until_gmt_and_expression_matrices_exist",
            }
        ]
    ).to_csv(RESULTS / "pathway_coverage_summary.csv", index=False)
    df[["dataset_id", "total_samples", "tumor_samples", "normal_samples"]].to_csv(RESULTS / "class_balance_summary.csv", index=False)
    pd.DataFrame(
        [
            {"flag": "gene_sets_missing", "severity": "blocking_phase1", "detail": "Place Hallmark/KEGG/Reactome GMT under data/gene_sets/."},
            {"flag": "expression_matrices_not_downloaded", "severity": "blocking_phase1", "detail": "Cohort matrices must be downloaded and label-verified before modeling."},
            {"flag": "GSE10072_platform_mapping", "severity": "verify", "detail": "Confirm exact platform and sample inclusion before Phase 1."},
            {"flag": "GSE31210_normal_count", "severity": "caution", "detail": "Only 20 normals; use with caution."},
        ]
    ).to_csv(RESULTS / "data_quality_flags.csv", index=False)
    (DOCS / "PHASE0_DATASET_AUDIT.md").write_text(
        """# Phase 0 Dataset Audit

The audit identified enough public lung cancer tumor-normal microarray cohorts to justify implementation verification, but Phase 1 should not run until expression matrices, phenotype labels, and gene-set files are present locally.

## Included candidates
GSE19804, GSE10072, GSE19188, and GSE18842 are initial candidates. GSE31210 is included with caution because the normal count is only 20.

## Excluded initial candidate
GSE30219 is excluded from the initial minimum experiment because it has only 14 non-tumoral samples, below the preferred minimum.

## Pathway resources
MSigDB Hallmark is the preferred Phase 1 pathway resource. If MSigDB login is required, do not fake the file; manually place GMT files under `data/gene_sets/`. Scripts must report missing resources clearly.

## Phase 1 blockers
1. Local expression matrices are not yet present.
2. Local sample metadata and tumor-normal labels are not yet verified.
3. GMT pathway resources are not yet present.
""",
        encoding="utf-8",
    )
    (DOCS / "PHASE0_DECISION.md").write_text(
        """# Phase 0 Decision

READY_FOR_PHASE0_5_NOT_PHASE1

## Rationale
At least four plausible cohorts exist for a leakage-safe feasibility study, but local matrices, labels, and gene-set resources must be obtained before Phase 1. Proceed to implementation verification on toy data only.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

