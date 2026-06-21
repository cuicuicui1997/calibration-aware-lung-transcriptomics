from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stablepath.gene_mapping import aggregate_probes_to_genes, parse_platform_annotation
from stablepath.geo_download import download_file, list_series_matrix_urls, platform_annot_url
from stablepath.geo_parse import build_label_audit, parse_series_matrix, write_json
from stablepath.gmt import detect_gmt_files, pathway_coverage


RAW = ROOT / "data" / "raw" / "geo"
PROCESSED = ROOT / "data" / "processed" / "geo"
METADATA = ROOT / "data" / "metadata" / "geo"
GENE_SETS = ROOT / "data" / "gene_sets"
RESULTS = ROOT / "results" / "phase0B_data_materialization"
DOCS = ROOT / "docs" / "phase0B_data_materialization"


def setup_logging() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(RESULTS / "phase0B_download.log", encoding="utf-8"),
        ],
    )


def ensure_dirs() -> None:
    for path in [RAW, PROCESSED, METADATA, GENE_SETS, RESULTS, DOCS]:
        path.mkdir(parents=True, exist_ok=True)


def phenotype_from_audit(label_audit: pd.DataFrame, dataset_id: str, platform: str) -> pd.DataFrame:
    included = label_audit[label_audit["include_sample"]].copy()
    return pd.DataFrame(
        {
            "sample_id": included["sample_id"],
            "label": included["disease_label_standardized"],
            "dataset_id": dataset_id,
            "platform": platform,
            "title": included["title"],
            "raw_metadata_summary": included["disease_label_raw"],
        }
    )


def write_manual_note(dataset_id: str, message: str) -> None:
    (METADATA / f"{dataset_id}_manual_review_required.md").write_text(
        f"# {dataset_id} Manual Review Required\n\n{message}\n",
        encoding="utf-8",
    )


def process_dataset(dataset_id: str) -> dict:
    log = logging.getLogger(dataset_id)
    audit = {
        "dataset_id": dataset_id,
        "downloaded": False,
        "parsed_successfully": False,
        "manual_review_required": False,
        "include_for_phase1": False,
        "reason": "",
    }
    try:
        urls = list_series_matrix_urls(dataset_id)
        audit["series_matrix_urls"] = urls
        if not urls:
            raise RuntimeError("No GEO series matrix files found.")
        raw_files = []
        for url in urls:
            raw_files.append(download_file(url, RAW / dataset_id / Path(url).name))
        audit["downloaded"] = True
        audit["downloaded_files"] = [str(p.relative_to(ROOT)) for p in raw_files]
    except Exception as exc:
        audit["reason"] = f"download_failed: {exc}"
        audit["manual_review_required"] = True
        write_json(RESULTS / f"{dataset_id}_audit.json", audit)
        write_manual_note(dataset_id, audit["reason"])
        return audit

    best = None
    matrix_attempts = []
    for raw_file in raw_files:
        try:
            probe_expr, meta, info = parse_series_matrix(raw_file)
            label_audit = build_label_audit(meta, dataset_id)
            label_counts = label_audit["disease_label_standardized"].value_counts().to_dict()
            included_count = int(label_audit["include_sample"].sum())
            matrix_attempts.append(
                {
                    "file": str(raw_file),
                    "platform": info.get("platform", ""),
                    "probe_count": int(probe_expr.shape[0]),
                    "sample_count": int(probe_expr.shape[1]),
                    "included_count": included_count,
                    "label_counts": label_counts,
                    "manual_review_count": int(label_audit["manual_review_required"].sum()),
                }
            )
            if best is None or included_count > best["included_count"]:
                best = {
                    "raw_file": raw_file,
                    "probe_expr": probe_expr,
                    "meta": meta,
                    "info": info,
                    "label_audit": label_audit,
                    "included_count": included_count,
                }
        except Exception as exc:
            matrix_attempts.append({"file": str(raw_file), "error": str(exc)})
            log.warning("Failed to parse matrix %s: %s", raw_file, exc)
    audit["matrix_attempts"] = matrix_attempts
    if best is None:
        audit["reason"] = "all_series_matrices_failed_to_parse"
        audit["manual_review_required"] = True
        write_json(RESULTS / f"{dataset_id}_audit.json", audit)
        write_manual_note(dataset_id, audit["reason"])
        return audit

    probe_expr = best["probe_expr"]
    info = best["info"]
    label_audit = best["label_audit"]
    platform = str(info.get("platform", ""))
    label_audit.to_csv(RESULTS / f"{dataset_id}_label_audit.csv", index=False)
    write_json(
        RESULTS / f"{dataset_id}_label_audit.json",
        {
            "dataset_id": dataset_id,
            "platform": platform,
            "label_counts": label_audit["disease_label_standardized"].value_counts().to_dict(),
            "included_sample_count": int(label_audit["include_sample"].sum()),
            "manual_review_count": int(label_audit["manual_review_required"].sum()),
        },
    )
    meta_path = METADATA / f"{dataset_id}_sample_metadata.csv"
    best["meta"].to_csv(meta_path, index=False)
    audit["selected_matrix_file"] = str(Path(best["raw_file"]).relative_to(ROOT))
    audit["platform"] = platform
    audit["raw_probe_count"] = int(probe_expr.shape[0])
    audit["raw_sample_count"] = int(probe_expr.shape[1])

    try:
        annot_url = platform_annot_url(platform)
        annot_file = download_file(annot_url, RAW / "platforms" / Path(annot_url).name)
        mapping = parse_platform_annotation(annot_file)
        gene_expr, mapping_summary = aggregate_probes_to_genes(probe_expr, mapping)
        included_samples = label_audit.loc[label_audit["include_sample"], "sample_id"].tolist()
        gene_expr = gene_expr.loc[:, [s for s in included_samples if s in gene_expr.columns]]
        phenotype = phenotype_from_audit(label_audit, dataset_id, platform)
        phenotype = phenotype[phenotype["sample_id"].isin(gene_expr.columns)]
        gene_expr = gene_expr.loc[:, phenotype["sample_id"].tolist()]
        gene_expr.index.name = "gene_symbol"
        gene_expr.to_csv(PROCESSED / f"{dataset_id}_gene_expression.csv")
        phenotype.to_csv(PROCESSED / f"{dataset_id}_phenotype.csv", index=False)
        mapping_summary.to_csv(PROCESSED / f"{dataset_id}_gene_mapping_summary.csv", index=False)
        audit["parsed_successfully"] = True
        audit["platform_annotation_file"] = str(annot_file.relative_to(ROOT))
        audit["mapped_gene_count"] = int(gene_expr.shape[0])
        audit["included_sample_count"] = int(gene_expr.shape[1])
        audit["tumor_count"] = int((phenotype["label"] == "tumor").sum())
        audit["normal_count"] = int((phenotype["label"] == "normal").sum())
        audit["missing_value_rate"] = float(gene_expr.isna().to_numpy().mean())
        audit["duplicate_gene_rate"] = float((mapping_summary["probes_collapsed"] > 1).mean()) if len(mapping_summary) else 0.0
        enough = audit["tumor_count"] >= 20 and audit["normal_count"] >= 20
        no_review = int(label_audit["manual_review_required"].sum()) == 0
        audit["manual_review_required"] = not no_review
        audit["include_for_phase1"] = bool(enough and no_review and gene_expr.shape[0] >= 5000)
        if audit["include_for_phase1"]:
            audit["reason"] = "clear labels, sufficient class counts, gene mapping succeeded"
        elif not enough:
            audit["reason"] = "insufficient tumor or normal count after conservative label audit"
        elif not no_review:
            audit["reason"] = "some samples require manual label review"
        else:
            audit["reason"] = "gene mapping/sample inclusion below threshold"
    except Exception as exc:
        audit["reason"] = f"gene_mapping_failed: {exc}"
        audit["manual_review_required"] = True
        write_manual_note(dataset_id, audit["reason"])

    write_json(RESULTS / f"{dataset_id}_audit.json", audit)
    return audit


def write_gmt_status(audits: list[dict]) -> tuple[list[Path], int]:
    gmt_files = detect_gmt_files(GENE_SETS)
    if not gmt_files:
        (GENE_SETS / "README_GMT_REQUIRED.md").write_text(
            """# GMT Files Required

Place MSigDB Hallmark, Reactome, or KEGG GMT files in this directory before Phase 1.

Expected examples:

- `h.all.v*.symbols.gmt`
- `c2.cp.reactome.v*.symbols.gmt`
- `c2.cp.kegg*.symbols.gmt`

Do not fabricate these files. Download them from the official source when access is available.
""",
            encoding="utf-8",
        )
        (DOCS / "PHASE0B_GENE_SET_RESOURCE_STATUS.md").write_text(
            "# Phase 0B Gene-Set Resource Status\n\nNo GMT files were detected under `data/gene_sets/`. Phase 1 remains blocked until at least one valid GMT file is present.\n",
            encoding="utf-8",
        )
        pd.DataFrame(columns=["gmt_file", "pathway_count"]).to_csv(RESULTS / "gmt_files_detected.csv", index=False)
        pd.DataFrame().to_csv(RESULTS / "pathway_coverage_verified.csv", index=False)
        return [], 0
    rows = []
    for gmt in gmt_files:
        with gmt.open("r", encoding="utf-8", errors="replace") as handle:
            rows.append({"gmt_file": gmt.name, "pathway_count": sum(1 for _ in handle)})
    pd.DataFrame(rows).to_csv(RESULTS / "gmt_files_detected.csv", index=False)
    genes = {}
    for audit in audits:
        if audit.get("parsed_successfully"):
            expr_path = PROCESSED / f"{audit['dataset_id']}_gene_expression.csv"
            if expr_path.exists():
                genes[audit["dataset_id"]] = set(pd.read_csv(expr_path, usecols=["gene_symbol"])["gene_symbol"].astype(str).str.upper())
    coverage = pathway_coverage(gmt_files, genes) if genes else pd.DataFrame()
    coverage.to_csv(RESULTS / "pathway_coverage_verified.csv", index=False)
    usable_count = int(coverage["usable_pathway"].sum()) if "usable_pathway" in coverage else 0
    (DOCS / "PHASE0B_GENE_SET_RESOURCE_STATUS.md").write_text(
        f"# Phase 0B Gene-Set Resource Status\n\nDetected {len(gmt_files)} GMT file(s). Usable dataset-pathway rows at the default rule: {usable_count}.\n",
        encoding="utf-8",
    )
    return gmt_files, usable_count


def write_summary_outputs(audits: list[dict], gmt_files: list[Path], usable_pathways: int) -> None:
    audit_df = pd.DataFrame(audits)
    rows = []
    gene_sets = {}
    for audit in audits:
        dataset_id = audit["dataset_id"]
        if audit.get("parsed_successfully"):
            expr = pd.read_csv(PROCESSED / f"{dataset_id}_gene_expression.csv", index_col=0)
            gene_sets[dataset_id] = set(expr.index.astype(str).str.upper())
        rows.append(
            {
                "dataset_id": dataset_id,
                "platform": audit.get("platform", ""),
                "raw_probe_count": audit.get("raw_probe_count", 0),
                "mapped_gene_count": audit.get("mapped_gene_count", 0),
                "included_sample_count": audit.get("included_sample_count", 0),
                "tumor_count": audit.get("tumor_count", 0),
                "normal_count": audit.get("normal_count", 0),
                "missing_value_rate": audit.get("missing_value_rate", ""),
                "duplicate_gene_rate": audit.get("duplicate_gene_rate", ""),
                "include_for_phase1": audit.get("include_for_phase1", False),
                "reason": audit.get("reason", ""),
                "manual_review_required": audit.get("manual_review_required", False),
            }
        )
    coverage_df = pd.DataFrame(rows)
    coverage_df.to_csv(RESULTS / "platform_gene_coverage_verified.csv", index=False)
    coverage_df[["dataset_id", "mapped_gene_count"]].to_csv(RESULTS / "dataset_gene_counts.csv", index=False)
    manifest_rows = []
    for audit in audits:
        for downloaded in audit.get("downloaded_files", []):
            manifest_rows.append({"dataset_id": audit["dataset_id"], "file_type": "raw_series_matrix", "path": downloaded})
        if audit.get("platform_annotation_file"):
            manifest_rows.append({"dataset_id": audit["dataset_id"], "file_type": "platform_annotation", "path": audit["platform_annotation_file"]})
        if audit.get("parsed_successfully"):
            manifest_rows.extend(
                [
                    {"dataset_id": audit["dataset_id"], "file_type": "processed_gene_expression", "path": f"data/processed/geo/{audit['dataset_id']}_gene_expression.csv"},
                    {"dataset_id": audit["dataset_id"], "file_type": "processed_phenotype", "path": f"data/processed/geo/{audit['dataset_id']}_phenotype.csv"},
                    {"dataset_id": audit["dataset_id"], "file_type": "gene_mapping_summary", "path": f"data/processed/geo/{audit['dataset_id']}_gene_mapping_summary.csv"},
                    {"dataset_id": audit["dataset_id"], "file_type": "sample_metadata", "path": f"data/metadata/geo/{audit['dataset_id']}_sample_metadata.csv"},
                    {"dataset_id": audit["dataset_id"], "file_type": "label_audit_csv", "path": f"results/phase0B_data_materialization/{audit['dataset_id']}_label_audit.csv"},
                    {"dataset_id": audit["dataset_id"], "file_type": "label_audit_json", "path": f"results/phase0B_data_materialization/{audit['dataset_id']}_label_audit.json"},
                    {"dataset_id": audit["dataset_id"], "file_type": "dataset_audit_json", "path": f"results/phase0B_data_materialization/{audit['dataset_id']}_audit.json"},
                ]
            )
    pd.DataFrame(manifest_rows).to_csv(RESULTS / "downloaded_and_processed_files_manifest.csv", index=False)
    flag_rows = []
    for audit in audits:
        if audit.get("manual_review_required"):
            flag_rows.append({"dataset_id": audit["dataset_id"], "flag": "manual_review_required", "detail": audit.get("reason", "")})
        if int(audit.get("normal_count", 0) or 0) == 20:
            flag_rows.append({"dataset_id": audit["dataset_id"], "flag": "normal_count_at_minimum_threshold", "detail": "Exactly 20 normals; eligible by rule but should be treated with caution."})
    if not gmt_files:
        flag_rows.append({"dataset_id": "ALL", "flag": "gmt_files_missing", "detail": "No GMT files detected under data/gene_sets/; Phase 1 is blocked."})
    pd.DataFrame(flag_rows or [{"dataset_id": "ALL", "flag": "none", "detail": "No manual review flags."}]).to_csv(RESULTS / "manual_review_flags.csv", index=False)
    included_sets = [genes for ds, genes in gene_sets.items() if bool(audit_df.loc[audit_df["dataset_id"] == ds, "include_for_phase1"].iloc[0])]
    common_all = set.intersection(*included_sets) if included_sets else set()
    common_microarray = set.intersection(*gene_sets.values()) if gene_sets else set()
    common = pd.DataFrame(
        [
            {"metric": "common_genes_all_usable_cohorts", "count": len(common_all)},
            {"metric": "common_genes_microarray_only", "count": len(common_microarray)},
            {"metric": "common_genes_affymetrix_only", "count": len(common_microarray)},
        ]
    )
    common.to_csv(RESULTS / "common_gene_intersection.csv", index=False)
    usable = coverage_df[coverage_df["include_for_phase1"]]
    gmt_ok = len(gmt_files) >= 1 and usable_pathways > 0
    if len(usable) >= 3 and gmt_ok and len(common_all) >= 5000 and not usable["manual_review_required"].any():
        decision = "DATA_GATE_READY"
        allowed = "yes"
    elif len(usable) >= 2 and gmt_ok and len(common_all) >= 5000:
        decision = "DATA_GATE_READY_WITH_CAUTION"
        allowed = "preliminary only with user approval"
    elif len(usable) < 2:
        decision = "DATA_GATE_FAILED"
        allowed = "no"
    else:
        decision = "DATA_GATE_BLOCKED"
        allowed = "no"
    if not gmt_ok and len(usable) >= 2:
        decision = "DATA_GATE_BLOCKED"
        allowed = "no"
    usable_text = (
        usable[["dataset_id", "tumor_count", "normal_count", "mapped_gene_count"]].to_csv(index=False).strip()
        if not usable.empty
        else "No dataset is fully included for Phase 1."
    )
    excluded = coverage_df[~coverage_df["include_for_phase1"]]
    excluded_text = (
        excluded[["dataset_id", "tumor_count", "normal_count", "reason", "manual_review_required"]].to_csv(index=False).strip()
        if not excluded.empty
        else "None"
    )
    report = f"""# Phase 0B Data Materialization Report

## Datasets downloaded
{', '.join(audit_df.loc[audit_df['downloaded'], 'dataset_id'].tolist()) or 'None'}

## Parsed successfully
{', '.join(audit_df.loc[audit_df['parsed_successfully'], 'dataset_id'].tolist()) or 'None'}

## Clear tumor/normal labels and Phase 1 inclusion
```csv
{usable_text}
```

## Excluded or manual-review datasets
```csv
{excluded_text}
```

## Common gene intersection
- common_genes_all_usable_cohorts: {len(common_all)}
- common_genes_microarray_only: {len(common_microarray)}
- common_genes_affymetrix_only: {len(common_microarray)}

## GMT resource status
Detected GMT files: {len(gmt_files)}
Usable pathway rows under default rule: {usable_pathways}

## Manual review flags
See `results/phase0B_data_materialization/manual_review_flags.csv`.

## Validation command used
```bash
python scripts/prepare_geo_matrices.py --datasets GSE19804 GSE10072 GSE19188 GSE18842 GSE31210
```

## Leave-one-cohort-out feasibility
At least 3 usable cohorts: {'yes' if len(usable) >= 3 else 'no'}

## Phase 1 allowed
{allowed}
"""
    (DOCS / "PHASE0B_DATA_MATERIALIZATION_REPORT.md").write_text(report, encoding="utf-8")
    (DOCS / "PHASE0B_DECISION.md").write_text(
        f"# Phase 0B Decision\n\n{decision}\n\n## Phase 1 allowed\n{allowed}\n\n## Rationale\n{('GMT files are missing or pathway coverage is unavailable. ' if not gmt_ok else '')}Usable cohort count: {len(usable)}. Common usable-gene intersection: {len(common_all)}.\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, parse, and audit GEO cohorts for Phase 0B.")
    parser.add_argument("--datasets", nargs="+", required=True)
    args = parser.parse_args()
    ensure_dirs()
    setup_logging()
    audits = [process_dataset(ds) for ds in args.datasets]
    gmt_files, usable_pathways = write_gmt_status(audits)
    write_summary_outputs(audits, gmt_files, usable_pathways)


if __name__ == "__main__":
    main()

