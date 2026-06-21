from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    raw = ROOT / "data" / "raw"
    gene_sets = list((ROOT / "data" / "gene_sets").glob("*.gmt"))
    matrices = list(raw.glob("*.csv")) + list(raw.glob("*.tsv"))
    out = ROOT / "docs" / "phase1_minimum_experiment"
    out.mkdir(parents=True, exist_ok=True)
    if not gene_sets or len(matrices) < 2:
        (out / "PHASE1_MINIMUM_EXPERIMENT_REPORT.md").write_text(
            """# Phase 1 Minimum Experiment Report

Phase 1 was not run.

## Blocking reason
Local expression matrices and/or GMT gene-set files are missing. This is intentional: the project must not fabricate pathway resources or results.
""",
            encoding="utf-8",
        )
        (out / "PHASE1_DECISION.md").write_text(
            """# Phase 1 Decision

NO_GO_REDESIGN

## Rationale
This is not a scientific negative result. It is an execution gate: real expression matrices, verified labels, and pathway GMT resources are missing, so the minimum experiment cannot yet test the hypothesis.
""",
            encoding="utf-8",
        )
        return
    raise NotImplementedError("Phase 1 real-data runner is gated until matrices and metadata schemas are finalized.")


if __name__ == "__main__":
    main()

