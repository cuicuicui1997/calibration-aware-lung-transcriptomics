from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stablepath.metrics import metrics_row, threshold_transfer_gap, youden_threshold
from stablepath.pathway_scoring import score_pathways
from stablepath.preprocessing import TrainOnlyZScaler
from stablepath.stability import compute_pathway_stability


def main() -> None:
    out_dir = ROOT / "results" / "phase0_5_implementation_verification"
    doc_dir = ROOT / "docs" / "phase0_5_implementation_verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)
    expr = pd.DataFrame(
        {"G1": [0, 1, 0, 1, 9, 10], "G2": [1, 2, 1, 2, 8, 9], "G3": [5, 5, 6, 6, 7, 7]},
        index=[f"s{i}" for i in range(6)],
    )
    labels = pd.Series([0, 1, 0, 1, 0, 1], index=expr.index)
    cohorts = pd.Series(["A", "A", "B", "B", "TARGET", "TARGET"], index=expr.index)
    train = cohorts != "TARGET"
    scaler = TrainOnlyZScaler().fit(expr.loc[train], cohorts.loc[train])
    z_train = scaler.transform(expr.loc[train])
    scores, _ = score_pathways(z_train, {"P_SIGNAL": ["G1", "G2"], "P_MISSING": ["G9"]}, min_genes=2)
    stability = compute_pathway_stability(scores, labels.loc[train], cohorts.loc[train])
    train_prob = pd.Series([0.1, 0.9, 0.2, 0.8], index=expr.index[train])
    threshold, _ = youden_threshold(labels.loc[train], train_prob)
    target_prob = pd.Series([0.4, 0.7], index=expr.index[~train])
    row = metrics_row(labels.loc[~train], target_prob, threshold).to_frame().T
    row["pathways_scored"] = scores.shape[1]
    row["stability_rows"] = len(stability)
    for k, v in threshold_transfer_gap(labels.loc[~train], target_prob, threshold).items():
        row[k] = v
    row.to_csv(out_dir / "toy_dataset_results.csv", index=False)
    (doc_dir / "PHASE0_5_VERIFICATION_REPORT.md").write_text(
        """# Phase 0.5 Implementation Verification Report

Toy-data verification artifacts were generated. The formal gate is:

```bash
python -m compileall src scripts tests
python -m pytest tests
```

The tests cover train-only scaler fitting, target exclusion from leakage-sensitive operations, pathway scoring, stability calculation, threshold-transfer gap, missing genes, and small-sample edge cases.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

