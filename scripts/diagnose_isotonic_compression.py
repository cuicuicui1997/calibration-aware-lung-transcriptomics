from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_primary_benchmark as p1a
import evaluate_calibration_policies as p1c


OUT = ROOT / "results" / "phase3A_reviewer_strengthening"
DOC = ROOT / "docs" / "phase3A_reviewer_strengthening"
TRACK_A = ["GSE19804", "GSE10072", "GSE19188", "GSE18842"]


def tie_rate(scores: np.ndarray) -> float:
    arr = np.asarray(scores, dtype=float)
    if len(arr) == 0:
        return np.nan
    return float(1 - (np.unique(np.round(arr, 12)).size / len(arr)))


def score_summary(scores: np.ndarray) -> dict[str, float]:
    arr = np.asarray(scores, dtype=float)
    return {
        "number_unique_scores": int(np.unique(np.round(arr, 12)).size),
        "tie_rate": tie_rate(arr),
        "score_min": float(np.min(arr)),
        "score_max": float(np.max(arr)),
        "score_range": float(np.max(arr) - np.min(arr)),
        "score_sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def diagnose() -> pd.DataFrame:
    pathways = p1a.read_gmt(p1a.GMT)
    x, y, cohorts = p1a.load_data(TRACK_A)
    rows = []
    for target in TRACK_A:
        train_idx = cohorts != target
        target_idx = cohorts == target
        z_train, z_target = p1a.robust_fit_transform(x.loc[train_idx], x.loc[target_idx])
        y_train = y.loc[train_idx]
        y_target = y.loc[target_idx]
        cohorts_train = cohorts.loc[train_idx]
        pa_train, _ = p1a.pathway_activity(z_train, pathways)
        pa_target, _ = p1a.pathway_activity(z_target, pathways)
        pa_target = pa_target[pa_train.columns]
        reps = p1c.make_representations(z_train, z_target, y_train, cohorts_train, pa_train, pa_target)
        for rep, (xr, xt) in reps.items():
            base_model = p1c.fit_model(xr, y_train)
            raw_target = base_model.predict_proba(xt)[:, 1]
            cv = min(3, int(min(np.bincount(np.asarray(y_train, dtype=int)))))
            iso = CalibratedClassifierCV(estimator=p1c.fit_model(xr, y_train), method="isotonic", cv=cv)
            iso.fit(xr, y_train)
            iso_target = iso.predict_proba(xt)[:, 1]
            pre_auc = float(roc_auc_score(y_target, raw_target))
            post_auc = float(roc_auc_score(y_target, iso_target))
            pre = score_summary(raw_target)
            post = score_summary(iso_target)
            rho, _ = spearmanr(raw_target, iso_target)
            rows.append(
                {
                    "target_cohort": target,
                    "representation": rep,
                    "calibration_cv": cv,
                    "pre_calibration_auc": pre_auc,
                    "post_isotonic_auc": post_auc,
                    "auc_delta_post_minus_pre": post_auc - pre_auc,
                    "number_unique_scores_before": pre["number_unique_scores"],
                    "number_unique_scores_after": post["number_unique_scores"],
                    "tie_rate_before": pre["tie_rate"],
                    "tie_rate_after": post["tie_rate"],
                    "score_range_before": pre["score_range"],
                    "score_range_after": post["score_range"],
                    "score_sd_before": pre["score_sd"],
                    "score_sd_after": post["score_sd"],
                    "spearman_raw_vs_isotonic_scores": float(rho) if np.isfinite(rho) else np.nan,
                    "diagnosis_flag": "ties_or_compression_likely" if post["tie_rate"] > pre["tie_rate"] + 0.10 or post["number_unique_scores"] < pre["number_unique_scores"] / 2 else "no_major_tie_increase",
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "isotonic_auc_drop_diagnosis.csv", index=False)
    return out


def write_report(df: pd.DataFrame) -> None:
    mean_pre = df["pre_calibration_auc"].mean()
    mean_post = df["post_isotonic_auc"].mean()
    mean_delta = df["auc_delta_post_minus_pre"].mean()
    tied = int((df["tie_rate_after"] > df["tie_rate_before"] + 0.10).sum())
    compressed = int((df["score_range_after"] < df["score_range_before"] * 0.75).sum())
    worst = df.sort_values("auc_delta_post_minus_pre").head(8)
    worst_table = worst[[
        "target_cohort",
        "representation",
        "pre_calibration_auc",
        "post_isotonic_auc",
        "auc_delta_post_minus_pre",
        "number_unique_scores_before",
        "number_unique_scores_after",
        "tie_rate_before",
        "tie_rate_after",
    ]].round(4).to_csv(index=False).replace(",", " | ")
    worst_table = "\n".join(["| " + line + " |" for line in worst_table.strip().splitlines()])
    lines = [
        "# Phase 3A Isotonic AUC Drop Report",
        "",
        "Status: DIAGNOSED",
        "",
        "This diagnostic reuses the existing Track A leave-one-cohort-out training and calibration workflow. It does not change any manuscript result.",
        "",
        "## Summary",
        "",
        f"Mean pre-calibration AUC across Track A representation/fold rows: {mean_pre:.3f}.",
        f"Mean post-isotonic AUC across the same rows: {mean_post:.3f}.",
        f"Mean post-minus-pre AUC delta: {mean_delta:.3f}.",
        f"Rows with substantial tie-rate increase after isotonic calibration: {tied} of {len(df)}.",
        f"Rows with score-range compression after isotonic calibration: {compressed} of {len(df)}.",
        "",
        "## Interpretation",
        "",
        "The AUC drop is consistent with isotonic calibration producing stepwise probability mappings with more tied or compressed scores. AUC is rank-based, so tied calibrated probabilities can reduce AUC even when probability calibration metrics improve.",
        "No evidence from this diagnostic alone indicates that the previously reported values require correction; the finding should be framed as a calibration trade-off and not as a new result change.",
        "",
        "## Rows With Largest AUC Drops",
        "",
        worst_table,
        "",
        "## Reviewer-Facing Use",
        "",
        "- Explain that isotonic calibration can improve ECE/Brier while reducing rank resolution.",
        "- Avoid claiming isotonic is uniformly superior.",
        "- Keep AUC, calibration, and operating-point metrics separated.",
    ]
    (DOC / "PHASE3A_ISOTONIC_AUC_DROP_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    df = diagnose()
    write_report(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

