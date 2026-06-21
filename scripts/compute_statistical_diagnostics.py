from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3A_reviewer_strengthening"
DOC = ROOT / "docs" / "phase3A_reviewer_strengthening"
RNG = np.random.default_rng(20260620)


def bootstrap_ci(values, func=np.mean, n_boot: int = 5000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    if len(arr) == 1:
        val = float(func(arr))
        return val, val
    idx = RNG.integers(0, len(arr), size=(n_boot, len(arr)))
    boot = np.array([func(arr[i]) for i in idx])
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def bootstrap_corr_ci(x, y, kind: str, n_boot: int = 5000) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return np.nan, np.nan
    vals = []
    for _ in range(n_boot):
        idx = RNG.integers(0, len(x), len(x))
        xb, yb = x[idx], y[idx]
        if np.unique(xb).size < 2 or np.unique(yb).size < 2:
            continue
        vals.append(pearsonr(xb, yb).statistic if kind == "pearson" else spearmanr(xb, yb).statistic)
    if not vals:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_permutation_p(deltas, n_perm: int = 10000) -> float:
    arr = np.asarray(deltas, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan
    obs = abs(float(np.mean(arr)))
    signs = RNG.choice([-1, 1], size=(n_perm, len(arr)))
    null = np.abs((signs * arr).mean(axis=1))
    return float((np.sum(null >= obs) + 1) / (n_perm + 1))


def bh_qvalues(pvals) -> list[float]:
    p = np.asarray([np.nan if pd.isna(x) else float(x) for x in pvals], dtype=float)
    q = np.full_like(p, np.nan)
    finite = np.isfinite(p)
    if not finite.any():
        return q.tolist()
    idx = np.where(finite)[0]
    order = idx[np.argsort(p[idx])]
    ranked = p[order]
    m = len(ranked)
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    q[order] = np.minimum(adj, 1.0)
    return q.tolist()


def auc_ttg_stats(track_a: pd.DataFrame) -> pd.DataFrame:
    df = track_a[track_a["policy"] == "P2_uncalibrated_training_BA"].copy()
    x = df["AUC"].to_numpy(float)
    y = df["threshold_transfer_gap"].to_numpy(float)
    pr = pearsonr(x, y)
    sr = spearmanr(x, y)
    p_lo, p_hi = bootstrap_corr_ci(x, y, "pearson")
    s_lo, s_hi = bootstrap_corr_ci(x, y, "spearman")
    out = pd.DataFrame(
        [
            {
                "analysis": "Track A P2 AUC vs threshold-transfer gap",
                "n": len(df),
                "pearson_r": pr.statistic,
                "pearson_p": pr.pvalue,
                "pearson_ci95_low": p_lo,
                "pearson_ci95_high": p_hi,
                "spearman_rho": sr.statistic,
                "spearman_p": sr.pvalue,
                "spearman_ci95_low": s_lo,
                "spearman_ci95_high": s_hi,
            }
        ]
    )
    out.to_csv(OUT / "auc_ttg_correlation_stats.csv", index=False)
    return out


def calibration_tradeoff_stats() -> pd.DataFrame:
    trade = pd.read_csv(ROOT / "results" / "phase1C_calibration_benchmark" / "trackA_primary" / "calibration_tradeoff_metrics.csv")
    metric_map = {
        "ECE": "delta_ECE",
        "Brier score": "delta_Brier",
        "balanced accuracy": "delta_balanced_accuracy",
        "specificity": "delta_specificity",
        "recall": "delta_recall",
    }
    rows = []
    for policy, dpol in trade.groupby("calibrated_policy"):
        for metric, col in metric_map.items():
            vals = dpol[col].dropna().to_numpy(float)
            lo, hi = bootstrap_ci(vals)
            rows.append(
                {
                    "calibrated_policy": policy,
                    "baseline_policy": dpol["baseline_policy"].iloc[0],
                    "metric": metric,
                    "n_pairs": len(vals),
                    "mean_delta": float(np.mean(vals)),
                    "sd_delta": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "bootstrap_ci95_low": lo,
                    "bootstrap_ci95_high": hi,
                    "paired_permutation_p": paired_permutation_p(vals),
                }
            )
    out = pd.DataFrame(rows)
    out["fdr_q_within_metric"] = np.nan
    for metric, idx in out.groupby("metric").groups.items():
        out.loc[idx, "fdr_q_within_metric"] = bh_qvalues(out.loc[idx, "paired_permutation_p"])
    out.to_csv(OUT / "calibration_tradeoff_stats.csv", index=False)
    return out


def target_site_stats() -> pd.DataFrame:
    path = ROOT / "results" / "phase2B_100repeat_confirmation" / "trackA_100repeats" / "repeat_level_metrics.csv"
    df = pd.read_csv(path)
    policy_map = {
        "Z1 zero-shot train-BA": "Z1_uncalibrated_meta_training_BA",
        "T1 threshold only": "T1_target_threshold_only",
        "T2 Platt fixed": "T2_target_platt_fixed_0.5",
        "T4 isotonic fixed": "T4_target_isotonic_fixed_0.5",
        "T5 isotonic train-BA": "T5_target_isotonic_target_BA",
    }
    metrics = {
        "balanced accuracy": "balanced_accuracy",
        "ECE": "ECE",
        "Brier score": "brier",
        "specificity": "specificity",
        "recall": "recall",
        "F1": "f1",
    }
    use = df[df["policy"].isin(policy_map.values())].copy()
    rows = []
    for label, policy in policy_map.items():
        dpol = use[use["policy"] == policy]
        for metric, col in metrics.items():
            vals = dpol[col].dropna().to_numpy(float)
            lo, hi = bootstrap_ci(vals)
            row = {
                "policy_label": label,
                "policy": policy,
                "metric": metric,
                "n_observations": len(vals),
                "mean": float(np.mean(vals)) if len(vals) else np.nan,
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "median": float(np.median(vals)) if len(vals) else np.nan,
                "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)) if len(vals) else np.nan,
                "bootstrap_ci95_low": lo,
                "bootstrap_ci95_high": hi,
                "comparison": "reference" if policy == policy_map["Z1 zero-shot train-BA"] else "paired_vs_Z1",
                "mean_delta_vs_Z1": 0.0 if policy == policy_map["Z1 zero-shot train-BA"] else np.nan,
                "paired_permutation_p_vs_Z1": np.nan,
            }
            rows.append(row)
    out = pd.DataFrame(rows)
    key_cols = ["track", "target_cohort", "representation", "model", "n_per_class", "repeat"]
    base = use[use["policy"] == policy_map["Z1 zero-shot train-BA"]].set_index(key_cols)
    for label, policy in policy_map.items():
        if policy == policy_map["Z1 zero-shot train-BA"]:
            continue
        dpol = use[use["policy"] == policy].set_index(key_cols)
        common = dpol.index.intersection(base.index)
        for metric, col in metrics.items():
            delta = dpol.loc[common, col].to_numpy(float) - base.loc[common, col].to_numpy(float)
            mask = (out["policy"] == policy) & (out["metric"] == metric)
            out.loc[mask, "mean_delta_vs_Z1"] = float(np.nanmean(delta))
            out.loc[mask, "paired_permutation_p_vs_Z1"] = paired_permutation_p(delta)
    out["fdr_q_vs_Z1_within_metric"] = np.nan
    for metric, idx in out.groupby("metric").groups.items():
        out.loc[idx, "fdr_q_vs_Z1_within_metric"] = bh_qvalues(out.loc[idx, "paired_permutation_p_vs_Z1"])
    out.to_csv(OUT / "target_site_calibration_stats.csv", index=False)
    return out


def per_cohort_outputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["target_cohort", "representation", "policy", "AUC", "balanced_accuracy", "specificity", "recall", "ECE", "brier", "threshold_transfer_gap"]
    ren = {"target_cohort": "cohort", "balanced_accuracy": "balanced accuracy", "brier": "Brier score", "threshold_transfer_gap": "TTG"}
    track_a = pd.read_csv(ROOT / "results" / "phase1C_calibration_benchmark" / "trackA_primary" / "main_metrics.csv")[cols].rename(columns=ren)
    track_b = pd.read_csv(ROOT / "results" / "phase1C_calibration_benchmark" / "trackB_sensitivity" / "main_metrics.csv")[cols].rename(columns=ren)
    track_a.to_csv(OUT / "per_cohort_trackA_metrics.csv", index=False)
    track_b.to_csv(OUT / "per_cohort_trackB_metrics.csv", index=False)
    return track_a, track_b


def write_report(auc: pd.DataFrame, trade: pd.DataFrame, target: pd.DataFrame) -> None:
    auc_row = auc.iloc[0]
    robust_cal = trade[(trade["metric"].isin(["ECE", "Brier score"])) & (trade["bootstrap_ci95_high"] < 0)]
    negligible_ba = trade[(trade["metric"] == "balanced accuracy") & (trade["bootstrap_ci95_low"] < 0) & (trade["bootstrap_ci95_high"] > 0)]
    target_ba = target[(target["metric"] == "balanced accuracy") & (target["policy_label"] != "Z1 zero-shot train-BA")]
    target_prob = target[(target["metric"].isin(["ECE", "Brier score"])) & (target["policy_label"].isin(["T2 Platt fixed", "T4 isotonic fixed", "T5 isotonic train-BA"]))]
    lines = [
        "# Phase 3A Statistical Rigor Report",
        "",
        "Status: COMPLETE",
        "",
        "## AUC vs Threshold-Transfer Gap",
        "",
        f"Pearson r={auc_row['pearson_r']:.3f}, p={auc_row['pearson_p']:.4g}, 95% bootstrap CI [{auc_row['pearson_ci95_low']:.3f}, {auc_row['pearson_ci95_high']:.3f}].",
        f"Spearman rho={auc_row['spearman_rho']:.3f}, p={auc_row['spearman_p']:.4g}, 95% bootstrap CI [{auc_row['spearman_ci95_low']:.3f}, {auc_row['spearman_ci95_high']:.3f}].",
        "",
        "Interpretation for later revision: AUC and threshold-transfer behavior should be described as distinct evaluation axes; the uncertainty interval is wide because the Track A unit count is small.",
        "",
        "## Calibration Trade-Off Uncertainty",
        "",
        f"Probability-metric improvements with bootstrap CIs entirely below zero: {len(robust_cal)} policy-metric pairs.",
        f"Balanced-accuracy deltas whose CI crosses zero: {len(negligible_ba)} policy comparisons.",
        "Later text should de-emphasize small balanced-accuracy changes in Table 3 and focus on the more stable ECE/Brier pattern.",
        "",
        "## Target-Site Calibration Uncertainty",
        "",
        f"Target-site balanced-accuracy rows versus Z1 evaluated: {len(target_ba)}.",
        f"Target-site probability-metric rows for Platt/isotonic policies: {len(target_prob)}.",
        "Target-site results should remain framed as a deployment-oriented simulation because target labels are used for threshold or calibrator fitting.",
        "",
        "## Robust Comparisons",
        "",
        "- ECE and Brier score reductions from Platt/isotonic policies are more robust than small balanced-accuracy shifts in the zero-shot calibration table.",
        "- Target-site calibration policies show large mean balanced-accuracy gains over Z1 in the 100-repeat simulation, but they rely on labeled target-site calibration subsets.",
        "",
        "## Negligible Or Cautious Comparisons",
        "",
        "- Table 3 balanced-accuracy differences are small and should be de-emphasized.",
        "- AUC-vs-TTG correlation should be reported with uncertainty rather than as a strong inferential claim.",
        "- Isotonic policies require separate diagnosis because AUC can drop when calibrated probabilities contain ties.",
    ]
    (DOC / "PHASE3A_STATISTICAL_RIGOR_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    track_a = pd.read_csv(ROOT / "results" / "phase1C_calibration_benchmark" / "trackA_primary" / "main_metrics.csv")
    auc = auc_ttg_stats(track_a)
    trade = calibration_tradeoff_stats()
    target = target_site_stats()
    per_cohort_outputs()
    write_report(auc, trade, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

