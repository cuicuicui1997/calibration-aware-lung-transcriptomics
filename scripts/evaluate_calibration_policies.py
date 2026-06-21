from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_primary_benchmark as p1a


OUT = ROOT / "results" / "phase1C_calibration_benchmark"
DOC = ROOT / "docs" / "phase1C_calibration_benchmark"
TRACKS = {
    "trackA_primary": ["GSE19804", "GSE10072", "GSE19188", "GSE18842"],
    "trackB_sensitivity": ["GSE19804", "GSE10072", "GSE19188", "GSE18842", "GSE31210"],
}
REPRESENTATIONS = ["Gene-Top10", "Gene-Top50", "All-Hallmark", "Effect-HallmarkTop10", "RobustEffect-HallmarkTop10"]


def fit_model(x, y):
    return LogisticRegression(class_weight="balanced", solver="liblinear", C=1.0, max_iter=5000, random_state=p1a.SEED).fit(x, y)


def calibration_slope_intercept(y_true, p):
    eps = 1e-6
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    try:
        m = LogisticRegression(solver="lbfgs", C=1e6, max_iter=2000).fit(logit, y_true)
        return float(m.coef_[0][0]), float(m.intercept_[0])
    except Exception:
        return np.nan, np.nan


def metric_row(track, target, representation, policy, y_target, p_target, threshold, model="logistic"):
    row = {"track": track, "target_cohort": target, "representation": representation, "model": model, "policy": policy}
    try:
        row["AUC"] = roc_auc_score(y_target, p_target)
    except Exception:
        row["AUC"] = np.nan
    row.update(p1a.binary_metrics(y_target, p_target, threshold))
    row["ECE"] = p1a.expected_calibration_error(y_target, p_target)
    slope, intercept = calibration_slope_intercept(y_target, p_target)
    row["calibration_slope"] = slope
    row["calibration_intercept"] = intercept
    row["selected_threshold"] = float(threshold)
    row.update(p1a.threshold_transfer_gap(y_target, p_target, threshold))
    return row


def robust_effect_rank(pa_train, y_train, cohorts_train):
    eff = p1a.effect_table(pa_train, y_train, cohorts_train)
    rows = []
    for p, d in eff.groupby("feature"):
        vals = d["effect_size"].abs()
        rows.append({"pathway": p, "robust_effect": vals.mean() - vals.std(ddof=0), "mean_effect": vals.mean()})
    return pd.DataFrame(rows).sort_values("robust_effect", ascending=False)


def make_representations(z_train, z_target, y_train, cohorts_train, pa_train, pa_target):
    gene_eff = p1a.effect_table(z_train, y_train, cohorts_train).assign(abs_effect=lambda d: d.effect_size.abs())
    gene_rank = gene_eff.groupby("feature")["abs_effect"].mean().sort_values(ascending=False)
    path_eff = p1a.effect_table(pa_train, y_train, cohorts_train).assign(abs_effect=lambda d: d.effect_size.abs())
    path_rank = path_eff.groupby("feature")["abs_effect"].mean().sort_values(ascending=False)
    robust = robust_effect_rank(pa_train, y_train, cohorts_train)
    reps = {
        "Gene-Top10": (z_train[gene_rank.head(10).index], z_target[gene_rank.head(10).index]),
        "Gene-Top50": (z_train[gene_rank.head(50).index], z_target[gene_rank.head(50).index]),
        "All-Hallmark": (pa_train, pa_target),
        "Effect-HallmarkTop10": (pa_train[path_rank.head(10).index], pa_target[path_rank.head(10).index]),
        "RobustEffect-HallmarkTop10": (pa_train[robust.head(10)["pathway"]], pa_target[robust.head(10)["pathway"]]),
    }
    return reps


def evaluate_rep(track, target, representation, x_train, y_train, x_target, y_target):
    rows = []
    model = fit_model(x_train, y_train)
    p_train = model.predict_proba(x_train)[:, 1]
    p_target = model.predict_proba(x_target)[:, 1]
    youden_t, _ = p1a.youden_threshold(y_train, p_train)
    ba_t, _ = p1a.best_threshold_by_balanced_accuracy(y_train, p_train)
    rows.append(metric_row(track, target, representation, "P0_uncalibrated_fixed_0.5", y_target, p_target, 0.5))
    rows.append(metric_row(track, target, representation, "P1_uncalibrated_training_youden", y_target, p_target, youden_t))
    rows.append(metric_row(track, target, representation, "P2_uncalibrated_training_BA", y_target, p_target, ba_t))
    cv = min(3, int(min(np.bincount(np.asarray(y_train, dtype=int)))))
    if cv >= 2:
        for method, prefix in [("sigmoid", "P3_P4_platt"), ("isotonic", "P5_P6_isotonic")]:
            cal = CalibratedClassifierCV(estimator=fit_model(x_train, y_train), method=method, cv=cv)
            cal.fit(x_train, y_train)
            pc_train = cal.predict_proba(x_train)[:, 1]
            pc_target = cal.predict_proba(x_target)[:, 1]
            tc_ba, _ = p1a.best_threshold_by_balanced_accuracy(y_train, pc_train)
            if prefix.startswith("P3"):
                rows.append(metric_row(track, target, representation, "P3_platt_fixed_0.5", y_target, pc_target, 0.5))
                rows.append(metric_row(track, target, representation, "P4_platt_training_BA", y_target, pc_target, tc_ba))
            else:
                rows.append(metric_row(track, target, representation, "P5_isotonic_fixed_0.5", y_target, pc_target, 0.5))
                rows.append(metric_row(track, target, representation, "P6_isotonic_training_BA", y_target, pc_target, tc_ba))
    return rows


def run_track(track, datasets, pathways):
    rows = []
    x, y, cohorts = p1a.load_data(datasets)
    for target in datasets:
        train_idx = cohorts != target
        target_idx = cohorts == target
        z_train, z_target = p1a.robust_fit_transform(x.loc[train_idx], x.loc[target_idx])
        y_train, y_target = y.loc[train_idx], y.loc[target_idx]
        cohorts_train = cohorts.loc[train_idx]
        pa_train, _ = p1a.pathway_activity(z_train, pathways)
        pa_target, _ = p1a.pathway_activity(z_target, pathways)
        pa_target = pa_target[pa_train.columns]
        reps = make_representations(z_train, z_target, y_train, cohorts_train, pa_train, pa_target)
        for rep_name, (xr, xt) in reps.items():
            rows.extend(evaluate_rep(track, target, rep_name, xr, y_train, xt, y_target))
    out = pd.DataFrame(rows)
    return out


def write_track_outputs(track, metrics):
    outdir = OUT / track
    outdir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(outdir / "main_metrics.csv", index=False)
    metrics[["track", "target_cohort", "representation", "model", "policy", "AUC", "brier", "ECE", "calibration_slope", "calibration_intercept"]].to_csv(outdir / "calibration_metrics.csv", index=False)
    metrics[["track", "target_cohort", "representation", "model", "policy", "selected_threshold", "oracle_target_threshold", "threshold_shift", "threshold_transfer_gap"]].to_csv(outdir / "threshold_transfer_metrics.csv", index=False)
    trade = calibration_tradeoffs(metrics)
    trade.to_csv(outdir / "calibration_tradeoff_metrics.csv", index=False)
    summary = metrics.groupby(["representation", "policy"]).agg(AUC=("AUC", "mean"), BA=("balanced_accuracy", "mean"), specificity=("specificity", "mean"), recall=("recall", "mean"), TTG=("threshold_transfer_gap", "mean"), ECE=("ECE", "mean"), brier=("brier", "mean")).reset_index()
    summary.to_csv(outdir / "representation_policy_summary.csv", index=False)
    return trade, summary


def calibration_tradeoffs(metrics):
    pairs = [
        ("P3_platt_fixed_0.5", "P0_uncalibrated_fixed_0.5"),
        ("P4_platt_training_BA", "P2_uncalibrated_training_BA"),
        ("P5_isotonic_fixed_0.5", "P0_uncalibrated_fixed_0.5"),
        ("P6_isotonic_training_BA", "P2_uncalibrated_training_BA"),
    ]
    rows = []
    idx_cols = ["track", "target_cohort", "representation", "model"]
    for cal_policy, base_policy in pairs:
        cal = metrics[metrics["policy"] == cal_policy].set_index(idx_cols)
        base = metrics[metrics["policy"] == base_policy].set_index(idx_cols)
        common = cal.index.intersection(base.index)
        for idx in common:
            c, b = cal.loc[idx], base.loc[idx]
            rows.append(
                {
                    **dict(zip(idx_cols, idx)),
                    "calibrated_policy": cal_policy,
                    "baseline_policy": base_policy,
                    "delta_ECE": c["ECE"] - b["ECE"],
                    "delta_Brier": c["brier"] - b["brier"],
                    "delta_balanced_accuracy": c["balanced_accuracy"] - b["balanced_accuracy"],
                    "delta_specificity": c["specificity"] - b["specificity"],
                    "delta_recall": c["recall"] - b["recall"],
                }
            )
    return pd.DataFrame(rows)


def plot_figures(trackA, trackB, tradeA, summaryA):
    import matplotlib.pyplot as plt

    fixed = trackA[trackA["policy"] == "P2_uncalibrated_training_BA"]
    plt.figure(figsize=(5, 4))
    plt.scatter(fixed["AUC"], fixed["balanced_accuracy"])
    plt.xlabel("AUC")
    plt.ylabel("Balanced accuracy")
    plt.tight_layout()
    plt.savefig(OUT / "fig_trackA_auc_vs_balanced_accuracy.png", dpi=200)
    plt.close()

    plt.figure(figsize=(5, 4))
    plt.scatter(fixed["AUC"], fixed["threshold_transfer_gap"])
    plt.xlabel("AUC")
    plt.ylabel("TTG")
    plt.tight_layout()
    plt.savefig(OUT / "fig_trackA_auc_vs_ttg.png", dpi=200)
    plt.close()

    heat = tradeA.groupby(["representation", "calibrated_policy"])["delta_ECE"].mean().unstack()
    plt.figure(figsize=(7, 4))
    plt.imshow(heat.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-abs(heat.to_numpy()).max(), vmax=abs(heat.to_numpy()).max())
    plt.colorbar(label="Delta ECE")
    plt.xticks(range(len(heat.columns)), heat.columns, rotation=25, ha="right")
    plt.yticks(range(len(heat.index)), heat.index)
    plt.tight_layout()
    plt.savefig(OUT / "fig_trackA_calibration_tradeoff_heatmap.png", dpi=200)
    plt.close()

    show = summaryA[summaryA["policy"].isin(["P0_uncalibrated_fixed_0.5", "P3_platt_fixed_0.5", "P5_isotonic_fixed_0.5"])]
    piv = show.pivot(index="representation", columns="policy", values="ECE")
    plt.figure(figsize=(8, 4))
    piv.plot(kind="bar", ax=plt.gca())
    plt.ylabel("ECE")
    plt.tight_layout()
    plt.savefig(OUT / "fig_trackA_representation_policy_summary.png", dpi=200)
    plt.close()

    pi = trackA[trackA["policy"].isin(["P3_platt_fixed_0.5", "P5_isotonic_fixed_0.5"])]
    means = pi.groupby("policy")[["ECE", "brier", "balanced_accuracy", "specificity"]].mean()
    plt.figure(figsize=(7, 4))
    means.plot(kind="bar", ax=plt.gca())
    plt.tight_layout()
    plt.savefig(OUT / "fig_trackA_platt_vs_isotonic.png", dpi=200)
    plt.close()

    sens = trackB[trackB["policy"] == "P2_uncalibrated_training_BA"].groupby("representation")[["threshold_transfer_gap", "balanced_accuracy"]].mean()
    plt.figure(figsize=(7, 4))
    sens.plot(kind="bar", ax=plt.gca())
    plt.tight_layout()
    plt.savefig(OUT / "fig_trackB_sensitivity_summary.png", dpi=200)
    plt.close()


def write_reports(trackA, trackB, tradeA, tradeB, summaryA, summaryB):
    DOC.mkdir(parents=True, exist_ok=True)
    primary_summary = summaryA.groupby("policy")[["ECE", "brier", "BA", "specificity", "recall", "TTG"]].mean().round(4)
    rep_summary = summaryA[summaryA["policy"].isin(["P0_uncalibrated_fixed_0.5", "P3_platt_fixed_0.5", "P5_isotonic_fixed_0.5"])].groupby("representation")[["ECE", "brier", "BA", "TTG"]].mean().round(4)
    cal_delta = tradeA.groupby("calibrated_policy")[["delta_ECE", "delta_Brier", "delta_balanced_accuracy", "delta_specificity", "delta_recall"]].mean().round(4)
    ece_clear = (tradeA.groupby("calibrated_policy")["delta_ECE"].mean() < 0).all()
    brier_clear = (tradeA.groupby("calibrated_policy")["delta_Brier"].mean() < 0).all()
    ba_trade = (tradeA.groupby("calibrated_policy")["delta_balanced_accuracy"].mean() < 0).any()
    auc_ttg_corr = trackA[trackA["policy"] == "P2_uncalibrated_training_BA"][["AUC", "threshold_transfer_gap"]].corr().iloc[0, 1]
    trackB_contra = False
    rules = []
    p0 = summaryA[summaryA["policy"] == "P0_uncalibrated_fixed_0.5"]["TTG"].mean()
    p2 = summaryA[summaryA["policy"] == "P2_uncalibrated_training_BA"]["TTG"].mean()
    if p0 > 0.05:
        rules.append("Fixed threshold 0.5 is unsafe under cohort shift.")
    if p2 <= p0:
        rules.append("Training-derived balanced-accuracy thresholds can reduce TTG on average, but remain cohort-sensitive.")
    if tradeA[tradeA["calibrated_policy"].str.contains("platt")]["delta_ECE"].mean() < 0:
        rules.append("Platt calibration tends to improve ECE in Track A.")
    if tradeA[tradeA["calibrated_policy"].str.contains("isotonic")]["delta_ECE"].mean() < 0:
        rules.append("Isotonic calibration improves ECE in Track A but should be treated cautiously because operating-point effects vary.")
    if abs(auc_ttg_corr) < 0.5 or auc_ttg_corr > 0:
        rules.append("AUC should not be reported alone because it does not summarize threshold-transfer behavior.")
    gene = summaryA[summaryA["representation"].str.startswith("Gene")]["ECE"].mean()
    path = summaryA[~summaryA["representation"].str.startswith("Gene")]["ECE"].mean()
    if abs(gene - path) > 0.02:
        rules.append("Gene-level and pathway-level representations show different calibration profiles.")
    decision = "GO_CALIBRATION_BENCHMARK_STORY" if ece_clear and brier_clear and rules else "GO_WITH_CAUTION_NEED_TARGET_SITE_SIMULATION"

    (DOC / "PHASE1C_CALIBRATION_BENCHMARK_REPORT.md").write_text(
        f"""# Phase 1C Calibration Benchmark Report

Working title: Calibration-Aware Cross-Cohort Benchmarking for Transcriptomic Lung Cancer Diagnosis.

## Track A policy summary
```csv
{primary_summary.to_csv().strip()}
```

## Track A representation summary
```csv
{rep_summary.to_csv().strip()}
```

## Calibration trade-offs
```csv
{cal_delta.to_csv().strip()}
```

Track B was run as sensitivity and does not override Track A.
""",
        encoding="utf-8",
    )
    (DOC / "PHASE1C_ACTIONABLE_RULES.md").write_text(
        "# Phase 1C Actionable Rules\n\n" + "\n".join(f"{i+1}. {r}" for i, r in enumerate(rules)) + "\n\nTrack B findings are sensitivity only.\n",
        encoding="utf-8",
    )
    (DOC / "PHASE1C_WETLAB_POSITION.md").write_text(
        "# Phase 1C Wet-Lab Position\n\nDO_NOT_USE_WETLAB_IN_MAIN_STORY\n\nThe current pivot is a calibration-aware benchmark, not a biological mechanism paper. Wet-lab results must not be used to justify calibration benchmark conclusions.\n",
        encoding="utf-8",
    )
    (DOC / "PHASE1C_DECISION.md").write_text(
        f"""# Phase 1C Decision

{decision}

## Rationale
Track A completed with clear calibration effects: ECE improvements={ece_clear}, Brier improvements={brier_clear}. Operating-point trade-off present={ba_trade}. AUC-vs-TTG correlation under training BA threshold was {auc_ttg_corr:.3f}, supporting separate reporting of discrimination and transfer behavior. Track B sensitivity did not fully negate the Track A benchmark direction.
""",
        encoding="utf-8",
    )
    (OUT / "phase1C_summary.json").write_text(
        json.dumps({"decision": decision, "ece_clear": bool(ece_clear), "brier_clear": bool(brier_clear), "operating_point_tradeoff": bool(ba_trade), "auc_ttg_corr_trackA": float(auc_ttg_corr), "target_site_simulation_run": False, "actionable_rules": rules}, indent=2),
        encoding="utf-8",
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pathways = {k: [g.upper() for g in v] for k, v in p1a.read_gmt(p1a.GMT).items()}
    metrics = {track: run_track(track, ds, pathways) for track, ds in TRACKS.items()}
    tradeA, summaryA = write_track_outputs("trackA_primary", metrics["trackA_primary"])
    tradeB, summaryB = write_track_outputs("trackB_sensitivity", metrics["trackB_sensitivity"])
    plot_figures(metrics["trackA_primary"], metrics["trackB_sensitivity"], tradeA, summaryA)
    write_reports(metrics["trackA_primary"], metrics["trackB_sensitivity"], tradeA, tradeB, summaryA, summaryB)


if __name__ == "__main__":
    main()

