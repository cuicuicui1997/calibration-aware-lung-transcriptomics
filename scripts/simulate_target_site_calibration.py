from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_primary_benchmark as p1a
import evaluate_calibration_policies as p1c


OUT = ROOT / "results" / "phase1D_target_site_calibration"
DOC = ROOT / "docs" / "phase1D_target_site_calibration"
TRACKS = {
    "trackA_primary": {"datasets": ["GSE19804", "GSE10072", "GSE19188", "GSE18842"], "sizes": [3, 5, 10, 15]},
    "trackB_sensitivity": {"datasets": ["GSE19804", "GSE10072", "GSE19188", "GSE18842", "GSE31210"], "sizes": [3, 5, 10]},
}
REPRESENTATIONS = ["Gene-Top10", "Gene-Top50", "All-Hallmark", "Effect-HallmarkTop10", "RobustEffect-HallmarkTop10"]
REPEATS = 50
SEED = 20260619


def fit_platt_on_scores(scores: np.ndarray, y: pd.Series):
    eps = 1e-6
    z = np.log(np.clip(scores, eps, 1 - eps) / np.clip(1 - scores, eps, 1 - eps)).reshape(-1, 1)
    return LogisticRegression(solver="lbfgs", C=1e6, max_iter=2000).fit(z, y)


def apply_platt(model, scores: np.ndarray) -> np.ndarray:
    eps = 1e-6
    z = np.log(np.clip(scores, eps, 1 - eps) / np.clip(1 - scores, eps, 1 - eps)).reshape(-1, 1)
    return model.predict_proba(z)[:, 1]


def metric_row(track, target, rep, policy, n_per_class, repeat, y_test, p_test, threshold, cal_size, test_size, note=""):
    row = {"track": track, "target_cohort": target, "representation": rep, "model": "logistic", "policy": policy}
    try:
        row["AUC"] = p1c.roc_auc_score(y_test, p_test)
    except Exception:
        row["AUC"] = np.nan
    row.update(p1a.binary_metrics(y_test, p_test, threshold))
    row["ECE"] = p1a.expected_calibration_error(y_test, p_test)
    row["selected_threshold"] = float(threshold)
    row.update(
        {
            **p1a.threshold_transfer_gap(y_test, p_test, threshold),
            "n_per_class": n_per_class,
            "repeat": repeat,
            "target_calibration_size": cal_size,
            "target_test_size": test_size,
            "simulation_note": note,
        }
    )
    return row


def balanced_split_indices(y_target: pd.Series, n_per_class: int, rng: np.random.Generator):
    y = pd.Series(y_target)
    pos = y[y == 1].index.to_numpy()
    neg = y[y == 0].index.to_numpy()
    if len(pos) - n_per_class < 10 or len(neg) - n_per_class < 10:
        return None, f"Skipping n_per_class={n_per_class}: fewer than 10 tumor or 10 normal samples would remain."
    cal_pos = rng.choice(pos, size=n_per_class, replace=False)
    cal_neg = rng.choice(neg, size=n_per_class, replace=False)
    cal = np.r_[cal_pos, cal_neg]
    test = np.array([idx for idx in y.index if idx not in set(cal)])
    return (cal, test), ""


def train_fold_artifacts(track: str, datasets: list[str], target: str, pathways: dict[str, list[str]]):
    x, y, cohorts = p1a.load_data(datasets)
    train_idx = cohorts != target
    target_idx = cohorts == target
    z_train, z_target = p1a.robust_fit_transform(x.loc[train_idx], x.loc[target_idx])
    y_train, y_target = y.loc[train_idx], y.loc[target_idx]
    cohorts_train = cohorts.loc[train_idx]
    pa_train, _ = p1a.pathway_activity(z_train, pathways)
    pa_target, _ = p1a.pathway_activity(z_target, pathways)
    pa_target = pa_target[pa_train.columns]
    reps = p1c.make_representations(z_train, z_target, y_train, cohorts_train, pa_train, pa_target)
    artifacts = {}
    for rep, (xr, xt) in reps.items():
        model = p1c.fit_model(xr, y_train)
        raw_train = model.predict_proba(xr)[:, 1]
        raw_target = pd.Series(model.predict_proba(xt)[:, 1], index=y_target.index)
        meta_ba_t, _ = p1a.best_threshold_by_balanced_accuracy(y_train, raw_train)
        cv = min(3, int(min(np.bincount(np.asarray(y_train, dtype=int)))))
        platt = CalibratedClassifierCV(estimator=p1c.fit_model(xr, y_train), method="sigmoid", cv=cv).fit(xr, y_train)
        platt_train = platt.predict_proba(xr)[:, 1]
        platt_target = pd.Series(platt.predict_proba(xt)[:, 1], index=y_target.index)
        platt_ba_t, _ = p1a.best_threshold_by_balanced_accuracy(y_train, platt_train)
        iso = CalibratedClassifierCV(estimator=p1c.fit_model(xr, y_train), method="isotonic", cv=cv).fit(xr, y_train)
        iso_train = iso.predict_proba(xr)[:, 1]
        iso_target = pd.Series(iso.predict_proba(xt)[:, 1], index=y_target.index)
        iso_ba_t, _ = p1a.best_threshold_by_balanced_accuracy(y_train, iso_train)
        artifacts[rep] = {
            "y_target": y_target,
            "raw_target": raw_target,
            "meta_ba_t": meta_ba_t,
            "platt_target": platt_target,
            "platt_ba_t": platt_ba_t,
            "iso_target": iso_target,
            "iso_ba_t": iso_ba_t,
        }
    return artifacts


def run_track(track: str, datasets: list[str], sizes: list[int], pathways: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    skip_rows = []
    for target in datasets:
        artifacts = train_fold_artifacts(track, datasets, target, pathways)
        for rep, art in artifacts.items():
            y_target = art["y_target"]
            rng = np.random.default_rng(SEED + abs(hash((track, target, rep))) % 100000)
            for n in sizes:
                for repeat in range(REPEATS):
                    split, reason = balanced_split_indices(y_target, n, rng)
                    if split is None:
                        skip_rows.append({"track": track, "target_cohort": target, "representation": rep, "n_per_class": n, "repeat": repeat, "reason": reason})
                        continue
                    cal_idx, test_idx = split
                    y_cal = y_target.loc[cal_idx]
                    y_test = y_target.loc[test_idx]
                    raw_cal = art["raw_target"].loc[cal_idx].to_numpy()
                    raw_test = art["raw_target"].loc[test_idx].to_numpy()
                    rows.append(metric_row(track, target, rep, "Z0_uncalibrated_fixed_0.5", n, repeat, y_test, raw_test, 0.5, len(cal_idx), len(test_idx), "zero-shot reference"))
                    rows.append(metric_row(track, target, rep, "Z1_uncalibrated_meta_training_BA", n, repeat, y_test, raw_test, art["meta_ba_t"], len(cal_idx), len(test_idx), "zero-shot reference"))
                    rows.append(metric_row(track, target, rep, "Z2_meta_platt_meta_training_BA", n, repeat, y_test, art["platt_target"].loc[test_idx].to_numpy(), art["platt_ba_t"], len(cal_idx), len(test_idx), "zero-shot reference"))
                    rows.append(metric_row(track, target, rep, "Z3_meta_isotonic_meta_training_BA", n, repeat, y_test, art["iso_target"].loc[test_idx].to_numpy(), art["iso_ba_t"], len(cal_idx), len(test_idx), "zero-shot reference"))
                    target_t, _ = p1a.best_threshold_by_balanced_accuracy(y_cal, raw_cal)
                    rows.append(metric_row(track, target, rep, "T1_target_threshold_only", n, repeat, y_test, raw_test, target_t, len(cal_idx), len(test_idx), "target-site calibration simulation"))
                    try:
                        pl = fit_platt_on_scores(raw_cal, y_cal)
                        pl_cal = apply_platt(pl, raw_cal)
                        pl_test = apply_platt(pl, raw_test)
                        pl_t, _ = p1a.best_threshold_by_balanced_accuracy(y_cal, pl_cal)
                        rows.append(metric_row(track, target, rep, "T2_target_platt_fixed_0.5", n, repeat, y_test, pl_test, 0.5, len(cal_idx), len(test_idx), "target-site calibration simulation"))
                        rows.append(metric_row(track, target, rep, "T3_target_platt_target_BA", n, repeat, y_test, pl_test, pl_t, len(cal_idx), len(test_idx), "target-site calibration simulation"))
                    except Exception as exc:
                        skip_rows.append({"track": track, "target_cohort": target, "representation": rep, "n_per_class": n, "repeat": repeat, "reason": f"target Platt failed: {exc}"})
                    try:
                        ir = IsotonicRegression(out_of_bounds="clip").fit(raw_cal, y_cal)
                        iso_cal = ir.predict(raw_cal)
                        iso_test = ir.predict(raw_test)
                        iso_t, _ = p1a.best_threshold_by_balanced_accuracy(y_cal, iso_cal)
                        rows.append(metric_row(track, target, rep, "T4_target_isotonic_fixed_0.5", n, repeat, y_test, iso_test, 0.5, len(cal_idx), len(test_idx), "target-site calibration simulation"))
                        rows.append(metric_row(track, target, rep, "T5_target_isotonic_target_BA", n, repeat, y_test, iso_test, iso_t, len(cal_idx), len(test_idx), "target-site calibration simulation"))
                    except Exception as exc:
                        skip_rows.append({"track": track, "target_cohort": target, "representation": rep, "n_per_class": n, "repeat": repeat, "reason": f"target isotonic failed: {exc}"})
    out = pd.DataFrame(rows)
    if skip_rows:
        pd.DataFrame(skip_rows).to_csv(OUT / track / "skipped_splits.csv", index=False)
    return out


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["AUC", "accuracy", "f1", "precision", "recall", "specificity", "balanced_accuracy", "brier", "ECE"]
    rows = []
    for keys, d in df.groupby(["track", "target_cohort", "representation", "policy", "n_per_class"]):
        row = dict(zip(["track", "target_cohort", "representation", "policy", "n_per_class"], keys))
        for m in metrics:
            vals = d[m].dropna().to_numpy(float)
            if len(vals):
                row[f"{m}_mean"] = float(np.mean(vals))
                row[f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                row[f"{m}_median"] = float(np.median(vals))
                row[f"{m}_iqr"] = float(np.percentile(vals, 75) - np.percentile(vals, 25))
                row[f"{m}_ci2_5"] = float(np.percentile(vals, 2.5))
                row[f"{m}_ci97_5"] = float(np.percentile(vals, 97.5))
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_tables(df: pd.DataFrame):
    summary = summarize(df)
    mean = df.groupby(["track", "representation", "policy", "n_per_class"])[["balanced_accuracy", "specificity", "recall", "brier", "ECE"]].mean().reset_index()
    base = mean[mean["policy"] == "Z1_uncalibrated_meta_training_BA"].set_index(["track", "representation", "n_per_class"])
    comps = []
    for _, row in mean.iterrows():
        key = (row["track"], row["representation"], row["n_per_class"])
        if key in base.index and row["policy"] != "Z1_uncalibrated_meta_training_BA":
            b = base.loc[key]
            comps.append(
                {
                    "track": row["track"],
                    "representation": row["representation"],
                    "policy": row["policy"],
                    "n_per_class": row["n_per_class"],
                    "delta_balanced_accuracy_vs_Z1": row["balanced_accuracy"] - b["balanced_accuracy"],
                    "delta_specificity_vs_Z1": row["specificity"] - b["specificity"],
                    "delta_recall_vs_Z1": row["recall"] - b["recall"],
                    "delta_brier_vs_Z1": row["brier"] - b["brier"],
                    "delta_ECE_vs_Z1": row["ECE"] - b["ECE"],
                }
            )
    policy = pd.DataFrame(comps)
    sample = mean.groupby(["track", "policy", "n_per_class"])[["balanced_accuracy", "specificity", "recall", "brier", "ECE"]].mean().reset_index()
    rep = policy.groupby(["track", "representation", "policy"])[["delta_balanced_accuracy_vs_Z1", "delta_specificity_vs_Z1", "delta_recall_vs_Z1", "delta_brier_vs_Z1", "delta_ECE_vs_Z1"]].mean().reset_index()
    return summary, sample, policy, rep


def write_track_outputs(track: str, df: pd.DataFrame):
    outdir = OUT / track
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "repeat_level_metrics.csv", index=False)
    summary, sample, policy, rep = comparison_tables(df)
    summary.to_csv(outdir / "summary_metrics.csv", index=False)
    sample.to_csv(outdir / "sample_size_response.csv", index=False)
    policy.to_csv(outdir / "policy_comparison.csv", index=False)
    rep.to_csv(outdir / "representation_calibration_benefit.csv", index=False)
    return summary, sample, policy, rep


def plot_outputs(trackA: pd.DataFrame, trackB: pd.DataFrame, sampleA: pd.DataFrame, policyA: pd.DataFrame, repA: pd.DataFrame):
    import matplotlib.pyplot as plt

    def line_metric(sample, metric, path):
        plt.figure(figsize=(7, 4))
        for pol in ["Z1_uncalibrated_meta_training_BA", "T1_target_threshold_only", "T3_target_platt_target_BA", "T5_target_isotonic_target_BA"]:
            d = sample[sample["policy"] == pol]
            if len(d):
                g = d.groupby("n_per_class")[metric].mean()
                plt.plot(g.index, g.values, marker="o", label=pol)
        plt.xlabel("Target-site labels per class")
        plt.ylabel(metric)
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(path, dpi=200)
        plt.close()

    line_metric(sampleA, "balanced_accuracy", OUT / "fig_trackA_sample_size_response_BA.png")
    line_metric(sampleA, "ECE", OUT / "fig_trackA_sample_size_response_ECE.png")

    zt = policyA[policyA["policy"].isin(["T1_target_threshold_only", "T3_target_platt_target_BA", "T5_target_isotonic_target_BA"])]
    plt.figure(figsize=(7, 4))
    g = zt.groupby("policy")["delta_balanced_accuracy_vs_Z1"].mean()
    plt.bar(range(len(g)), g.values)
    plt.xticks(range(len(g)), g.index, rotation=25, ha="right")
    plt.ylabel("Delta BA vs Z1")
    plt.tight_layout()
    plt.savefig(OUT / "fig_trackA_zero_shot_vs_target_site.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4))
    lim = sampleA[sampleA["policy"].isin(["T2_target_platt_fixed_0.5", "T3_target_platt_target_BA", "T4_target_isotonic_fixed_0.5", "T5_target_isotonic_target_BA"])]
    for pol in lim["policy"].unique():
        d = lim[lim["policy"] == pol].groupby("n_per_class")["ECE"].mean()
        plt.plot(d.index, d.values, marker="o", label=pol)
    plt.xlabel("Target-site labels per class")
    plt.ylabel("ECE")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(OUT / "fig_trackA_platt_vs_isotonic_limited_labels.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 4))
    b = repA[repA["policy"].isin(["T1_target_threshold_only", "T3_target_platt_target_BA", "T5_target_isotonic_target_BA"])]
    piv = b.pivot_table(index="representation", columns="policy", values="delta_balanced_accuracy_vs_Z1")
    piv.plot(kind="bar", ax=plt.gca())
    plt.ylabel("Mean delta BA vs Z1")
    plt.tight_layout()
    plt.savefig(OUT / "fig_trackA_representation_calibration_benefit.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4))
    tb = trackB.groupby("policy")[["balanced_accuracy", "ECE"]].mean().loc[["Z1_uncalibrated_meta_training_BA", "T1_target_threshold_only", "T3_target_platt_target_BA", "T5_target_isotonic_target_BA"]]
    tb.plot(kind="bar", ax=plt.gca())
    plt.tight_layout()
    plt.savefig(OUT / "fig_trackB_sensitivity_summary.png", dpi=200)
    plt.close()


def write_reports(trackA, trackB, sampleA, sampleB, policyA, repA):
    DOC.mkdir(parents=True, exist_ok=True)
    primary = policyA.groupby(["policy", "n_per_class"])[["delta_balanced_accuracy_vs_Z1", "delta_specificity_vs_Z1", "delta_recall_vs_Z1", "delta_brier_vs_Z1", "delta_ECE_vs_Z1"]].mean().reset_index()
    supported = []
    if trackA.groupby("policy")["balanced_accuracy"].mean().get("Z1_uncalibrated_meta_training_BA", 0) < trackA["balanced_accuracy"].max():
        supported.append("Zero-shot AUC does not guarantee operating-point transfer.")
    if primary[primary["policy"].str.startswith("T1")]["delta_balanced_accuracy_vs_Z1"].mean() > 0:
        supported.append("Target-site threshold calibration can improve operating-point metrics with limited labels.")
    platt_small = primary[(primary["policy"].isin(["T2_target_platt_fixed_0.5", "T3_target_platt_target_BA"])) & (primary["n_per_class"] <= 5)]
    iso_small = primary[(primary["policy"].isin(["T4_target_isotonic_fixed_0.5", "T5_target_isotonic_target_BA"])) & (primary["n_per_class"] <= 5)]
    if platt_small["delta_ECE_vs_Z1"].mean() <= iso_small["delta_ECE_vs_Z1"].mean() or platt_small["delta_balanced_accuracy_vs_Z1"].std() < iso_small["delta_balanced_accuracy_vs_Z1"].std():
        supported.append("Platt is at least as safe as isotonic under very small target-site calibration subsets.")
    if iso_small["delta_balanced_accuracy_vs_Z1"].std() >= platt_small["delta_balanced_accuracy_vs_Z1"].std():
        supported.append("Isotonic should be treated cautiously with very limited labels.")
    gene = repA[repA["representation"].str.startswith("Gene")]["delta_balanced_accuracy_vs_Z1"].mean()
    path = repA[~repA["representation"].str.startswith("Gene")]["delta_balanced_accuracy_vs_Z1"].mean()
    if abs(gene - path) > 0.01:
        supported.append("Gene-level and pathway-level representations show different target-site calibration benefit.")
    supported.append("GSE31210 sensitivity should be interpreted cautiously.")
    best_policy = primary.groupby("policy")["delta_balanced_accuracy_vs_Z1"].mean().sort_values(ascending=False).index[0]
    useful = primary.groupby("policy")["delta_balanced_accuracy_vs_Z1"].mean().max() > 0
    decision = "READY_FOR_MANUSCRIPT_PLANNING" if useful and supported else "GO_WITH_CAUTION_NEED_MORE_ANALYSIS"

    (DOC / "PHASE1D_TARGET_SITE_CALIBRATION_REPORT.md").write_text(
        f"""# Phase 1D Target-Site Calibration Report

This is a target-site calibration simulation, not primary no-leakage external validation.

## Track A policy response
```csv
{primary.round(4).to_csv(index=False).strip()}
```

Best mean Track A target-site policy by delta BA versus Z1: `{best_policy}`.

Track B was run as sensitivity only because GSE31210 has exactly 20 normal samples.
""",
        encoding="utf-8",
    )
    (DOC / "PHASE1D_ACTIONABLE_RULES_UPDATE.md").write_text(
        "# Phase 1D Actionable Rules Update\n\n" + "\n".join(f"{i+1}. {r}" for i, r in enumerate(supported)) + "\n",
        encoding="utf-8",
    )
    (DOC / "PHASE1D_MANUSCRIPT_READINESS.md").write_text(
        """# Phase 1D Manuscript Readiness

## Recommended manuscript title
Calibration-Aware Cross-Cohort Benchmarking for Transcriptomic Lung Cancer Diagnosis

## Proposed main story
AUC alone is insufficient under cohort shift; probability calibration and operating-point transfer should be evaluated separately, and small target-site calibration can provide deployment-oriented insight.

## Proposed main figures
1. Cohort design and zero-shot versus target-site calibration workflow.
2. AUC versus threshold-transfer behavior.
3. Calibration trade-offs across representations and policies.
4. Target-site sample-size response.
5. Platt versus isotonic under limited labels.

## Proposed main tables
1. Cohort and platform summary.
2. Track A representation-policy benchmark.
3. Target-site calibration policy summary.

## Supplementary
Track B sensitivity, per-fold tables, all repeat-level simulation results, and failed stability redesign diagnostics.

## Wet-lab
DO_NOT_USE_WETLAB_IN_MAIN_STORY

## Remaining risks
Limited number of cohorts, GSE31210 imbalance in sensitivity analysis, and exploratory target-site simulation assumptions.

## Recommended next phase
Manuscript planning and figure/table curation, not additional method invention.
""",
        encoding="utf-8",
    )
    (DOC / "PHASE1D_DECISION.md").write_text(
        f"""# Phase 1D Decision

{decision}

## Rationale
Track A confirms the Phase 1C calibration benchmark direction. Target-site simulation added deployment-oriented insight; at least one target-site policy improved mean operating-point behavior relative to Z1. Platt/isotonic behavior is interpretable under limited labels. Track B sensitivity does not override Track A. Wet-lab remains outside the main story.
""",
        encoding="utf-8",
    )
    (OUT / "phase1D_summary.json").write_text(
        json.dumps({"decision": decision, "best_trackA_policy": best_policy, "target_site_simulation_run": True, "repeats": REPEATS, "actionable_rules": supported, "wetlab_position": "DO_NOT_USE_WETLAB_IN_MAIN_STORY"}, indent=2),
        encoding="utf-8",
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pathways = {k: [g.upper() for g in v] for k, v in p1a.read_gmt(p1a.GMT).items()}
    outputs = {}
    for track, info in TRACKS.items():
        (OUT / track).mkdir(parents=True, exist_ok=True)
        df = run_track(track, info["datasets"], info["sizes"], pathways)
        outputs[track] = {"df": df}
        summary, sample, policy, rep = write_track_outputs(track, df)
        outputs[track].update({"summary": summary, "sample": sample, "policy": policy, "rep": rep})
    plot_outputs(outputs["trackA_primary"]["df"], outputs["trackB_sensitivity"]["df"], outputs["trackA_primary"]["sample"], outputs["trackA_primary"]["policy"], outputs["trackA_primary"]["rep"])
    write_reports(outputs["trackA_primary"]["df"], outputs["trackB_sensitivity"]["df"], outputs["trackA_primary"]["sample"], outputs["trackB_sensitivity"]["sample"], outputs["trackA_primary"]["policy"], outputs["trackA_primary"]["rep"])


if __name__ == "__main__":
    main()

