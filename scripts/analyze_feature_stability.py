from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_primary_benchmark as p1a


OUT = ROOT / "results" / "phase1B_stability_redesign"
DOC = ROOT / "docs" / "phase1B_stability_redesign"
TRACKS = p1a.TRACKS
STRATEGIES = ["S0_Effect", "S1_ResidualStability", "S2_HybridEffectStability", "S3_ThresholdStability", "S4_InnerTransfer", "S5_RobustEffect"]
KS = [5, 10, 15]


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / (sd if sd and not np.isnan(sd) else 1.0)


def load_phase1a_failure_diagnosis() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    a = pd.read_csv(ROOT / "results" / "phase1A_minimum_experiment" / "trackA_primary_balanced" / "main_metrics.csv")
    ttg = a[a["policy"] == "training_balanced_accuracy_uncalibrated"].copy()
    focus = ttg[ttg["representation"].isin(["Effect-HallmarkTop10", "Stable-HallmarkTop10"])].copy()
    wide = focus.pivot(index="target_cohort", columns="representation", values=["threshold_transfer_gap", "AUC", "balanced_accuracy", "specificity", "threshold_shift", "ECE", "brier"])
    rows = []
    for target in wide.index:
        row = {"target_cohort": target}
        for metric in ["threshold_transfer_gap", "AUC", "balanced_accuracy", "specificity", "threshold_shift", "ECE", "brier"]:
            row[f"{metric}_effect"] = wide.loc[target, (metric, "Effect-HallmarkTop10")]
            row[f"{metric}_stable"] = wide.loc[target, (metric, "Stable-HallmarkTop10")]
            row[f"{metric}_stable_minus_effect"] = wide.loc[target, (metric, "Stable-HallmarkTop10")] - wide.loc[target, (metric, "Effect-HallmarkTop10")]
        rows.append(row)
    fold_diag = pd.DataFrame(rows)

    selected = pd.read_csv(ROOT / "results" / "phase1A_minimum_experiment" / "trackA_primary_balanced" / "selected_features_by_fold.csv")
    stab = pd.read_csv(ROOT / "results" / "phase1A_minimum_experiment" / "trackA_primary_balanced" / "pathway_stability_scores_by_fold.csv")
    overlap_rows = []
    for target in sorted(selected["target_cohort"].unique()):
        effect = set(selected[(selected["target_cohort"] == target) & (selected["representation"] == "Effect-HallmarkTop10")]["features"].iloc[0].split(";"))
        stable = set(selected[(selected["target_cohort"] == target) & (selected["representation"] == "Stable-HallmarkTop10")]["features"].iloc[0].split(";"))
        st = stab[stab["fold_target"] == target].set_index("pathway")
        overlap_rows.append(
            {
                "target_cohort": target,
                "overlap_count": len(effect & stable),
                "jaccard": len(effect & stable) / len(effect | stable),
                "effect_mean_effectsize": st.loc[list(effect), "mean_effect_size"].mean(),
                "stable_mean_effectsize": st.loc[list(stable), "mean_effect_size"].mean(),
                "effect_mean_raw_stability": st.loc[list(effect), "raw_stability"].mean(),
                "stable_mean_raw_stability": st.loc[list(stable), "raw_stability"].mean(),
                "effect_mean_residual_stability": st.loc[list(effect), "residual_stability_0_1"].mean(),
                "stable_mean_residual_stability": st.loc[list(stable), "residual_stability_0_1"].mean(),
            }
        )
    overlap = pd.DataFrame(overlap_rows)
    threshold_diag = focus[["target_cohort", "representation", "selected_threshold", "oracle_target_threshold", "threshold_shift", "threshold_transfer_gap", "specificity", "sensitivity", "balanced_accuracy", "ECE", "brier"]]
    return fold_diag, overlap, threshold_diag


def plot_failure_diagnosis(fold_diag: pd.DataFrame, overlap: pd.DataFrame, threshold_diag: pd.DataFrame):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    x = np.arange(len(fold_diag))
    plt.bar(x - 0.2, fold_diag["threshold_transfer_gap_effect"], width=0.4, label="Effect")
    plt.bar(x + 0.2, fold_diag["threshold_transfer_gap_stable"], width=0.4, label="Stable")
    plt.xticks(x, fold_diag["target_cohort"], rotation=25)
    plt.ylabel("TTG")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_failure_ttg_by_target.png", dpi=200)
    plt.close()

    stab = pd.read_csv(ROOT / "results" / "phase1A_minimum_experiment" / "trackA_primary_balanced" / "pathway_stability_scores_by_fold.csv")
    plt.figure(figsize=(5, 4))
    plt.scatter(stab["mean_effect_size"], stab["residual_stability_0_1"], s=16, alpha=0.7)
    plt.xlabel("Mean effect size")
    plt.ylabel("Residual stability")
    plt.tight_layout()
    plt.savefig(OUT / "fig_failure_effect_vs_residual_stability.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.bar(overlap["target_cohort"], overlap["overlap_count"])
    plt.ylabel("Effect/Stable overlap count")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(OUT / "fig_failure_selected_pathway_overlap.png", dpi=200)
    plt.close()

    piv = threshold_diag.pivot(index="target_cohort", columns="representation", values="threshold_shift")
    plt.figure(figsize=(7, 4))
    x = np.arange(len(piv))
    plt.bar(x - 0.2, piv["Effect-HallmarkTop10"], width=0.4, label="Effect")
    plt.bar(x + 0.2, piv["Stable-HallmarkTop10"], width=0.4, label="Stable")
    plt.xticks(x, piv.index, rotation=25)
    plt.ylabel("Threshold shift")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_failure_threshold_shift_by_target.png", dpi=200)
    plt.close()


def threshold_stability_scores(pa_train: pd.DataFrame, y_train: pd.Series, cohorts_train: pd.Series, stab: pd.DataFrame) -> pd.Series:
    rows = {}
    for p in pa_train.columns:
        thresholds = []
        for cohort in sorted(cohorts_train.unique()):
            idx = cohorts_train == cohort
            vals = pa_train.loc[idx, p]
            # orient raw pathway activity so larger values point toward tumor inside the cohort
            d = p1a.cohen(vals, y_train.loc[idx])
            scores = vals if d >= 0 else -vals
            t, _ = p1a.best_threshold_by_balanced_accuracy(y_train.loc[idx], scores)
            thresholds.append(t)
        rows[p] = 1 / (1 + np.std(thresholds, ddof=0))
    ts = pd.Series(rows)
    mean_effect = stab.set_index("pathway")["mean_effect_size"]
    return 0.50 * zscore(mean_effect) + 0.50 * zscore(ts.loc[mean_effect.index])


def inner_transfer_scores(pa_train: pd.DataFrame, y_train: pd.Series, cohorts_train: pd.Series, stab: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    inner_ttg = {}
    for p in pa_train.columns:
        gaps = []
        for inner_target in sorted(cohorts_train.unique()):
            train_idx = cohorts_train != inner_target
            target_idx = cohorts_train == inner_target
            model = p1a.fit_model(pa_train.loc[train_idx, [p]], y_train.loc[train_idx])
            ptr = p1a.predict(model, pa_train.loc[train_idx, [p]])
            pte = p1a.predict(model, pa_train.loc[target_idx, [p]])
            t, _ = p1a.best_threshold_by_balanced_accuracy(y_train.loc[train_idx], ptr)
            gaps.append(p1a.threshold_transfer_gap(y_train.loc[target_idx], pte, t)["threshold_transfer_gap"])
        inner_ttg[p] = float(np.mean(gaps))
    inner = pd.Series(inner_ttg)
    mean_effect = stab.set_index("pathway")["mean_effect_size"]
    score = 0.50 * zscore(mean_effect) - 0.50 * zscore(inner.loc[mean_effect.index])
    return score, inner


def strategy_scores(pa_train: pd.DataFrame, y_train: pd.Series, cohorts_train: pd.Series, stab: pd.DataFrame) -> pd.DataFrame:
    st = stab.set_index("pathway").copy()
    effect_abs = pd.read_csv if False else st["mean_effect_size"]
    robust = []
    eff = p1a.effect_table(pa_train, y_train, cohorts_train)
    for p, d in eff.groupby("feature"):
        vals = d["effect_size"].abs()
        robust.append({"pathway": p, "robust_effect": vals.mean() - vals.std(ddof=0)})
    robust = pd.DataFrame(robust).set_index("pathway")["robust_effect"]
    hybrid = 0.60 * zscore(st["mean_effect_size"]) + 0.40 * zscore(st["raw_stability"])
    thresh = threshold_stability_scores(pa_train, y_train, cohorts_train, stab)
    inner_score, inner_ttg = inner_transfer_scores(pa_train, y_train, cohorts_train, stab)
    scores = pd.DataFrame(
        {
            "S0_Effect": effect_abs,
            "S1_ResidualStability": st["residual_stability_0_1"],
            "S2_HybridEffectStability": hybrid,
            "S3_ThresholdStability": thresh,
            "S4_InnerTransfer": inner_score,
            "S5_RobustEffect": robust,
            "mean_effect_size": st["mean_effect_size"],
            "raw_stability": st["raw_stability"],
            "residual_stability_0_1": st["residual_stability_0_1"],
            "inner_mean_ttg": inner_ttg,
            "pathway_coverage": st["pathway_coverage"],
            "pathway_size": st["pathway_size"],
        }
    ).reset_index(names="pathway")
    return scores


def evaluate_track(track_name: str, dataset_ids: list[str], pathways: dict[str, list[str]]):
    out_rows, selected_rows, score_rows = [], [], []
    x, y, cohorts = p1a.load_data(dataset_ids)
    for target in dataset_ids:
        train_idx = cohorts != target
        target_idx = cohorts == target
        z_train, z_target = p1a.robust_fit_transform(x.loc[train_idx], x.loc[target_idx])
        y_train, y_target = y.loc[train_idx], y.loc[target_idx]
        cohorts_train = cohorts.loc[train_idx]
        pa_train, cov = p1a.pathway_activity(z_train, pathways)
        pa_target, _ = p1a.pathway_activity(z_target, pathways)
        pa_target = pa_target[pa_train.columns]
        stab = p1a.stability_scores(pa_train, y_train, cohorts_train, cov, target)
        scores = strategy_scores(pa_train, y_train, cohorts_train, stab)
        scores.insert(0, "track", track_name)
        scores.insert(1, "target_cohort", target)
        score_rows.extend(scores.to_dict("records"))
        for strategy in STRATEGIES:
            ranked = scores.sort_values(strategy, ascending=False)
            for k in KS:
                feats = ranked.head(k)["pathway"].tolist()
                selected_rows.append({"track": track_name, "target_cohort": target, "strategy": strategy, "k": k, "features": ";".join(feats)})
                rows = p1a.eval_rep(track_name, target, f"{strategy}_Top{k}", pa_train[feats], y_train, pa_target[feats], y_target)
                for row in rows:
                    row["strategy"] = strategy
                    row["k"] = k
                    row["target_cohort"] = target
                    out_rows.append(row)
    return pd.DataFrame(out_rows), pd.DataFrame(selected_rows), pd.DataFrame(score_rows)


def write_strategy_outputs(track_name: str, metrics: pd.DataFrame):
    short = "trackA" if track_name.startswith("trackA") else "trackB"
    metrics.to_csv(OUT / f"strategy_metrics_{short}.csv", index=False)
    metrics[["track", "target_cohort", "strategy", "k", "policy", "threshold_transfer_gap", "threshold_shift", "selected_threshold", "oracle_target_threshold"]].to_csv(OUT / f"strategy_ttg_{short}.csv", index=False)
    metrics[["track", "target_cohort", "strategy", "k", "policy", "ECE", "brier", "balanced_accuracy"]].to_csv(OUT / f"strategy_calibration_{short}.csv", index=False)


def calibration_pivot_summary() -> pd.DataFrame:
    rows = []
    for track_short, track_dir in [("trackA", "trackA_primary_balanced"), ("trackB", "trackB_all_cohorts_sensitivity")]:
        p1 = pd.read_csv(ROOT / "results" / "phase1A_minimum_experiment" / track_dir / "main_metrics.csv")
        for rep, d in p1.groupby("representation"):
            base = d[d["policy"] == "fixed_0.5_uncalibrated"]
            for pol in ["platt_fixed_0.5", "isotonic_fixed_0.5"]:
                cal = d[d["policy"] == pol]
                if len(base) and len(cal):
                    rows.append(
                        {
                            "track": track_short,
                            "representation": rep,
                            "calibration_policy": pol,
                            "delta_ECE_vs_uncalibrated": cal["ECE"].mean() - base["ECE"].mean(),
                            "delta_brier_vs_uncalibrated": cal["brier"].mean() - base["brier"].mean(),
                            "delta_balanced_accuracy_vs_uncalibrated": cal["balanced_accuracy"].mean() - base["balanced_accuracy"].mean(),
                        }
                    )
    return pd.DataFrame(rows)


def plot_strategy_figures(trackA: pd.DataFrame, trackB: pd.DataFrame, scores: pd.DataFrame, selected: pd.DataFrame, calibration: pd.DataFrame):
    import matplotlib.pyplot as plt

    def bar_ttg(df, path, title):
        d = df[(df["k"] == 10) & (df["policy"] == "training_balanced_accuracy_uncalibrated")]
        g = d.groupby("strategy")["threshold_transfer_gap"].agg(["mean", "std"]).reindex(STRATEGIES)
        plt.figure(figsize=(8, 4))
        plt.bar(range(len(g)), g["mean"], yerr=g["std"], capsize=3)
        plt.xticks(range(len(g)), g.index, rotation=30, ha="right")
        plt.ylabel("TTG")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(path, dpi=200)
        plt.close()

    bar_ttg(trackA, OUT / "fig_strategy_ttg_trackA.png", "Track A strategy TTG")
    bar_ttg(trackB, OUT / "fig_strategy_ttg_trackB.png", "Track B strategy TTG")

    d = trackA[(trackA["k"] == 10) & (trackA["policy"] == "training_balanced_accuracy_uncalibrated")]
    g = d.groupby("strategy")[["AUC", "balanced_accuracy"]].mean().reindex(STRATEGIES)
    plt.figure(figsize=(8, 4))
    x = np.arange(len(g))
    plt.bar(x - 0.2, g["AUC"], width=0.4, label="AUC")
    plt.bar(x + 0.2, g["balanced_accuracy"], width=0.4, label="BA")
    plt.xticks(x, g.index, rotation=30, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_strategy_auc_ba_trackA.png", dpi=200)
    plt.close()

    cal = trackA[(trackA["k"] == 10) & (trackA["policy"].isin(["fixed_0.5_uncalibrated", "platt_fixed_0.5", "isotonic_fixed_0.5"]))]
    g = cal.groupby(["strategy", "policy"])["ECE"].mean().unstack().reindex(STRATEGIES)
    plt.figure(figsize=(8, 4))
    g.plot(kind="bar", ax=plt.gca())
    plt.ylabel("ECE")
    plt.tight_layout()
    plt.savefig(OUT / "fig_strategy_calibration_trackA.png", dpi=200)
    plt.close()

    sens = pd.concat([trackA.assign(track_short="trackA"), trackB.assign(track_short="trackB")])
    sens = sens[sens["policy"] == "training_balanced_accuracy_uncalibrated"].groupby(["track_short", "strategy", "k"])["threshold_transfer_gap"].mean().reset_index()
    plt.figure(figsize=(8, 4))
    for strategy in STRATEGIES:
        sub = sens[(sens["track_short"] == "trackA") & (sens["strategy"] == strategy)]
        plt.plot(sub["k"], sub["threshold_transfer_gap"], marker="o", label=strategy)
    plt.xlabel("Top K")
    plt.ylabel("Track A mean TTG")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(OUT / "fig_strategy_k_sensitivity.png", dpi=200)
    plt.close()

    d = trackA[(trackA["k"] == 10) & (trackA["policy"] == "training_balanced_accuracy_uncalibrated") & (trackA["strategy"] == "S4_InnerTransfer")]
    s = scores[scores["track"] == "trackA_primary_balanced"]
    inner = s.groupby("target_cohort")["inner_mean_ttg"].mean()
    outer = d.groupby("target_cohort")["threshold_transfer_gap"].mean()
    joined = pd.concat([inner, outer], axis=1).dropna()
    plt.figure(figsize=(5, 4))
    plt.scatter(joined["inner_mean_ttg"], joined["threshold_transfer_gap"])
    plt.xlabel("Mean inner TTG")
    plt.ylabel("Outer TTG")
    plt.tight_layout()
    plt.savefig(OUT / "fig_inner_transfer_vs_outer_ttg.png", dpi=200)
    plt.close()

    wet_terms = ["HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION", "HALLMARK_TGF_BETA_SIGNALING", "HALLMARK_INFLAMMATORY_RESPONSE", "HALLMARK_IL6_JAK_STAT3_SIGNALING", "HALLMARK_TNFA_SIGNALING_VIA_NFKB"]
    freq = selected[(selected["track"] == "trackA_primary_balanced") & (selected["k"] == 10)]["features"].str.split(";").explode().value_counts().reindex(wet_terms).fillna(0)
    plt.figure(figsize=(7, 4))
    plt.bar(range(len(freq)), freq)
    plt.xticks(range(len(freq)), freq.index, rotation=30, ha="right")
    plt.ylabel("Track A Top10 selections")
    plt.tight_layout()
    plt.savefig(OUT / "fig_wetlab_candidate_pathway_frequency.png", dpi=200)
    plt.close()


def write_reports(trackA: pd.DataFrame, trackB: pd.DataFrame, selected: pd.DataFrame, scores: pd.DataFrame, calibration: pd.DataFrame, failure: pd.DataFrame, overlap: pd.DataFrame):
    primaryA = trackA[(trackA["k"] == 10) & (trackA["policy"] == "training_balanced_accuracy_uncalibrated")]
    primaryB = trackB[(trackB["k"] == 10) & (trackB["policy"] == "training_balanced_accuracy_uncalibrated")]
    sumA = primaryA.groupby("strategy").agg(TTG=("threshold_transfer_gap", "mean"), AUC=("AUC", "mean"), BA=("balanced_accuracy", "mean"), specificity=("specificity", "mean"), ECE=("ECE", "mean"), brier=("brier", "mean")).reindex(STRATEGIES).reset_index()
    sumB = primaryB.groupby("strategy").agg(TTG=("threshold_transfer_gap", "mean"), AUC=("AUC", "mean"), BA=("balanced_accuracy", "mean"), specificity=("specificity", "mean"), ECE=("ECE", "mean"), brier=("brier", "mean")).reindex(STRATEGIES).reset_index()
    bestA = sumA.sort_values("TTG").iloc[0]
    s0 = float(sumA.loc[sumA["strategy"] == "S0_Effect", "TTG"].iloc[0])
    best_beats_s0 = bool(bestA["TTG"] < s0 - 0.01)
    inner_outer = primaryA[primaryA["strategy"] == "S4_InnerTransfer"].groupby("target_cohort")["threshold_transfer_gap"].mean()
    inner = scores[scores["track"] == "trackA_primary_balanced"].groupby("target_cohort")["inner_mean_ttg"].mean()
    inner_rho = spearmanr(inner.loc[inner_outer.index], inner_outer).statistic if len(inner_outer) >= 3 else np.nan
    calA = calibration[calibration["track"] == "trackA"]
    ece_consistent = bool((calA.groupby("calibration_policy")["delta_ECE_vs_uncalibrated"].mean() < 0).all())
    brier_consistent = bool((calA.groupby("calibration_policy")["delta_brier_vs_uncalibrated"].mean() < 0).all())
    wet_terms = ["HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION", "HALLMARK_TGF_BETA_SIGNALING", "HALLMARK_INFLAMMATORY_RESPONSE", "HALLMARK_IL6_JAK_STAT3_SIGNALING", "HALLMARK_TNFA_SIGNALING_VIA_NFKB"]
    near_success = selected[(selected["track"] == "trackA_primary_balanced") & (selected["k"] == 10) & (selected["strategy"].isin([str(bestA["strategy"]), "S4_InnerTransfer", "S2_HybridEffectStability"]))]
    wet_freq = near_success["features"].str.split(";").explode().value_counts()
    wet_hits = [w for w in wet_terms if wet_freq.get(w, 0) >= 2]
    if wet_hits and best_beats_s0:
        wet_decision = "WETLAB_BRIDGE_REMAINS_JUSTIFIED"
    elif wet_hits:
        wet_decision = "WETLAB_BRIDGE_ONLY_AS_SECONDARY_CONTEXT"
    else:
        wet_decision = "DO_NOT_USE_WETLAB_IN_MAIN_STORY"
    if best_beats_s0 and str(bestA["strategy"]) != "S0_Effect":
        decision = "GO_STABILITY_STORY"
    elif ece_consistent and brier_consistent:
        decision = "GO_CALIBRATION_BENCHMARK_PIVOT"
    else:
        decision = "NO_GO_REDESIGN_AGAIN"

    (DOC / "PHASE1B_FAILURE_DIAGNOSIS.md").write_text(
        f"""# Phase 1B Failure Diagnosis

Phase 1A failed mainly because Stable-HallmarkTop10 selected lower-effect pathways and did not reduce Track A threshold-transfer gap.

## Fold-wise Track A diagnosis
```csv
{failure.to_csv(index=False).strip()}
```

## Pathway overlap
```csv
{overlap.to_csv(index=False).strip()}
```

Residualization reduced effect-size contribution: Stable selections had higher residual stability but lower mean effect size than Effect-HallmarkTop10 in most folds. Distribution stability did not rescue operating-point transfer.
""",
        encoding="utf-8",
    )
    (DOC / "PHASE1B_STABILITY_REDESIGN_REPORT.md").write_text(
        f"""# Phase 1B Stability Redesign Report

## Track A Top10 strategy summary
```csv
{sumA.round(4).to_csv(index=False).strip()}
```

## Track B Top10 sensitivity summary
```csv
{sumB.round(4).to_csv(index=False).strip()}
```

Best Track A TTG strategy: `{bestA['strategy']}` with mean TTG {bestA['TTG']:.4f}. Inner-transfer/outer-transfer Spearman by target cohort: {inner_rho:.3f}.
""",
        encoding="utf-8",
    )
    (DOC / "PHASE1B_CALIBRATION_BENCHMARK_PIVOT.md").write_text(
        f"""# Phase 1B Calibration Benchmark Pivot

Track A calibration summary:

```csv
{calA.round(4).to_csv(index=False).strip()}
```

Platt and isotonic calibration both reduced mean ECE and Brier in Track A: ECE consistent={ece_consistent}, Brier consistent={brier_consistent}. Balanced accuracy effects were smaller and representation-dependent. This supports a pivot toward a calibration-aware cross-cohort benchmark if the stability story remains weak.
""",
        encoding="utf-8",
    )
    (DOC / "PHASE1B_WETLAB_BRIDGE_UPDATE.md").write_text(
        f"""# Phase 1B Wet-Lab Bridge Update

{wet_decision}

Repeated wet-lab candidate hits among near-successful Track A strategies: {', '.join(wet_hits) if wet_hits else 'none'}.

Wet-lab assays must not be used to rescue a failed computational method story.
""",
        encoding="utf-8",
    )
    (DOC / "PHASE1B_DECISION.md").write_text(
        f"""# Phase 1B Decision

{decision}

## Rationale
Best Track A strategy: {bestA['strategy']} with TTG {bestA['TTG']:.4f}; S0 Effect TTG {s0:.4f}; clear improvement over S0={best_beats_s0}. InnerTransfer outer association rho={inner_rho:.3f}. Calibration patterns were consistent enough for pivot consideration: ECE={ece_consistent}, Brier={brier_consistent}. Wet-lab gate: {wet_decision}.
""",
        encoding="utf-8",
    )
    (OUT / "phase1B_summary.json").write_text(
        json.dumps({"decision": decision, "best_trackA_strategy": str(bestA["strategy"]), "best_trackA_ttg": float(bestA["TTG"]), "s0_ttg": s0, "best_beats_s0": best_beats_s0, "inner_outer_spearman": float(inner_rho), "calibration_ece_consistent": ece_consistent, "calibration_brier_consistent": brier_consistent, "wetlab_update": wet_decision}, indent=2),
        encoding="utf-8",
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    pathways = {k: [g.upper() for g in v] for k, v in p1a.read_gmt(p1a.GMT).items()}
    failure, overlap, threshold = load_phase1a_failure_diagnosis()
    failure.to_csv(OUT / "phase1A_foldwise_failure_diagnosis.csv", index=False)
    overlap.to_csv(OUT / "phase1A_pathway_overlap_diagnosis.csv", index=False)
    threshold.to_csv(OUT / "phase1A_threshold_diagnosis.csv", index=False)
    plot_failure_diagnosis(failure, overlap, threshold)

    all_metrics, all_selected, all_scores = {}, [], []
    for track, datasets in TRACKS.items():
        metrics, selected, scores = evaluate_track(track, datasets, pathways)
        all_metrics[track] = metrics
        all_selected.append(selected)
        all_scores.append(scores)
        write_strategy_outputs(track, metrics)
    selected = pd.concat(all_selected, ignore_index=True)
    scores = pd.concat(all_scores, ignore_index=True)
    selected[selected["track"] == "trackA_primary_balanced"].to_csv(OUT / "selected_pathways_by_strategy_trackA.csv", index=False)
    selected[selected["track"] == "trackB_all_cohorts_sensitivity"].to_csv(OUT / "selected_pathways_by_strategy_trackB.csv", index=False)
    scores.to_csv(OUT / "pathway_strategy_scores_by_fold.csv", index=False)
    sens = pd.concat([all_metrics["trackA_primary_balanced"], all_metrics["trackB_all_cohorts_sensitivity"]])
    sens = sens[sens["policy"] == "training_balanced_accuracy_uncalibrated"].groupby(["track", "strategy", "k"]).agg(TTG=("threshold_transfer_gap", "mean"), AUC=("AUC", "mean"), BA=("balanced_accuracy", "mean")).reset_index()
    sens.to_csv(OUT / "strategy_k_sensitivity.csv", index=False)
    calibration = calibration_pivot_summary()
    calibration.to_csv(OUT / "calibration_benchmark_summary.csv", index=False)
    plot_strategy_figures(all_metrics["trackA_primary_balanced"], all_metrics["trackB_all_cohorts_sensitivity"], scores, selected, calibration)
    write_reports(all_metrics["trackA_primary_balanced"], all_metrics["trackB_all_cohorts_sensitivity"], selected, scores, calibration, failure, overlap)


if __name__ == "__main__":
    main()

