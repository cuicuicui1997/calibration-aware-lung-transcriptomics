from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scipy.stats import spearmanr, wasserstein_distance
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from stablepath.metrics import binary_metrics, expected_calibration_error, threshold_transfer_gap, youden_threshold, best_threshold_by_balanced_accuracy
from stablepath.pathway_scoring import read_gmt


SEED = 20260619
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.linear_model._logistic")
TRACKS = {
    "trackA_primary_balanced": ["GSE19804", "GSE10072", "GSE19188", "GSE18842"],
    "trackB_all_cohorts_sensitivity": ["GSE19804", "GSE10072", "GSE19188", "GSE18842", "GSE31210"],
}
OUT = ROOT / "results" / "phase1A_minimum_experiment"
DOC = ROOT / "docs" / "phase1A_minimum_experiment"
GMT = ROOT / "data" / "gene_sets" / "h.all.v2026.1.Hs.symbols.gmt"
PROCESSED = ROOT / "data" / "processed" / "geo"


def load_data(dataset_ids: list[str]) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    xs = []
    ys = []
    cohorts = []
    common: set[str] | None = None
    for ds in dataset_ids:
        expr = pd.read_csv(PROCESSED / f"{ds}_gene_expression.csv", index_col=0)
        expr.index = expr.index.astype(str).str.upper()
        pheno = pd.read_csv(PROCESSED / f"{ds}_phenotype.csv")
        expr = expr.loc[:, pheno["sample_id"].tolist()]
        common = set(expr.index) if common is None else common.intersection(expr.index)
        xs.append(expr)
        ys.append(pd.Series((pheno["label"] == "tumor").astype(int).to_numpy(), index=pheno["sample_id"]))
        cohorts.append(pd.Series(ds, index=pheno["sample_id"]))
    common_list = sorted(common or [])
    x = pd.concat([e.loc[common_list].T for e in xs], axis=0)
    y = pd.concat(ys).loc[x.index]
    c = pd.concat(cohorts).loc[x.index]
    return x, y, c


def robust_fit_transform(x_train: pd.DataFrame, x_target: pd.DataFrame):
    med = x_train.median(axis=0)
    q1 = x_train.quantile(0.25, axis=0)
    q3 = x_train.quantile(0.75, axis=0)
    iqr = (q3 - q1).replace(0, np.nan).fillna(1.0)
    return (x_train - med) / iqr, (x_target - med) / iqr


def pathway_activity(z: pd.DataFrame, pathways: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = {}
    cov = []
    genes = set(z.columns)
    for p, members in pathways.items():
        members = [m.upper() for m in members]
        present = [g for g in members if g in genes]
        rate = len(present) / len(members) if members else 0
        usable = len(present) >= 10 and rate >= 0.30
        cov.append({"pathway": p, "pathway_size": len(members), "present_genes": len(present), "coverage": rate, "usable": usable})
        if usable:
            rows[p] = z[present].mean(axis=1)
    return pd.DataFrame(rows, index=z.index), pd.DataFrame(cov)


def cohen(values: pd.Series, labels: pd.Series) -> float:
    a = values[labels == 1].astype(float)
    b = values[labels == 0].astype(float)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return 0.0 if pooled == 0 or np.isnan(pooled) else float((a.mean() - b.mean()) / pooled)


def effect_table(features: pd.DataFrame, y: pd.Series, cohorts: pd.Series) -> pd.DataFrame:
    rows = []
    for feat in features.columns:
        for cohort in sorted(cohorts.unique()):
            idx = cohorts == cohort
            rows.append({"feature": feat, "cohort": cohort, "effect_size": cohen(features.loc[idx, feat], y.loc[idx])})
    return pd.DataFrame(rows)


def stability_scores(pa: pd.DataFrame, y: pd.Series, cohorts: pd.Series, coverage: pd.DataFrame, fold: str) -> pd.DataFrame:
    eff = effect_table(pa, y, cohorts)
    pivot = eff.pivot(index="feature", columns="cohort", values="effect_size")
    abs_eff = pivot.abs()
    ranks = abs_eff.rank(axis=0, ascending=False, method="average")
    rows = []
    for p in pivot.index:
        vals = pivot.loc[p].dropna()
        direction = abs(np.mean(np.sign(vals))) if len(vals) else 0
        mean_effect = float(np.mean(np.abs(vals))) if len(vals) else 0
        denom = max(len(vals) - 1, 1)
        rank_stab = float(1 - min(np.std(ranks.loc[p].dropna(), ddof=0) / denom, 1))
        distances = []
        for cls in [0, 1]:
            cohort_names = sorted(cohorts.unique())
            for i, c1 in enumerate(cohort_names):
                for c2 in cohort_names[i + 1 :]:
                    a = pa.loc[(cohorts == c1) & (y == cls), p].dropna()
                    b = pa.loc[(cohorts == c2) & (y == cls), p].dropna()
                    if len(a) and len(b):
                        distances.append(wasserstein_distance(a, b))
        dist_stab = float(1 / (1 + np.mean(distances))) if distances else 0.0
        raw = 0.35 * direction + 0.35 * rank_stab + 0.30 * dist_stab
        cov_row = coverage[coverage["pathway"] == p].iloc[0].to_dict()
        rows.append(
            {
                "fold_target": fold,
                "pathway": p,
                "mean_effect_size": mean_effect,
                "direction_consistency": direction,
                "rank_stability": rank_stab,
                "distribution_stability": dist_stab,
                "raw_stability": raw,
                "pathway_coverage": cov_row["coverage"],
                "pathway_size": cov_row["pathway_size"],
                "present_genes": cov_row["present_genes"],
            }
        )
    out = pd.DataFrame(rows)
    if len(out) >= 2 and out["mean_effect_size"].std() > 0:
        x = np.c_[np.ones(len(out)), out["mean_effect_size"].to_numpy()]
        beta = np.linalg.lstsq(x, out["raw_stability"].to_numpy(), rcond=None)[0]
        residual = out["raw_stability"].to_numpy() - x @ beta
    else:
        residual = out["raw_stability"].to_numpy() - out["raw_stability"].mean()
    out["residual_stability"] = residual
    lo, hi = float(np.min(residual)), float(np.max(residual))
    out["residual_stability_0_1"] = 0.5 if hi == lo else (residual - lo) / (hi - lo)
    return out.sort_values("residual_stability_0_1", ascending=False)


def fit_model(x, y):
    return LogisticRegression(class_weight="balanced", penalty="l2", solver="liblinear", C=1.0, max_iter=5000, random_state=SEED).fit(x, y)


def predict(model, x):
    return model.predict_proba(x)[:, 1]


def metric_record(track, fold, representation, policy, y_target, p_target, selected_threshold, extra=None):
    rec = {"track": track, "target_cohort": fold, "representation": representation, "policy": policy}
    try:
        rec["AUC"] = roc_auc_score(y_target, p_target)
    except Exception:
        rec["AUC"] = np.nan
    rec.update(binary_metrics(y_target, p_target, selected_threshold))
    rec["ECE"] = expected_calibration_error(y_target, p_target)
    rec["selected_threshold"] = selected_threshold
    rec.update(threshold_transfer_gap(y_target, p_target, selected_threshold))
    if extra:
        rec.update(extra)
    return rec


def eval_rep(track, fold, rep, x_train, y_train, x_target, y_target):
    rows = []
    model = fit_model(x_train, y_train)
    p_train = predict(model, x_train)
    p_target = predict(model, x_target)
    youden_t, _ = youden_threshold(y_train, p_train)
    ba_t, _ = best_threshold_by_balanced_accuracy(y_train, p_train)
    rows.append(metric_record(track, fold, rep, "fixed_0.5_uncalibrated", y_target, p_target, 0.5))
    rows.append(metric_record(track, fold, rep, "training_youden_uncalibrated", y_target, p_target, youden_t))
    rows.append(metric_record(track, fold, rep, "training_balanced_accuracy_uncalibrated", y_target, p_target, ba_t))
    for method, name in [("sigmoid", "platt"), ("isotonic", "isotonic")]:
        cv = min(3, int(min(np.bincount(np.asarray(y_train, dtype=int)))))
        if cv >= 2:
            cal = CalibratedClassifierCV(estimator=fit_model(x_train, y_train), method=method, cv=cv)
            cal.fit(x_train, y_train)
            p_cal = cal.predict_proba(x_target)[:, 1]
            rows.append(metric_record(track, fold, rep, f"{name}_fixed_0.5", y_target, p_cal, 0.5, {"calibration_cv": cv}))
    return rows


def selected_representations(z_train, z_target, y_train, cohorts_train, pa_train, pa_target, stab):
    gene_eff = effect_table(z_train, y_train, cohorts_train).assign(abs_effect=lambda d: d.effect_size.abs())
    gene_rank = gene_eff.groupby("feature")["abs_effect"].mean().sort_values(ascending=False)
    path_eff = stab.set_index("pathway")["mean_effect_size"].sort_values(ascending=False)
    stable_rank = stab.set_index("pathway")["residual_stability_0_1"].sort_values(ascending=False)
    reps = {
        "Gene-Top50": (z_train[gene_rank.head(50).index], z_target[gene_rank.head(50).index], list(gene_rank.head(50).index)),
        "Gene-Top10": (z_train[gene_rank.head(10).index], z_target[gene_rank.head(10).index], list(gene_rank.head(10).index)),
        "All-Hallmark": (pa_train, pa_target, list(pa_train.columns)),
        "Effect-HallmarkTop10": (pa_train[path_eff.head(10).index], pa_target[path_eff.head(10).index], list(path_eff.head(10).index)),
        "Stable-HallmarkTop10": (pa_train[stable_rank.head(10).index], pa_target[stable_rank.head(10).index], list(stable_rank.head(10).index)),
    }
    return reps, gene_rank, path_eff, stable_rank


def single_pathway_analysis(track, fold, pa_train, y_train, pa_target, y_target, stab):
    rows = []
    for p in pa_train.columns:
        res = eval_rep(track, fold, f"SinglePathway::{p}", pa_train[[p]], y_train, pa_target[[p]], y_target)
        row = next(r for r in res if r["policy"] == "training_balanced_accuracy_uncalibrated")
        s = stab[stab["pathway"] == p].iloc[0].to_dict()
        rows.append({**row, **{k: s[k] for k in ["pathway", "mean_effect_size", "raw_stability", "residual_stability", "residual_stability_0_1", "pathway_coverage", "pathway_size", "present_genes"]}})
    return pd.DataFrame(rows)


def regression_results(track, single_df):
    rows = []
    for target, df in single_df.groupby("target_cohort"):
        y = df["threshold_transfer_gap"].to_numpy(float)
        cols = ["mean_effect_size", "residual_stability_0_1", "pathway_coverage", "pathway_size"]
        x = df[cols].to_numpy(float)
        x = np.c_[np.ones(len(x)), x]
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        pred = x @ beta
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - np.sum((y - pred) ** 2) / ss_tot if ss_tot else np.nan
        rho, p = spearmanr(df["residual_stability_0_1"], df["threshold_transfer_gap"])
        # partial Spearman via residuals after linear control for mean effect
        mx = np.c_[np.ones(len(df)), df["mean_effect_size"].to_numpy(float)]
        ry = y - mx @ np.linalg.lstsq(mx, y, rcond=None)[0]
        rs = df["residual_stability_0_1"].to_numpy(float) - mx @ np.linalg.lstsq(mx, df["residual_stability_0_1"].to_numpy(float), rcond=None)[0]
        prho, pp = spearmanr(rs, ry)
        rows.append({"track": track, "target_cohort": target, "n_pathways": len(df), "r2": r2, "spearman_residual_stability_vs_ttg": rho, "spearman_p": p, "partial_spearman_control_mean_effect": prho, "partial_spearman_p": pp, **{f"coef_{c}": beta[i + 1] for i, c in enumerate(cols)}})
    return pd.DataFrame(rows)


def effect_stability_groups(track, fold, pa_train, y_train, pa_target, y_target, stab):
    df = stab.copy()
    high = df["mean_effect_size"].quantile(2 / 3)
    low = df["mean_effect_size"].quantile(1 / 3)
    med = df[(df["mean_effect_size"] >= low) & (df["mean_effect_size"] < high)]
    groups = {}
    for prefix, part in [("HE", df[df["mean_effect_size"] >= high]), ("ME", med)]:
        if len(part) >= 4:
            m = part["residual_stability_0_1"].median()
            groups[f"{prefix}-HS"] = part[part["residual_stability_0_1"] >= m]["pathway"].tolist()
            groups[f"{prefix}-LS"] = part[part["residual_stability_0_1"] < m]["pathway"].tolist()
    rows = []
    for group, feats in groups.items():
        if len(feats) >= 2:
            r = eval_rep(track, fold, group, pa_train[feats], y_train, pa_target[feats], y_target)
            row = next(x for x in r if x["policy"] == "training_balanced_accuracy_uncalibrated")
            row["group"] = group
            row["n_pathways"] = len(feats)
            rows.append(row)
    return rows


def plot_outputs(track_name, outdir, main, single, group):
    import matplotlib.pyplot as plt

    prefix = "trackA" if track_name.startswith("trackA") else "trackB"
    plot_dir = OUT
    fixed = main[main["policy"] == "training_balanced_accuracy_uncalibrated"]
    plt.figure(figsize=(8, 4))
    reps = list(fixed["representation"].drop_duplicates())
    vals = [fixed.loc[fixed["representation"] == r, "threshold_transfer_gap"].mean() for r in reps]
    errs = [fixed.loc[fixed["representation"] == r, "threshold_transfer_gap"].std(ddof=0) for r in reps]
    plt.bar(range(len(reps)), vals, yerr=errs, capsize=3)
    plt.xticks(range(len(reps)), reps, rotation=25, ha="right")
    plt.ylabel("Threshold-transfer gap")
    plt.tight_layout()
    plt.savefig(plot_dir / f"fig_{prefix}_representation_vs_ttg.png", dpi=200)
    plt.close()
    plt.figure(figsize=(5, 4))
    x = single["residual_stability_0_1"].to_numpy(float)
    y = single["threshold_transfer_gap"].to_numpy(float)
    plt.scatter(x, y, s=18, alpha=0.7)
    if len(x) >= 2:
        coef = np.polyfit(x, y, 1)
        xs = np.linspace(np.nanmin(x), np.nanmax(x), 100)
        plt.plot(xs, coef[0] * xs + coef[1], color="black", linewidth=1)
    plt.xlabel("Residual stability [0,1]")
    plt.ylabel("Threshold-transfer gap")
    plt.tight_layout()
    plt.savefig(plot_dir / f"fig_{prefix}_stability_vs_transfer_error.png", dpi=200)
    plt.close()
    cal = main[main["policy"].isin(["fixed_0.5_uncalibrated", "platt_fixed_0.5", "isotonic_fixed_0.5"])]
    plt.figure(figsize=(8, 4))
    reps = list(cal["representation"].drop_duplicates())
    policies = list(cal["policy"].drop_duplicates())
    width = 0.8 / max(len(policies), 1)
    positions = np.arange(len(reps))
    for i, pol in enumerate(policies):
        vals = [cal.loc[(cal["representation"] == r) & (cal["policy"] == pol), "ECE"].mean() for r in reps]
        plt.bar(positions + i * width, vals, width=width, label=pol)
    plt.xticks(positions + width * (len(policies) - 1) / 2, reps, rotation=25, ha="right")
    plt.ylabel("ECE")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(plot_dir / f"fig_{prefix}_calibration_comparison.png", dpi=200)
    plt.close()
    plt.figure(figsize=(6, 4))
    if len(group):
        groups = list(group["group"].drop_duplicates())
        vals = [group.loc[group["group"] == g, "threshold_transfer_gap"].mean() for g in groups]
        errs = [group.loc[group["group"] == g, "threshold_transfer_gap"].std(ddof=0) for g in groups]
        plt.bar(range(len(groups)), vals, yerr=errs, capsize=3)
        plt.xticks(range(len(groups)), groups)
        plt.ylabel("Threshold-transfer gap")
    else:
        plt.text(0.5, 0.5, "No group results", ha="center")
    plt.tight_layout()
    plt.savefig(plot_dir / f"fig_{prefix}_effect_stability_groups.png", dpi=200)
    plt.close()


def run_track(track_name, dataset_ids, pathways):
    outdir = OUT / track_name
    outdir.mkdir(parents=True, exist_ok=True)
    x, y, cohorts = load_data(dataset_ids)
    main_rows, selected_rows, stab_rows, single_rows, group_rows = [], [], [], [], []
    for target in dataset_ids:
        train_idx = cohorts != target
        target_idx = cohorts == target
        z_train, z_target = robust_fit_transform(x.loc[train_idx], x.loc[target_idx])
        y_train, y_target = y.loc[train_idx], y.loc[target_idx]
        cohorts_train = cohorts.loc[train_idx]
        pa_train, cov = pathway_activity(z_train, pathways)
        pa_target, _ = pathway_activity(z_target, pathways)
        pa_target = pa_target[pa_train.columns]
        stab = stability_scores(pa_train, y_train, cohorts_train, cov, target)
        stab_rows.extend(stab.to_dict("records"))
        reps, _, _, _ = selected_representations(z_train, z_target, y_train, cohorts_train, pa_train, pa_target, stab)
        for rep, (xr, xt, feats) in reps.items():
            selected_rows.append({"track": track_name, "target_cohort": target, "representation": rep, "n_features": len(feats), "features": ";".join(feats)})
            main_rows.extend(eval_rep(track_name, target, rep, xr, y_train, xt, y_target))
        sp = single_pathway_analysis(track_name, target, pa_train, y_train, pa_target, y_target, stab)
        single_rows.extend(sp.to_dict("records"))
        group_rows.extend(effect_stability_groups(track_name, target, pa_train, y_train, pa_target, y_target, stab))
    main = pd.DataFrame(main_rows)
    stabdf = pd.DataFrame(stab_rows)
    selected = pd.DataFrame(selected_rows)
    single = pd.DataFrame(single_rows)
    reg = regression_results(track_name, single)
    group = pd.DataFrame(group_rows)
    main.to_csv(outdir / "main_metrics.csv", index=False)
    main[["track", "target_cohort", "representation", "policy", "threshold_transfer_gap", "threshold_shift", "selected_threshold", "oracle_target_threshold"]].to_csv(outdir / "threshold_transfer_gap.csv", index=False)
    main[["track", "target_cohort", "representation", "policy", "brier", "ECE", "balanced_accuracy"]].to_csv(outdir / "calibration_metrics.csv", index=False)
    stabdf.to_csv(outdir / "pathway_stability_scores_by_fold.csv", index=False)
    selected.to_csv(outdir / "selected_features_by_fold.csv", index=False)
    single.to_csv(outdir / "single_pathway_transfer_analysis.csv", index=False)
    reg.to_csv(outdir / "stability_regression_results.csv", index=False)
    group.to_csv(outdir / "effect_stability_group_results.csv", index=False)
    plot_outputs(track_name, outdir, main, single, group)
    return {"main": main, "stab": stabdf, "selected": selected, "single": single, "reg": reg, "group": group}


def write_reports(results):
    DOC.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for track, res in results.items():
        m = res["main"]
        base = m[m["policy"] == "training_balanced_accuracy_uncalibrated"].groupby("representation").agg(AUC=("AUC", "mean"), BA=("balanced_accuracy", "mean"), TTG=("threshold_transfer_gap", "mean"), ECE=("ECE", "mean")).reset_index()
        summaries[track] = base
    stable_selected = pd.concat([r["selected"] for r in results.values()])
    stable_paths = stable_selected[stable_selected["representation"] == "Stable-HallmarkTop10"]["features"].str.split(";").explode().value_counts()
    wetlab_terms = ["HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION", "HALLMARK_TGF_BETA_SIGNALING", "HALLMARK_INFLAMMATORY_RESPONSE", "HALLMARK_IL6_JAK_STAT3_SIGNALING", "HALLMARK_TNFA_SIGNALING_VIA_NFKB"]
    wetlab_hits = [p for p in wetlab_terms if stable_paths.get(p, 0) >= 2]
    if wetlab_hits:
        wet = "WETLAB_BRIDGE_JUSTIFIED"
        wet_body = f"{wet}\n\nRepeatedly selected/high-ranked pathways include: {', '.join(wetlab_hits)}. Existing wet-lab assays can support biological consistency only, not clinical model utility."
    else:
        wet = "DO_NOT_FORCE_WETLAB_VALIDATION"
        wet_body = f"{wet}\n\nThe specified ECM/EMT/TGF-beta/inflammatory signals were not repeatedly selected enough to justify forcing wet-lab validation."
    (DOC / "PHASE1A_WETLAB_BRIDGE_GATE.md").write_text("# Phase 1A Wet-Lab Bridge Gate\n\n" + wet_body + "\n", encoding="utf-8")

    trackA = summaries["trackA_primary_balanced"]
    trackB = summaries["trackB_all_cohorts_sensitivity"]
    def ttg(rep, table): return float(table.loc[table["representation"] == rep, "TTG"].iloc[0])
    stable_better_a = ttg("Stable-HallmarkTop10", trackA) < ttg("Effect-HallmarkTop10", trackA)
    stable_better_b = ttg("Stable-HallmarkTop10", trackB) < ttg("Effect-HallmarkTop10", trackB)
    reg_all = pd.concat([r["reg"] for r in results.values()])
    assoc = float(reg_all["partial_spearman_control_mean_effect"].median())
    decision = "GO_WITH_CAUTION" if (stable_better_a and (stable_better_b or abs(assoc) >= 0.20)) else "NO_GO_REDESIGN"
    (DOC / "PHASE1A_DECISION.md").write_text(f"""# Phase 1A Decision

{decision}

## Rationale
Track A and Track B completed. Stable-HallmarkTop10 vs Effect-HallmarkTop10 TTG improvement: Track A={stable_better_a}, Track B={stable_better_b}. Median partial Spearman between residual stability and transfer error controlling MeanEffect: {assoc:.3f}. GSE31210 remains a sensitivity caution.
""", encoding="utf-8")
    report = "# Phase 1A Minimum Experiment Report\n\n"
    for track, table in summaries.items():
        report += f"## {track}\n\n```csv\n{table.to_csv(index=False).strip()}\n```\n\n"
    report += f"## Top Stable-HallmarkTop10 Selected Pathways\n\n```text\n{stable_paths.head(15).to_string()}\n```\n\n## Wet-lab bridge\n{wet}\n\n## Notes\nRobustScaler-style median/IQR normalization was fitted inside each meta-training fold only. Calibration used cross-validated Platt/isotonic fitting inside meta-training folds. Bootstrap intervals were not computed in Phase 1A to keep the feasibility run focused.\n"
    (DOC / "PHASE1A_MINIMUM_EXPERIMENT_REPORT.md").write_text(report, encoding="utf-8")
    (OUT / "phase1A_summary.json").write_text(json.dumps({"decision": decision, "wetlab_gate": wet, "trackA_stable_ttg_better": stable_better_a, "trackB_stable_ttg_better": stable_better_b, "median_partial_spearman": assoc}, indent=2), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pathways = {k: [g.upper() for g in v] for k, v in read_gmt(GMT).items()}
    results = {track: run_track(track, ds, pathways) for track, ds in TRACKS.items()}
    write_reports(results)


if __name__ == "__main__":
    main()

