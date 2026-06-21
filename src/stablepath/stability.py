from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


def cohen_d(values: pd.Series, labels: pd.Series, positive_label: int = 1) -> float:
    pos = values[labels == positive_label].dropna().astype(float)
    neg = values[labels != positive_label].dropna().astype(float)
    if len(pos) < 2 or len(neg) < 2:
        return 0.0
    pooled = np.sqrt(((len(pos) - 1) * pos.var(ddof=1) + (len(neg) - 1) * neg.var(ddof=1)) / (len(pos) + len(neg) - 2))
    if pooled == 0 or np.isnan(pooled):
        return 0.0
    return float((pos.mean() - neg.mean()) / pooled)


def _wasserstein_1d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return np.nan
    qs = np.linspace(0, 1, 101)
    return float(np.mean(np.abs(np.quantile(a, qs) - np.quantile(b, qs))))


def compute_pathway_stability(
    activity: pd.DataFrame,
    labels: pd.Series,
    cohorts: pd.Series,
    min_cohorts: int = 2,
) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    labels = labels.loc[activity.index]
    cohorts = cohorts.loc[activity.index].astype(str)
    cohort_names = sorted(cohorts.unique())
    for pathway in activity.columns:
        effects = []
        distributions: dict[tuple[str, int], np.ndarray] = {}
        for cohort in cohort_names:
            idx = cohorts == cohort
            d = cohen_d(activity.loc[idx, pathway], labels.loc[idx])
            effects.append({"cohort": cohort, "effect": d})
            for cls in [0, 1]:
                distributions[(cohort, cls)] = activity.loc[idx & (labels == cls), pathway].dropna().to_numpy()
        if len(effects) < min_cohorts:
            continue
        effect_values = np.array([e["effect"] for e in effects], dtype=float)
        direction_consistency = abs(np.mean(np.sign(effect_values)))
        mean_effect = float(np.mean(np.abs(effect_values)))
        abs_effect = pd.Series(np.abs(effect_values), index=[e["cohort"] for e in effects])
        ranks = abs_effect.rank(ascending=False, method="average").to_numpy()
        denom = max(len(ranks) - 1, 1)
        rank_stability = float(1 - min(np.std(ranks, ddof=0) / denom, 1))
        distances = []
        for cls in [0, 1]:
            for c1, c2 in itertools.combinations(cohort_names, 2):
                dist = _wasserstein_1d(distributions[(c1, cls)], distributions[(c2, cls)])
                if not np.isnan(dist):
                    distances.append(dist)
        distribution_stability = float(1 / (1 + np.mean(distances))) if distances else 0.0
        raw = 0.35 * direction_consistency + 0.35 * rank_stability + 0.30 * distribution_stability
        rows.append(
            {
                "pathway": pathway,
                "mean_effect_size": mean_effect,
                "direction_consistency": direction_consistency,
                "rank_stability": rank_stability,
                "distribution_stability": distribution_stability,
                "raw_stability": raw,
                "n_meta_training_cohorts": len(cohort_names),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    x = out["mean_effect_size"].to_numpy()
    y = out["raw_stability"].to_numpy()
    if len(out) >= 2 and np.std(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        residual = y - (slope * x + intercept)
    else:
        residual = y - y.mean()
    out["residual_stability"] = residual
    rmin, rmax = float(np.min(residual)), float(np.max(residual))
    out["residual_stability_0_1"] = 0.5 if rmax == rmin else (residual - rmin) / (rmax - rmin)
    return out.sort_values("residual_stability_0_1", ascending=False).reset_index(drop=True)
