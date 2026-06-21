from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_primary_benchmark as p1a
import simulate_target_site_calibration as p1d


OUT = ROOT / "results" / "phase2B_100repeat_confirmation"
TRACK_OUT = OUT / "trackA_100repeats"
DOC = ROOT / "docs" / "phase2B_100repeat_confirmation"
DATASETS = ["GSE19804", "GSE10072", "GSE19188", "GSE18842"]
SIZES = [3, 5, 10, 15]
REPEATS = 100
KEY_POLICIES = [
    "Z1_uncalibrated_meta_training_BA",
    "T1_target_threshold_only",
    "T2_target_platt_fixed_0.5",
    "T4_target_isotonic_fixed_0.5",
    "T5_target_isotonic_target_BA",
]


def mean_policy_table(path: Path, label: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    out = d[d["policy"].isin(KEY_POLICIES)].groupby("policy")[["balanced_accuracy", "ECE", "brier", "specificity", "recall", "f1"]].mean().reset_index()
    out.insert(0, "repeat_run", label)
    return out


def main() -> None:
    TRACK_OUT.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    p1d.REPEATS = REPEATS
    pathways = {k: [g.upper() for g in v] for k, v in p1a.read_gmt(p1a.GMT).items()}
    df = p1d.run_track("trackA_primary", DATASETS, SIZES, pathways)
    summary, sample, policy, rep = p1d.write_track_outputs("phase2B_100repeat_confirmation/trackA_100repeats", df)
    # write_track_outputs nests by track name; mirror files to required directory.
    nested = OUT / "trackA_100repeats"
    df.to_csv(TRACK_OUT / "repeat_level_metrics.csv", index=False)
    summary.to_csv(TRACK_OUT / "summary_metrics.csv", index=False)
    policy.to_csv(TRACK_OUT / "policy_comparison.csv", index=False)
    sample.to_csv(TRACK_OUT / "sample_size_response.csv", index=False)
    rep.to_csv(TRACK_OUT / "representation_calibration_benefit.csv", index=False)

    old = mean_policy_table(ROOT / "results/phase1D_target_site_calibration/trackA_primary/repeat_level_metrics.csv", "phase1D_50")
    new = mean_policy_table(TRACK_OUT / "repeat_level_metrics.csv", "phase2B_100")
    wide = old.merge(new, on="policy", suffixes=("_50", "_100"))
    for m in ["balanced_accuracy", "ECE", "brier", "specificity", "recall", "f1"]:
        wide[f"delta_{m}_100_minus_50"] = wide[f"{m}_100"] - wide[f"{m}_50"]
    wide["material_change"] = (
        (wide["delta_balanced_accuracy_100_minus_50"].abs() > 0.03)
        | (wide["delta_ECE_100_minus_50"].abs() > 0.03)
        | (wide["delta_brier_100_minus_50"].abs() > 0.03)
    )
    rank50 = old[old["policy"].isin(KEY_POLICIES[1:])].sort_values("balanced_accuracy", ascending=False)["policy"].tolist()
    rank100 = new[new["policy"].isin(KEY_POLICIES[1:])].sort_values("balanced_accuracy", ascending=False)["policy"].tolist()
    ranking_changed = rank50 != rank100
    wide["policy_ranking_changed_T1_T2_T4_T5"] = ranking_changed
    wide.to_csv(OUT / "trackA_50_vs_100_comparison.csv", index=False)
    material = bool(wide["material_change"].any() or ranking_changed)
    (DOC / "PHASE2B_50_VS_100_REPEAT_CHECK.md").write_text(
        f"""# Phase 2B 50 vs 100 Repeat Check

Track A was rerun with 100 repeats.

Material metric changes: {bool(wide['material_change'].any())}
Policy ranking change among T1/T2/T4/T5: {ranking_changed}

```csv
{wide.round(4).to_csv(index=False).strip()}
```

Decision: {'repeat variation requires caution' if material else '100-repeat results confirm the 50-repeat conclusions'}.
""",
        encoding="utf-8",
    )
    (OUT / "trackA_100repeat_confirmation_summary.json").write_text(
        json.dumps({"repeats": REPEATS, "material_change": material, "ranking_50": rank50, "ranking_100": rank100}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

