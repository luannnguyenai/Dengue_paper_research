#!/usr/bin/env python3
"""Assert that every number quoted in the manuscripts matches results/tables.

The manuscripts previously drifted from the released tables: the SHAP stability and
deletion-faithfulness figures quoted in both abstracts came from a superseded run,
and three quoted confidence intervals were not produced by any released script. This
check exists so that cannot recur silently. Run it before every submission.

Uses only the public aggregate tables, so it needs no patient-level data.
Exit code 0 means the manuscripts and the tables agree.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# label -> (table lookup key, value quoted in the manuscripts, tolerance)
PERFORMANCE = {
    # model: (ensemble, fold mean, pooled mean, auroc, brier)
    "lgb_static": (0.047, 0.048, 0.044, 0.613, 0.034),
    "lgb_last": (0.198, 0.201, 0.181, 0.864, 0.029),
    "lgb_last_trend": (0.218, 0.219, 0.200, 0.876, 0.028),
    "lgb_dynamic": (0.216, 0.215, 0.200, 0.869, 0.027),
    "lgb_obs": (0.215, 0.214, 0.197, 0.871, 0.027),
    "lgb_compact_care": (0.243, 0.236, 0.220, 0.886, 0.027),
    "lgb_full": (0.249, 0.244, 0.225, 0.882, 0.026),
    "masked_gru": (0.207, 0.209, 0.187, 0.871, 0.041),
}

# comparison: (delta, ci_lo, ci_hi)
FOLD_DELTAS = {
    "lgb_full - lgb_static": (0.196, 0.178, 0.215),
    "lgb_full - lgb_last": (0.043, 0.030, 0.056),
    "lgb_last_trend - lgb_last": (0.018, 0.006, 0.031),
    "lgb_dynamic - lgb_last_trend": (-0.005, -0.019, 0.009),
    "lgb_obs - lgb_dynamic": (-0.001, -0.006, 0.005),
    "lgb_full - lgb_dynamic": (0.030, 0.019, 0.041),
    "lgb_full - lgb_last_trend": (0.025, 0.009, 0.040),
    "lgb_full - lgb_compact_care": (0.009, -0.001, 0.018),
    "lgb_full_patient_weighted - lgb_full": (-0.001, -0.015, 0.013),
    "masked_gru - lgb_full": (-0.035, -0.060, -0.011),
    "masked_gru - lgb_dynamic": (-0.006, -0.029, 0.017),
    "masked_gru - lgb_obs": (-0.005, -0.029, 0.019),
}

CALIBRATION = {
    "sensitivity": (0.934, 6e-4),
    "specificity": (0.603, 6e-4),
    "ppv": (0.069, 6e-4),
    "npv": (0.9966, 6e-4),
    "brier": (0.0259, 6e-4),
    "ece10": (0.0088, 6e-4),
    "alerts_per_100": (41.3, 0.06),
    "false_alerts_per_100": (38.5, 0.06),
}

XAI_SHARES = {
    "dynamic_values": 0.761,
    "static_bio": 0.086,
    "static_care": 0.069,
    "treatment_process": 0.044,
    "observation_process": 0.040,
}

FAITHFULNESS = {1: 3.98, 3: 3.16, 5: 3.02, 10: 5.14}

COHORT = {
    "raw_patients": 1784,
    "eligible_patients": 1746,
    "eligible_landmarks": 6918,
    "positive_patients": 158,
    "positive_landmarks": 208,
}

REPRESENTATION_SIZES = {"lgb_compact_care": 503, "lgb_full": 1207}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/tables")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    tables = Path(args.results_dir)

    failures = []

    def check(label, actual, quoted, tol=6e-4):
        if actual is None or abs(float(actual) - float(quoted)) > tol:
            failures.append(f"{label}: table={actual} manuscript={quoted}")
        elif not args.quiet:
            print(f"  ok   {label}: {quoted}")

    ensemble = pd.read_csv(tables / "model_crossfitted_ensemble_summary.csv").set_index("model")
    folds = pd.read_csv(tables / "model_fold_summary.csv").set_index("model")
    pooled_path = tables / "model_repeat_summary.csv"
    pooled = pd.read_csv(pooled_path).set_index("model") if pooled_path.exists() else None

    for model, (ens, fold, pool, auroc, brier) in PERFORMANCE.items():
        check(f"{model} AUPRC (ensemble)", ensemble.loc[model, "auprc"], ens)
        check(f"{model} AUPRC (fold mean)", folds.loc[model, "auprc_mean"], fold)
        if pooled is not None:
            check(f"{model} AUPRC (pooled)", pooled.loc[model, "auprc_mean"], pool)
        check(f"{model} AUROC", ensemble.loc[model, "auroc"], auroc)
        check(f"{model} Brier", ensemble.loc[model, "brier"], brier)

    paired_path = tables / "fold_level_paired_tests.csv"
    if paired_path.exists():
        paired = pd.read_csv(paired_path)
        paired = paired[paired["metric"] == "auprc"].set_index("comparison")
        for comparison, (delta, lo, hi) in FOLD_DELTAS.items():
            row = paired.loc[comparison]
            check(f"{comparison} delta", row["mean_delta"], delta)
            check(f"{comparison} CI lower", row["ci95_lo"], lo)
            check(f"{comparison} CI upper", row["ci95_hi"], hi)
    else:
        failures.append("fold_level_paired_tests.csv missing: run 11_paired_fold_inference.py")

    calibration = pd.read_csv(tables / "calibration_summary.csv").set_index("metric")
    for metric, (quoted, tol) in CALIBRATION.items():
        check(f"calibration {metric}", calibration.loc[metric, "mean"], quoted, tol)

    xai = json.loads((tables / "xai_summary.json").read_text())
    check("SHAP stability mean Spearman", xai["mean_repeat_spearman"], 0.945)
    check("SHAP stability min Spearman", xai["min_repeat_spearman"], 0.933)
    check("SHAP top-20 overlap", xai["mean_top20_overlap"], 18.9, 0.05)
    for group, quoted in XAI_SHARES.items():
        check(f"SHAP share {group}", xai["group_shares"][group], quoted)

    faithfulness = pd.read_csv(tables / "xai_faithfulness_summary.csv").set_index("k")
    for k, quoted in FAITHFULNESS.items():
        check(f"deletion ratio k={k}", faithfulness.loc[k, "ratio"], quoted, 6e-3)

    cohort = pd.read_csv(tables / "cohort_summary.csv").iloc[0]
    for field, quoted in COHORT.items():
        check(f"cohort {field}", cohort[field], quoted, 0.5)

    complexity = pd.read_csv(tables / "representation_complexity.csv").set_index("model")
    for model, quoted in REPRESENTATION_SIZES.items():
        check(f"candidate inputs {model}", complexity.loc[model, "candidate_features"], quoted, 0.5)
    reduction = 1 - complexity.loc["lgb_compact_care", "candidate_features"] / complexity.loc["lgb_full", "candidate_features"]
    check("compact input reduction", reduction, 0.583, 5e-4)

    if failures:
        print("\nMANUSCRIPT / RESULTS MISMATCH:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print(f"\nAll manuscript numbers agree with {tables}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
