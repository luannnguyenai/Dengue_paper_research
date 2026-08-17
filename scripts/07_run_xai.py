#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dengue_forecasting.modeling import eligible_landmarks, load_dataset, patient_folds, patient_table
from dengue_forecasting.xai_utils import (
    INFORMATION_GROUPS, base_concept, information_group, temporal_type, transform_lightgbm_input
)


def main():
    parser = argparse.ArgumentParser(description="Cross-fitted SHAP stability and information-group audit.")
    parser.add_argument("--work-dir", default="artifacts")
    parser.add_argument("--results-dir", default="results/tables")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir = work_dir / "models"

    data, manifest = load_dataset(work_dir)
    landmarks = eligible_landmarks(data)
    patients = patient_table(landmarks)
    feature_sets = {group: set(manifest[group]) for group in INFORMATION_GROUPS}

    feature_rows = []
    group_rows = []
    temporal_rows = []
    concept_rows = []

    for repeat in range(1, 6):
        for fold, (_, test_ids) in enumerate(patient_folds(patients, repeat), 1):
            bundle = joblib.load(models_dir / f"r{repeat}_f{fold}_lgb_full.joblib")
            test = landmarks[landmarks["pid"].isin(test_ids)].copy()
            x = transform_lightgbm_input(test, bundle)
            shap_values = bundle["model"].booster_.predict(x, pred_contrib=True)
            mean_abs = np.abs(shap_values[:, :-1]).mean(axis=0)
            frame = pd.DataFrame(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "feature": bundle["cols"],
                    "mean_abs_shap": mean_abs,
                }
            )
            frame["group"] = frame["feature"].map(lambda c: information_group(c, feature_sets))
            frame["type"] = frame["feature"].map(temporal_type)
            frame["concept"] = frame["feature"].map(base_concept)
            feature_rows.append(frame)

            group_sum = frame.groupby("group")["mean_abs_shap"].sum()
            total = group_sum.sum()
            for group, value in group_sum.items():
                group_rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "group": group,
                        "abs_shap": float(value),
                        "share": float(value / total),
                    }
                )

            temporal = (
                frame[frame["group"].isin(["dynamic_values", "observation_process", "treatment_process"])]
                .groupby("type")["mean_abs_shap"]
                .sum()
            )
            temporal_total = temporal.sum()
            for kind, value in temporal.items():
                temporal_rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "type": kind,
                        "abs_shap": float(value),
                        "share_temporal": float(value / temporal_total if temporal_total else 0.0),
                    }
                )

            concepts = frame.groupby("concept")["mean_abs_shap"].sum().sort_values(ascending=False)
            for concept, value in concepts.items():
                concept_rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "concept": concept,
                        "abs_shap": float(value),
                    }
                )

    groups = pd.DataFrame(group_rows)
    temporal = pd.DataFrame(temporal_rows)
    concepts = pd.DataFrame(concept_rows)

    repeat_concepts = concepts.groupby(["repeat", "concept"])["abs_shap"].mean().unstack(fill_value=0)
    stability_rows = []
    for repeat_a, repeat_b in itertools.combinations(repeat_concepts.index, 2):
        rho = float(spearmanr(repeat_concepts.loc[repeat_a], repeat_concepts.loc[repeat_b]).statistic)
        top_a = set(repeat_concepts.loc[repeat_a].nlargest(20).index)
        top_b = set(repeat_concepts.loc[repeat_b].nlargest(20).index)
        stability_rows.append(
            {
                "repeat_a": int(repeat_a),
                "repeat_b": int(repeat_b),
                "spearman": rho,
                "top20_overlap": len(top_a & top_b),
            }
        )
    stability = pd.DataFrame(stability_rows)

    group_summary = (
        groups.groupby("group")
        .agg(share_mean=("share", "mean"), share_sd=("share", "std"))
        .sort_values("share_mean", ascending=False)
    )
    temporal_summary = (
        temporal.groupby("type")
        .agg(share_mean=("share_temporal", "mean"), share_sd=("share_temporal", "std"))
        .sort_values("share_mean", ascending=False)
    )
    top_concepts = concepts.groupby("concept")["abs_shap"].mean().sort_values(ascending=False).head(40)

    group_summary.to_csv(results_dir / "xai_group_share.csv")
    temporal_summary.to_csv(results_dir / "xai_temporal_summary.csv")
    stability.to_csv(results_dir / "xai_repeat_stability.csv", index=False)
    top_concepts.to_csv(results_dir / "xai_top_concepts.csv")

    # `top_concepts` is part of the summary artifact: without it the committed
    # results/tables/xai_summary.json cannot be regenerated by this script, and
    # the manuscript's concept list has no machine-checkable source.
    summary = {
        "mean_repeat_spearman": float(stability["spearman"].mean()),
        "min_repeat_spearman": float(stability["spearman"].min()),
        "mean_top20_overlap": float(stability["top20_overlap"].mean()),
        "group_shares": {k: float(v) for k, v in group_summary["share_mean"].items()},
        "temporal_shares": {k: float(v) for k, v in temporal_summary["share_mean"].items()},
        "top_concepts": [
            {"concept": concept, "mean_abs_shap": float(value)}
            for concept, value in top_concepts.head(20).items()
        ],
    }
    (results_dir / "xai_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
