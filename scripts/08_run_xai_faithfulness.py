#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from dengue_forecasting.modeling import DEFAULT_SEED, eligible_landmarks, load_dataset, patient_folds, patient_table
from dengue_forecasting.xai_utils import base_concept, transform_lightgbm_input


def main():
    parser = argparse.ArgumentParser(description="Deletion-based faithfulness audit for cross-fitted SHAP concepts.")
    parser.add_argument("--work-dir", default="artifacts")
    parser.add_argument("--results-dir", default="results/tables")
    parser.add_argument(
        "--repeats",
        default="1",
        help="Comma-separated repeats. The reported conference analysis used repeat 1; use 1,2,3,4,5 for all repeats.",
    )
    args = parser.parse_args()

    repeats = [int(x) for x in args.repeats.split(",")]
    work_dir = Path(args.work_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir = work_dir / "models"

    data, _ = load_dataset(work_dir)
    landmarks = eligible_landmarks(data)
    patients = patient_table(landmarks)
    rng = np.random.default_rng(DEFAULT_SEED + 44)
    rows = []

    for repeat in repeats:
        for fold, (_, test_ids) in enumerate(patient_folds(patients, repeat), 1):
            bundle = joblib.load(models_dir / f"r{repeat}_f{fold}_lgb_full.joblib")
            test = landmarks[landmarks["pid"].isin(test_ids)].copy()
            x = transform_lightgbm_input(test, bundle)
            model = bundle["model"].booster_
            baseline = model.predict(x)
            shap_values = model.predict(x, pred_contrib=True)[:, :-1]
            feature_importance = np.abs(shap_values).mean(axis=0)
            feature_index = {c: i for i, c in enumerate(bundle["cols"])}

            concept_columns: dict[str, list[str]] = {}
            for column in bundle["cols"]:
                concept_columns.setdefault(base_concept(column), []).append(column)
            concept_importance = {
                concept: sum(feature_importance[feature_index[c]] for c in columns)
                for concept, columns in concept_columns.items()
            }
            ranked = [c for c, _ in sorted(concept_importance.items(), key=lambda item: item[1], reverse=True)]

            for k in [1, 3, 5, 10]:
                top = ranked[:k]
                x_top = x.copy()
                for concept in top:
                    for column in concept_columns[concept]:
                        x_top[column] = -1 if column in bundle["cats"] else np.nan
                top_change = float(np.mean(np.abs(model.predict(x_top) - baseline)))

                random_changes = []
                pool = ranked[k:50]
                for _ in range(20):
                    sampled = list(rng.choice(pool, size=k, replace=False))
                    x_random = x.copy()
                    for concept in sampled:
                        for column in concept_columns[concept]:
                            x_random[column] = -1 if column in bundle["cats"] else np.nan
                    random_changes.append(float(np.mean(np.abs(model.predict(x_random) - baseline))))
                random_mean = float(np.mean(random_changes))
                rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "k": k,
                        "top_change": top_change,
                        "random_change_mean": random_mean,
                        "ratio": top_change / max(random_mean, 1e-12),
                    }
                )
            print(f"done repeat={repeat} fold={fold}")

    result = pd.DataFrame(rows)
    result.to_csv(results_dir / "xai_faithfulness.csv", index=False)
    summary = result.groupby("k").agg(
        top_change=("top_change", "mean"),
        random_change=("random_change_mean", "mean"),
        ratio=("ratio", "mean"),
    )
    summary.to_csv(results_dir / "xai_faithfulness_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
