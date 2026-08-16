#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dengue_forecasting.modeling import DEFAULT_SEED, eligible_landmarks, fit_lightgbm, load_dataset, patient_folds, patient_table


def main():
    parser = argparse.ArgumentParser(description="Sensitivity analysis with equal total training weight per patient.")
    parser.add_argument("--work-dir", default="artifacts")
    parser.add_argument("--repeat", type=int, required=True, choices=range(1, 6))
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    data, manifest = load_dataset(work_dir)
    landmarks = eligible_landmarks(data)
    patients = patient_table(landmarks)
    full = (
        manifest["static_bio"]
        + manifest["static_care"]
        + manifest["dynamic_values"]
        + manifest["observation_process"]
        + manifest["treatment_process"]
    )

    for fold, (train_ids, test_ids) in enumerate(patient_folds(patients, args.repeat), 1):
        path = work_dir / f"outer_r{args.repeat}_f{fold}.pkl"
        predictions = pd.read_pickle(path)
        if "p_lgb_full_patient_weighted" in predictions:
            continue
        train = landmarks[landmarks["pid"].isin(train_ids)].copy()
        test = landmarks[landmarks["pid"].isin(test_ids)].copy()
        n_landmarks = train.groupby("pid")["pid"].transform("size").astype(float).to_numpy()
        weights = 1.0 / n_landmarks
        weights = weights / np.mean(weights)
        p, *_ = fit_lightgbm(
            train,
            test,
            full,
            DEFAULT_SEED + 13000 + args.repeat * 100 + fold,
            sample_weight=weights,
        )
        predictions["p_lgb_full_patient_weighted"] = p
        predictions.to_pickle(path)
        print(f"done repeat={args.repeat} fold={fold}")


if __name__ == "__main__":
    main()
