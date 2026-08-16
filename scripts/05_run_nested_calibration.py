#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from dengue_forecasting.calibration import logit_transform, threshold_for_sensitivity
from dengue_forecasting.modeling import DEFAULT_SEED, eligible_landmarks, fit_lightgbm, load_dataset, patient_folds, patient_table


def main():
    parser = argparse.ArgumentParser(description="Fit Platt calibration and a high-sensitivity threshold inside each outer fold.")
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

    for fold, (outer_train_ids, _) in enumerate(patient_folds(patients, args.repeat), 1):
        meta_path = work_dir / f"calibration_r{args.repeat}_f{fold}.json"
        if meta_path.exists():
            print(f"skip: {meta_path} exists")
            continue

        outer_train_patients = patients[patients["pid"].isin(outer_train_ids)].reset_index(drop=True)
        splitter = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=DEFAULT_SEED + args.repeat * 100 + fold,
        )
        parts = []
        for inner_fold, (train_idx, valid_idx) in enumerate(
            splitter.split(outer_train_patients["pid"], outer_train_patients["y"]), 1
        ):
            train_ids = set(outer_train_patients.iloc[train_idx]["pid"])
            valid_ids = set(outer_train_patients.iloc[valid_idx]["pid"])
            train = landmarks[landmarks["pid"].isin(train_ids)].copy()
            valid = landmarks[landmarks["pid"].isin(valid_ids)].copy()
            p, *_ = fit_lightgbm(
                train,
                valid,
                full,
                DEFAULT_SEED + 12000 + args.repeat * 1000 + fold * 10 + inner_fold,
            )
            part = valid[["pid", "prediction_date", "y48_any"]].copy()
            part["p"] = p
            parts.append(part)

        inner_oof = pd.concat(parts, ignore_index=True)
        calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        calibrator.fit(logit_transform(inner_oof["p"]), inner_oof["y48_any"].astype(int))
        calibrated_inner = calibrator.predict_proba(logit_transform(inner_oof["p"]))[:, 1]
        threshold = threshold_for_sensitivity(inner_oof["y48_any"], calibrated_inner, target=0.90)

        prediction_path = work_dir / f"outer_r{args.repeat}_f{fold}.pkl"
        predictions = pd.read_pickle(prediction_path)
        predictions["pc_lgb_full"] = calibrator.predict_proba(
            logit_transform(predictions["p_lgb_full"])
        )[:, 1]
        predictions["thr_lgb_full"] = threshold
        predictions.to_pickle(prediction_path)

        meta = {
            "repeat": args.repeat,
            "fold": fold,
            "intercept": float(calibrator.intercept_[0]),
            "slope": float(calibrator.coef_[0, 0]),
            "threshold90": threshold,
            "inner_landmarks": len(inner_oof),
            "inner_positive_landmarks": int(inner_oof["y48_any"].sum()),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
