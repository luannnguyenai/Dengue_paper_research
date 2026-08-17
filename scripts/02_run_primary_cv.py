#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from dengue_forecasting.modeling import (
    DEFAULT_SEED,
    eligible_landmarks,
    fit_lightgbm,
    fit_static_logistic,
    load_dataset,
    patient_folds,
    patient_table,
    save_lightgbm_bundle,
)


def main():
    parser = argparse.ArgumentParser(description="Run one patient-disjoint outer-CV fold.")
    parser.add_argument("--work-dir", default="artifacts")
    parser.add_argument("--repeat", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--fold", type=int, required=True, choices=range(1, 5))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    output = work_dir / f"outer_r{args.repeat}_f{args.fold}.pkl"
    if output.exists() and not args.overwrite:
        print(f"skip: {output} exists")
        return

    # Scripts 03-06 and the calibration step append their own prediction columns to
    # this same file. Rebuilding it from scratch under --overwrite would silently
    # drop them, so carry the downstream columns across instead of losing them.
    carried = None
    if output.exists():
        existing = pd.read_pickle(output)
        produced_here = {
            "p_logistic_static", "p_lgb_static", "p_lgb_dynamic", "p_lgb_obs", "p_lgb_full",
        }
        extra = [
            c
            for c in existing.columns
            if (c.startswith("p_") or c.startswith("pc_") or c.startswith("thr_"))
            and c not in produced_here
        ]
        if extra:
            carried = existing[["pid", "prediction_date", *extra]].copy()
            print(f"carrying forward downstream columns: {', '.join(extra)}")

    data, manifest = load_dataset(work_dir)
    landmarks = eligible_landmarks(data)
    patients = patient_table(landmarks)
    train_ids, test_ids = patient_folds(patients, args.repeat)[args.fold - 1]
    train = landmarks[landmarks["pid"].isin(train_ids)].copy()
    test = landmarks[landmarks["pid"].isin(test_ids)].copy()

    started = time.time()
    predictions = test[
        [
            "pid", "prediction_date", "year", "y48_any", "y48_resp", "y48_bleeding",
            "y48_liver", "y48_aki", "y48_cardiac", "y48_neuro",
        ]
    ].copy()
    predictions["repeat"] = args.repeat
    predictions["fold"] = args.fold

    static = manifest["static_bio"]
    dynamic = static + manifest["dynamic_values"]
    dynamic_observation = dynamic + manifest["observation_process"]
    full = (
        static
        + manifest["static_care"]
        + manifest["dynamic_values"]
        + manifest["observation_process"]
        + manifest["treatment_process"]
    )

    predictions["p_logistic_static"] = fit_static_logistic(train, test, static)
    model_specs = {
        "lgb_static": static,
        "lgb_dynamic": dynamic,
        "lgb_obs": dynamic_observation,
        "lgb_full": full,
    }
    for index, (name, columns) in enumerate(model_specs.items()):
        probabilities, model, used, categorical, maps = fit_lightgbm(
            train,
            test,
            columns,
            DEFAULT_SEED + args.repeat * 100 + args.fold + index,
        )
        predictions[f"p_{name}"] = probabilities
        if name in {"lgb_dynamic", "lgb_obs", "lgb_full"}:
            save_lightgbm_bundle(
                models_dir / f"r{args.repeat}_f{args.fold}_{name}.joblib",
                model,
                used,
                categorical,
                maps,
            )

    if carried is not None:
        predictions = predictions.merge(carried, on=["pid", "prediction_date"], how="left")

    predictions.to_pickle(output)
    metrics = {
        c: float(average_precision_score(predictions["y48_any"], predictions[c]))
        for c in predictions.columns
        if c.startswith("p_")
    }
    meta = {
        "repeat": args.repeat,
        "fold": args.fold,
        "train_patients": len(train_ids),
        "test_patients": len(test_ids),
        "train_positive_patients": int(patients[patients["pid"].isin(train_ids)]["y"].sum()),
        "test_positive_patients": int(patients[patients["pid"].isin(test_ids)]["y"].sum()),
        "seconds": time.time() - started,
        "auprc": metrics,
    }
    (work_dir / f"outer_meta_r{args.repeat}_f{args.fold}.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
