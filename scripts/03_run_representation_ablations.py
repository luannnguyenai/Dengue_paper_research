#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from dengue_forecasting.modeling import DEFAULT_SEED, eligible_landmarks, fit_lightgbm, load_dataset, patient_folds, patient_table


def main():
    parser = argparse.ArgumentParser(description="Add current-state, short-trend, and compact care-aware ablations.")
    parser.add_argument("--work-dir", default="artifacts")
    parser.add_argument("--repeat", type=int, required=True, choices=range(1, 6))
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    data, manifest = load_dataset(work_dir)
    landmarks = eligible_landmarks(data)
    patients = patient_table(landmarks)

    last = [c for c in manifest["dynamic_values"] if c.endswith("__last")]
    recent = [
        c
        for c in manifest["dynamic_values"]
        if c.endswith("__last") or c.endswith("__delta1") or c.endswith("__slope2d")
    ]
    dynamic_observation = (
        manifest["static_bio"] + manifest["dynamic_values"] + manifest["observation_process"]
    )
    specs = {
        "lgb_last": manifest["static_bio"] + last,
        "lgb_last_trend": manifest["static_bio"] + recent,
        "lgb_compact_care": (
            manifest["static_bio"]
            + recent
            + manifest["static_care"]
            + manifest["treatment_process"]
        ),
        # The Full-minus-Dynamic increment adds `static_care` and
        # `treatment_process` together, but these are different kinds of
        # information: `static_care` is admission-time care/triage context
        # (admitting unit, referral treatment, baseline support) while
        # `treatment_process` is in-admission treatment history up to the cutoff.
        # Attributing the whole increment to "prior care" is not identified
        # without these two arms, especially because `hc_admit_unit` is one of the
        # highest-ranked SHAP concepts in the Full model.
        "lgb_obs_static_care": dynamic_observation + manifest["static_care"],
        "lgb_obs_treatment": dynamic_observation + manifest["treatment_process"],
        # Care features restricted to strictly lagged/cumulative treatment
        # summaries. Dropping the `__today` columns removes the residual
        # same-calendar-day channel by which an escalation recorded on the cutoff
        # day could anticipate an event documented on the following day.
        "lgb_full_lagged_care_only": (
            dynamic_observation
            + manifest["static_care"]
            + [c for c in manifest["treatment_process"] if not c.endswith("__today")]
        ),
    }

    for fold, (train_ids, test_ids) in enumerate(patient_folds(patients, args.repeat), 1):
        path = work_dir / f"outer_r{args.repeat}_f{fold}.pkl"
        predictions = __import__("pandas").read_pickle(path)
        train = landmarks[landmarks["pid"].isin(train_ids)].copy()
        test = landmarks[landmarks["pid"].isin(test_ids)].copy()
        for index, (name, columns) in enumerate(specs.items()):
            column = f"p_{name}"
            if column in predictions:
                continue
            p, *_ = fit_lightgbm(
                train,
                test,
                columns,
                DEFAULT_SEED + 9000 + args.repeat * 100 + fold * 10 + index,
            )
            predictions[column] = p
        predictions.to_pickle(path)
        print(f"done repeat={args.repeat} fold={fold}")


if __name__ == "__main__":
    main()
