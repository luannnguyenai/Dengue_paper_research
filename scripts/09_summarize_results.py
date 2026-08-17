#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

MODELS = [
    ("logistic_static", "Static logistic"),
    ("lgb_static", "Static LightGBM"),
    ("lgb_last", "Latest state"),
    ("lgb_last_trend", "Latest state + short trend"),
    ("lgb_dynamic", "Dynamic values"),
    ("lgb_obs", "Dynamic + observation process"),
    ("lgb_obs_static_care", "Dynamic + obs + admission care context"),
    ("lgb_obs_treatment", "Dynamic + obs + treatment history"),
    ("lgb_compact_care", "Compact care-aware"),
    ("lgb_full_lagged_care_only", "Full care-aware (lagged care only)"),
    ("lgb_full", "Full care-aware"),
    ("lgb_full_patient_weighted", "Full patient-weighted"),
    ("masked_gru", "MaskedGRU (dynamic-matched)"),
    ("masked_gru_care", "MaskedGRU (care-matched)"),
]


def metric_row(y, p):
    p = np.asarray(p, float)
    y = np.asarray(y, int)
    return {
        "auprc": average_precision_score(y, p),
        "auroc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
        "logloss": log_loss(y, np.clip(p, 1e-8, 1 - 1e-8)),
    }


def ece(y, p, bins=10):
    """Equal-width expected calibration error.

    Retained for continuity with the originally reported value, but it is weakly
    informative at this prevalence: predicted risks are almost all below 0.1, so
    nearly all mass falls in the first of ten equal-width bins and the statistic
    collapses towards |mean(y) - mean(p)|. Report `ece_quantile` alongside it.
    """
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    value = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if mask.any():
            value += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(value)


def ece_quantile(y, p, bins=10):
    """Expected calibration error over equal-count (decile) bins.

    This is the calibration statistic that is actually informative for a ~3%
    prevalence task, because every bin receives the same number of landmarks.
    """
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    if len(p) == 0:
        return float("nan")
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return float(abs(y.mean() - p.mean()))
    assignment = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    value = 0.0
    for b in range(len(edges) - 1):
        mask = assignment == b
        if mask.any():
            value += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(value)


def calibration_line(y, p):
    """Cox calibration intercept and slope from a logistic refit on the logit scale.

    Slope near 1 and intercept near 0 indicate calibration-in-the-large and
    calibration-in-the-small; unlike a binned ECE this does not depend on how the
    probability axis is partitioned.
    """
    y = np.asarray(y, int)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(logit, y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def bootstrap_summary(values):
    values = np.asarray(values, float)
    return {
        "mean": float(values.mean()),
        "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
    }


def main():
    parser = argparse.ArgumentParser(description="Aggregate privacy-safe metrics, uncertainty estimates, and figures.")
    parser.add_argument("--work-dir", default="artifacts")
    parser.add_argument("--results-dir", default="results/tables")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    prediction_parts = []
    for repeat in range(1, 6):
        for fold in range(1, 5):
            predictions = pd.read_pickle(work_dir / f"outer_r{repeat}_f{fold}.pkl")
            keep = predictions[["pid", "prediction_date", "year", "y48_any"]].copy()
            keep["repeat"] = repeat
            keep["fold"] = fold
            for model, label in MODELS:
                column = f"p_{model}"
                if column not in predictions:
                    continue
                metrics = metric_row(predictions["y48_any"], predictions[column])
                rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "model": model,
                        "label": label,
                        "n": len(predictions),
                        "positive": int(predictions["y48_any"].sum()),
                        **metrics,
                    }
                )
                keep[column] = predictions[column].to_numpy(float)
            if "pc_lgb_full" in predictions:
                keep["pc_lgb_full"] = predictions["pc_lgb_full"].to_numpy(float)
                keep["thr_lgb_full"] = predictions["thr_lgb_full"].to_numpy(float)
            prediction_parts.append(keep)

    fold_metrics = pd.DataFrame(rows)
    fold_metrics.to_csv(results_dir / "model_fold_metrics.csv", index=False)
    fold_summary = (
        fold_metrics.groupby(["model", "label"])
        .agg(
            auprc_mean=("auprc", "mean"),
            auprc_sd=("auprc", "std"),
            auroc_mean=("auroc", "mean"),
            auroc_sd=("auroc", "std"),
            brier_mean=("brier", "mean"),
            brier_sd=("brier", "std"),
            n_folds=("fold", "count"),
        )
        .reset_index()
        .sort_values("auprc_mean", ascending=False)
    )
    fold_summary.to_csv(results_dir / "model_fold_summary.csv", index=False)

    all_predictions = pd.concat(prediction_parts, ignore_index=True)
    id_columns = ["pid", "prediction_date", "year", "y48_any"]
    probability_columns = [c for c in all_predictions.columns if c.startswith("p_") and c != "pc_lgb_full"]

    # Per-repeat pooled OOF performance: each landmark has exactly one held-out prediction in each repeat.
    repeat_rows = []
    for repeat in range(1, 6):
        subset = all_predictions[all_predictions["repeat"] == repeat]
        for model, label in MODELS:
            column = f"p_{model}"
            if column not in subset:
                continue
            repeat_rows.append({"repeat": repeat, "model": model, "label": label, **metric_row(subset["y48_any"], subset[column])})
    repeat_metrics = pd.DataFrame(repeat_rows)
    repeat_metrics.to_csv(results_dir / "model_repeat_metrics.csv", index=False)

    # Averaged repeated OOF predictions form a five-model cross-fitted ensemble estimate.
    averaged = all_predictions.groupby(id_columns, as_index=False).agg({c: "mean" for c in probability_columns})
    if "pc_lgb_full" in all_predictions:
        calibrated = all_predictions.groupby(id_columns, as_index=False)["pc_lgb_full"].mean()
        averaged = averaged.merge(calibrated, on=id_columns, how="left")

    oof_rows = []
    for model, label in MODELS:
        column = f"p_{model}"
        if column in averaged:
            oof_rows.append({"model": model, "label": label, **metric_row(averaged["y48_any"], averaged[column])})
    oof_summary = pd.DataFrame(oof_rows).sort_values("auprc", ascending=False)
    oof_summary.to_csv(results_dir / "model_crossfitted_ensemble_summary.csv", index=False)

    # Patient-cluster bootstrap on the averaged repeated OOF predictions.
    rng = np.random.default_rng(20260816)
    groups = {pid: group.index.to_numpy() for pid, group in averaged.groupby("pid", sort=False)}
    pids = np.array(list(groups.keys()), dtype=object)
    y = averaged["y48_any"].astype(int).to_numpy()
    # Every model that the manuscripts quote an interval for must appear here.
    # `lgb_last`, `lgb_obs` and `masked_gru` were previously omitted, which made
    # three quoted intervals impossible to regenerate from this script.
    key_models = [
        "lgb_static",
        "lgb_last",
        "lgb_last_trend",
        "lgb_dynamic",
        "lgb_obs",
        "lgb_obs_static_care",
        "lgb_obs_treatment",
        "lgb_compact_care",
        "lgb_full_lagged_care_only",
        "lgb_full",
        "lgb_full_patient_weighted",
        "masked_gru",
    ]
    key_models = [model for model in key_models if f"p_{model}" in averaged]
    bootstrap = {model: {"auprc": [], "auroc": [], "brier": []} for model in key_models}

    # (name, a, b) -> the contrast is a minus b.
    contrasts = [
        ("full_minus_static", "lgb_full", "lgb_static"),
        ("full_minus_last", "lgb_full", "lgb_last"),
        ("last_trend_minus_last", "lgb_last_trend", "lgb_last"),
        ("dynamic_minus_last_trend", "lgb_dynamic", "lgb_last_trend"),
        ("obs_minus_dynamic", "lgb_obs", "lgb_dynamic"),
        # Decomposition of the care increment into its two constituent parts.
        ("static_care_minus_obs", "lgb_obs_static_care", "lgb_obs"),
        ("treatment_minus_obs", "lgb_obs_treatment", "lgb_obs"),
        ("full_minus_static_care_arm", "lgb_full", "lgb_obs_static_care"),
        ("full_minus_treatment_arm", "lgb_full", "lgb_obs_treatment"),
        ("lagged_care_only_minus_full", "lgb_full_lagged_care_only", "lgb_full"),
        ("full_minus_dynamic", "lgb_full", "lgb_dynamic"),
        ("full_minus_last_trend", "lgb_full", "lgb_last_trend"),
        ("full_minus_compact", "lgb_full", "lgb_compact_care"),
        ("weighted_minus_full", "lgb_full_patient_weighted", "lgb_full"),
        ("gru_minus_full", "masked_gru", "lgb_full"),
        ("gru_minus_dynamic", "masked_gru", "lgb_dynamic"),
        ("gru_minus_obs", "masked_gru", "lgb_obs"),
    ]
    contrasts = [c for c in contrasts if c[1] in key_models and c[2] in key_models]
    deltas = {name: [] for name, _, _ in contrasts}

    probability_matrix = {model: averaged[f"p_{model}"].to_numpy(float) for model in key_models}
    for _ in range(1000):
        sampled_pids = rng.choice(pids, size=len(pids), replace=True)
        index = np.concatenate([groups[pid] for pid in sampled_pids])
        y_boot = y[index]
        ap = {}
        for model in key_models:
            p = probability_matrix[model][index]
            ap[model] = average_precision_score(y_boot, p)
            bootstrap[model]["auprc"].append(ap[model])
            bootstrap[model]["auroc"].append(roc_auc_score(y_boot, p))
            bootstrap[model]["brier"].append(brier_score_loss(y_boot, p))
        for name, a, b in contrasts:
            deltas[name].append(ap[a] - ap[b])

    patient_bootstrap = {
        model: {metric: bootstrap_summary(values) for metric, values in metrics.items()}
        for model, metrics in bootstrap.items()
    }
    # Report the plug-in delta as the point estimate and the resampled quantiles as
    # the interval. The bootstrap mean is retained only as a bias diagnostic: it
    # sits systematically above the plug-in value for AUPRC, so quoting it as the
    # point estimate makes the delta column inconsistent with the metric table.
    pairwise_bootstrap = {}
    for name, a, b in contrasts:
        values = deltas[name]
        if not values:
            continue
        summary = bootstrap_summary(values)
        plug_in = float(
            average_precision_score(y, probability_matrix[a]) - average_precision_score(y, probability_matrix[b])
        )
        pairwise_bootstrap[name] = {
            "plug_in": plug_in,
            "ci95": summary["ci95"],
            "bootstrap_mean": summary["mean"],
            "bootstrap_bias": summary["mean"] - plug_in,
        }
    (results_dir / "patient_bootstrap.json").write_text(json.dumps(patient_bootstrap, indent=2), encoding="utf-8")
    (results_dir / "pairwise_bootstrap.json").write_text(json.dumps(pairwise_bootstrap, indent=2), encoding="utf-8")

    # Nested calibration and operating point.
    calibration_rows = []
    for repeat in range(1, 6):
        for fold in range(1, 5):
            predictions = pd.read_pickle(work_dir / f"outer_r{repeat}_f{fold}.pkl")
            if "pc_lgb_full" not in predictions:
                continue
            y_fold = predictions["y48_any"].astype(int).to_numpy()
            p_fold = predictions["pc_lgb_full"].to_numpy(float)
            threshold = float(np.asarray(predictions["thr_lgb_full"])[0])
            pred = (p_fold >= threshold).astype(int)
            tp = int(((pred == 1) & (y_fold == 1)).sum())
            fn = int(((pred == 0) & (y_fold == 1)).sum())
            tn = int(((pred == 0) & (y_fold == 0)).sum())
            fp = int(((pred == 1) & (y_fold == 0)).sum())
            intercept, slope = calibration_line(y_fold, p_fold)
            calibration_rows.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "brier": brier_score_loss(y_fold, p_fold),
                    "ece10": ece(y_fold, p_fold),
                    "ece10_quantile": ece_quantile(y_fold, p_fold),
                    "calibration_intercept": intercept,
                    "calibration_slope": slope,
                    "threshold": threshold,
                    "sensitivity": tp / max(tp + fn, 1),
                    "specificity": tn / max(tn + fp, 1),
                    "ppv": tp / max(tp + fp, 1),
                    "npv": tn / max(tn + fn, 1),
                    "alerts_per_100": 100 * (tp + fp) / len(y_fold),
                    "false_alerts_per_100": 100 * fp / len(y_fold),
                }
            )
    calibration = pd.DataFrame(calibration_rows)
    calibration.to_csv(results_dir / "calibration_fold_metrics.csv", index=False)
    calibration_summary = pd.DataFrame(
        [
            {"metric": column, "mean": calibration[column].mean(), "sd": calibration[column].std()}
            for column in calibration.columns
            if column not in {"repeat", "fold"}
        ]
    )
    calibration_summary.to_csv(results_dir / "calibration_summary.csv", index=False)

    # Event counts are aggregate only; no patient identifiers leave the work directory.
    dataset_path = work_dir / "landmark_dataset.parquet"
    dataset = pd.read_parquet(dataset_path) if dataset_path.exists() else pd.read_pickle(work_dir / "landmark_dataset.pkl")
    eligible = dataset[dataset["valid_primary"].astype(bool) & dataset["valid_48"].astype(bool)].copy()
    event_columns = ["y48_any", "y48_resp", "y48_bleeding", "y48_liver", "y48_aki", "y48_cardiac", "y48_neuro"]
    event_rows = []
    for column in event_columns:
        by_patient = eligible.groupby("pid")[column].max()
        event_rows.append(
            {
                "outcome": column,
                "positive_patients": int(by_patient.sum()),
                "positive_landmarks": int(eligible[column].sum()),
            }
        )
    pd.DataFrame(event_rows).to_csv(results_dir / "event_counts.csv", index=False)
    pd.DataFrame(
        [
            {
                "raw_patients": int(dataset["pid"].nunique()),
                "eligible_patients": int(eligible["pid"].nunique()),
                "positive_patients": int(eligible.groupby("pid")["y48_any"].max().sum()),
                "eligible_landmarks": int(len(eligible)),
                "positive_landmarks": int(eligible["y48_any"].sum()),
                "landmark_prevalence": float(eligible["y48_any"].mean()),
            }
        ]
    ).to_csv(results_dir / "cohort_summary.csv", index=False)

    # Decompose landmark attrition. Both filters are exclusions that depend on
    # information unavailable at the cutoff, so their size has to be reportable:
    #  * valid_primary==0 drops every landmark of a patient who is flagged positive
    #    for a component but whose event date is missing (an outcome-dependent
    #    exclusion);
    #  * valid_48==0 drops landmarks whose 48-hour window is not fully covered by
    #    the observed admission, i.e. the last two cutoffs before discharge or
    #    death. At deployment this is not knowable at the cutoff.
    primary_ok = dataset["valid_primary"].astype(bool)
    window_ok = dataset["valid_48"].astype(bool)
    attrition = [
        {
            "stage": "all_constructed_landmarks",
            "landmarks": int(len(dataset)),
            "patients": int(dataset["pid"].nunique()),
            "positive_landmarks": int(dataset["y48_any"].sum()),
        },
        {
            "stage": "dropped_undated_component_event",
            "landmarks": int((~primary_ok).sum()),
            "patients": int(dataset.loc[~primary_ok, "pid"].nunique()),
            "positive_landmarks": int(dataset.loc[~primary_ok, "y48_any"].sum()),
        },
        {
            "stage": "dropped_incomplete_48h_window",
            "landmarks": int((primary_ok & ~window_ok).sum()),
            "patients": int(dataset.loc[primary_ok & ~window_ok, "pid"].nunique()),
            "positive_landmarks": int(dataset.loc[primary_ok & ~window_ok, "y48_any"].sum()),
        },
        {
            "stage": "eligible_primary_analysis_set",
            "landmarks": int(len(eligible)),
            "patients": int(eligible["pid"].nunique()),
            "positive_landmarks": int(eligible["y48_any"].sum()),
        },
    ]
    pd.DataFrame(attrition).to_csv(results_dir / "landmark_attrition.csv", index=False)

    # Candidate representation sizes before fold-specific pruning.
    manifest = json.loads((work_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    last = [c for c in manifest["dynamic_values"] if c.endswith("__last")]
    recent = [
        c
        for c in manifest["dynamic_values"]
        if c.endswith("__last") or c.endswith("__delta1") or c.endswith("__slope2d")
    ]
    representation_sets = {
        "lgb_static": manifest["static_bio"],
        "lgb_last": manifest["static_bio"] + last,
        "lgb_last_trend": manifest["static_bio"] + recent,
        "lgb_dynamic": manifest["static_bio"] + manifest["dynamic_values"],
        "lgb_obs": manifest["static_bio"] + manifest["dynamic_values"] + manifest["observation_process"],
        "lgb_obs_static_care": (
            manifest["static_bio"]
            + manifest["dynamic_values"]
            + manifest["observation_process"]
            + manifest["static_care"]
        ),
        "lgb_obs_treatment": (
            manifest["static_bio"]
            + manifest["dynamic_values"]
            + manifest["observation_process"]
            + manifest["treatment_process"]
        ),
        "lgb_compact_care": (
            manifest["static_bio"]
            + recent
            + manifest["static_care"]
            + manifest["treatment_process"]
        ),
        "lgb_full_lagged_care_only": (
            manifest["static_bio"]
            + manifest["dynamic_values"]
            + manifest["observation_process"]
            + manifest["static_care"]
            + [c for c in manifest["treatment_process"] if not c.endswith("__today")]
        ),
        "lgb_full": (
            manifest["static_bio"]
            + manifest["static_care"]
            + manifest["dynamic_values"]
            + manifest["observation_process"]
            + manifest["treatment_process"]
        ),
    }
    pd.DataFrame(
        [
            {"model": model, "candidate_features": len(dict.fromkeys(columns))}
            for model, columns in representation_sets.items()
        ]
    ).to_csv(results_dir / "representation_complexity.csv", index=False)

    print(fold_summary.to_string(index=False))
    print("\nAveraged repeated OOF / cross-fitted ensemble\n", oof_summary.to_string(index=False))
    print("\nPairwise patient bootstrap\n", json.dumps(pairwise_bootstrap, indent=2))


if __name__ == "__main__":
    main()
