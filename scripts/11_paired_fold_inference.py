#!/usr/bin/env python3
"""Fold-level and per-repeat paired inference.

This script runs entirely on the aggregate tables in ``results/tables`` and needs
no patient-level data, so it can be re-executed from the public repository.

It exists because the headline cross-fitted-ensemble estimate (each landmark's
five held-out probabilities averaged before scoring) is not the expected
performance of a single fitted model, and paired patient-cluster bootstrap
intervals on that ensemble do not answer "would a single fit beat a single fit?".
Three summaries are therefore reported side by side:

1. mean +/- SD of the metric across the 20 outer folds;
2. per-repeat pooled out-of-fold metrics (5 single-fit estimates on the whole
   eligible cohort) -- the least optimistic single-model summary;
3. paired differences across the 20 folds, with paired t confidence intervals
   and Wilcoxon signed-rank p-values.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

# (a, b) -> the reported contrast is a minus b.
COMPARISONS = [
    ("lgb_full", "lgb_static"),
    ("lgb_full", "lgb_last"),
    ("lgb_last_trend", "lgb_last"),
    ("lgb_dynamic", "lgb_last_trend"),
    ("lgb_obs", "lgb_dynamic"),
    ("lgb_full", "lgb_dynamic"),
    ("lgb_full", "lgb_last_trend"),
    ("lgb_full", "lgb_compact_care"),
    ("lgb_full_patient_weighted", "lgb_full"),
    ("masked_gru", "lgb_full"),
    ("masked_gru", "lgb_dynamic"),
    ("masked_gru", "lgb_obs"),
]

MODEL_ORDER = [
    "lgb_static",
    "logistic_static",
    "lgb_last",
    "lgb_last_trend",
    "lgb_dynamic",
    "lgb_obs",
    "lgb_compact_care",
    "lgb_full",
    "lgb_full_patient_weighted",
    "masked_gru",
]


def paired_table(pivot: pd.DataFrame, metric: str) -> pd.DataFrame:
    rows = []
    for a, b in COMPARISONS:
        if a not in pivot.columns or b not in pivot.columns:
            continue
        delta = (pivot[a] - pivot[b]).to_numpy(float)
        test = ttest_rel(pivot[a], pivot[b])
        interval = test.confidence_interval(0.95)
        rows.append(
            {
                "metric": metric,
                "comparison": f"{a} - {b}",
                "n_folds": len(delta),
                "mean_delta": float(delta.mean()),
                "sd_delta": float(delta.std(ddof=1)),
                "ci95_lo": float(interval.low),
                "ci95_hi": float(interval.high),
                "paired_t_p": float(test.pvalue),
                "wilcoxon_p": float(wilcoxon(delta).pvalue),
                "folds_favouring_a": int((delta > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/tables")
    args = parser.parse_args()
    tables = Path(args.results_dir)

    fold_metrics = pd.read_csv(tables / "model_fold_metrics.csv")
    repeat_metrics = pd.read_csv(tables / "model_repeat_metrics.csv")
    ensemble = pd.read_csv(tables / "model_crossfitted_ensemble_summary.csv").set_index("model")

    # 1/3: fold-level paired inference for the two discrimination metrics.
    paired = pd.concat(
        [
            paired_table(fold_metrics.pivot_table(index=["repeat", "fold"], columns="model", values=metric), metric)
            for metric in ("auprc", "auroc")
        ],
        ignore_index=True,
    )
    paired.to_csv(tables / "fold_level_paired_tests.csv", index=False)

    # 2: per-repeat pooled single-fit summary.
    grouped = repeat_metrics.groupby("model")[["auprc", "auroc", "brier"]].agg(["mean", "std"])
    pooled = pd.DataFrame(
        [
            {
                "model": model,
                "label": repeat_metrics.loc[repeat_metrics["model"] == model, "label"].iloc[0],
                "auprc_mean": grouped.loc[model, ("auprc", "mean")],
                "auprc_sd": grouped.loc[model, ("auprc", "std")],
                "auroc_mean": grouped.loc[model, ("auroc", "mean")],
                "auroc_sd": grouped.loc[model, ("auroc", "std")],
                "brier_mean": grouped.loc[model, ("brier", "mean")],
                "brier_sd": grouped.loc[model, ("brier", "std")],
            }
            for model in MODEL_ORDER
            if model in grouped.index
        ]
    )
    pooled.to_csv(tables / "model_repeat_summary.csv", index=False)

    # Plug-in (not bootstrap-mean) deltas on the cross-fitted ensemble, so the
    # manuscript can report a point estimate that is consistent with its own
    # performance table.
    plug_in = pd.DataFrame(
        [
            {
                "comparison": f"{a} - {b}",
                "plug_in_delta_auprc": float(ensemble.loc[a, "auprc"] - ensemble.loc[b, "auprc"]),
                "plug_in_delta_auroc": float(ensemble.loc[a, "auroc"] - ensemble.loc[b, "auroc"]),
            }
            for a, b in COMPARISONS
            if a in ensemble.index and b in ensemble.index
        ]
    )
    plug_in.to_csv(tables / "ensemble_plug_in_deltas.csv", index=False)

    pd.set_option("display.width", 200)
    print("Per-repeat pooled OOF (single-fit, 5 repeats)\n", pooled.round(4).to_string(index=False))
    print("\nFold-level paired differences\n", paired.round(4).to_string(index=False))
    print("\nPlug-in ensemble deltas\n", plug_in.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
