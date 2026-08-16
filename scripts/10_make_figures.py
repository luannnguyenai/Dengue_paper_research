#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig, directory: Path, stem: str):
    fig.tight_layout()
    fig.savefig(directory / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Create paper-facing figures from aggregate result tables.")
    parser.add_argument("--results-dir", default="results/tables")
    parser.add_argument("--figures-dir", default="results/figures")
    args = parser.parse_args()
    tables = Path(args.results_dir)
    figures = Path(args.figures_dir)
    figures.mkdir(parents=True, exist_ok=True)

    oof = pd.read_csv(tables / "model_crossfitted_ensemble_summary.csv").set_index("model")
    bootstrap = json.loads((tables / "patient_bootstrap.json").read_text())
    order = [
        ("lgb_static", "Static"),
        ("lgb_last_trend", "Latest + trend"),
        ("lgb_dynamic", "Dynamic values"),
        ("lgb_compact_care", "Compact care-aware"),
        ("lgb_full", "Full care-aware"),
    ]
    means, low, high, labels = [], [], [], []
    for model, label in order:
        mean = float(oof.loc[model, "auprc"])
        ci_low, ci_high = bootstrap[model]["auprc"]["ci95"]
        labels.append(label)
        means.append(mean)
        low.append(mean - ci_low)
        high.append(ci_high - mean)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(labels))
    ax.errorbar(x, means, yerr=[low, high], fmt="o", capsize=4)
    cohort = pd.read_csv(tables / "cohort_summary.csv").iloc[0]
    ax.axhline(float(cohort["landmark_prevalence"]), linestyle="--", linewidth=1, label="Landmark prevalence")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("AUPRC")
    ax.set_title("Patient-disjoint repeated cross-validation")
    ax.legend(frameon=False)
    save(fig, figures, "model_performance")

    complexity = pd.read_csv(tables / "representation_complexity.csv").set_index("model")
    compact_features = int(complexity.loc["lgb_compact_care", "candidate_features"])
    full_features = int(complexity.loc["lgb_full", "candidate_features"])
    compact_ap = float(oof.loc["lgb_compact_care", "auprc"])
    full_ap = float(oof.loc["lgb_full", "auprc"])
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter([compact_features, full_features], [compact_ap, full_ap], s=70)
    ax.annotate("Compact care-aware", (compact_features, compact_ap), xytext=(10, 8), textcoords="offset points")
    ax.annotate("Full", (full_features, full_ap), xytext=(-8, -18), ha="right", textcoords="offset points")
    ax.set_xlim(450, 1260)
    ax.set_ylim(min(compact_ap, full_ap) - 0.003, max(compact_ap, full_ap) + 0.003)
    ax.set_xlabel("Candidate input features")
    ax.set_ylabel("Cross-fitted ensemble AUPRC")
    ax.set_title("Compact representation retains discrimination")
    save(fig, figures, "feature_efficiency")

    calibration = pd.read_csv(tables / "calibration_summary.csv").set_index("metric")
    metrics = ["sensitivity", "specificity", "ppv", "npv"]
    values = [float(calibration.loc[m, "mean"]) for m in metrics]
    labels = ["Sensitivity", "Specificity", "PPV", "NPV"]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    bars = ax.bar(labels, values)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean across 20 held-out folds")
    ax.set_title("Nested-calibrated high-sensitivity operating point")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{100*value:.1f}%", ha="center", va="bottom", fontsize=9)
    save(fig, figures, "operating_point")

    xai = pd.read_csv(tables / "xai_group_share.csv")
    labels = {
        "dynamic_values": "Dynamic clinical/lab values",
        "static_bio": "Static biology/history",
        "static_care": "Static care context",
        "treatment_process": "Treatment process",
        "observation_process": "Observation process",
    }
    xai["label"] = xai["group"].map(labels)
    xai = xai.sort_values("share_mean")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bars = ax.barh(xai["label"], 100 * xai["share_mean"])
    ax.set_xlabel("Mean absolute SHAP attribution share (%)")
    ax.set_title("Information-group attribution across 20 held-out models")
    for bar, value in zip(bars, 100 * xai["share_mean"]):
        ax.text(value + 0.7, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(100 * xai["share_mean"]) + 10)
    save(fig, figures, "xai_group_share")


if __name__ == "__main__":
    main()
