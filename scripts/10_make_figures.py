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


def task_protocol_figure(figures: Path):
    """Schematic of the landmark task and the patient-disjoint split unit.

    Cited by both manuscripts as figures/task_protocol; it was previously missing
    from the repository, so neither manuscript could compile.
    """
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    ax.set_xlim(-0.4, 7.3)
    ax.set_ylim(-1.6, 1.6)
    ax.axis("off")

    for day in range(7):
        observed = day <= 4
        ax.add_patch(
            plt.Rectangle(
                (day, 0.12), 0.86, 0.62,
                facecolor="#d9e6f2" if observed else "#f2e0d9",
                edgecolor="#5b7fa6" if observed else "#a6705b",
                linewidth=1.1,
            )
        )
        ax.text(day + 0.43, 0.43, f"$t{day - 4:+d}$" if day != 4 else "$t$",
                ha="center", va="center", fontsize=8.5)

    ax.annotate("", xy=(4.9, 1.02), xytext=(0.0, 1.02),
                arrowprops=dict(arrowstyle="<->", lw=1.1, color="#5b7fa6"))
    ax.text(2.45, 1.18, "features: all records documented on or before $t$",
            ha="center", fontsize=8.5, color="#3f5f80")

    ax.annotate("", xy=(6.86, 1.02), xytext=(5.0, 1.02),
                arrowprops=dict(arrowstyle="<->", lw=1.1, color="#a6705b"))
    ax.text(5.93, 1.18, "target: next 48 h", ha="center", fontsize=8.5, color="#804f3f")

    ax.plot([4.93, 4.93], [-0.15, 0.95], color="black", lw=1.6)
    ax.text(4.93, -0.34, "cutoff $t$", ha="center", fontsize=8.5)

    ax.text(3.45, -0.72,
            "$\\hat p_t = P\\left(Y_{t+1:t+2}=1 \\mid X_{\\leq t}\\right)$",
            ha="center", va="center", fontsize=9.5)

    ax.text(-0.35, -1.14, "Split / uncertainty unit:", fontsize=8.5, fontweight="bold")
    ax.text(-0.35, -1.42,
            "all landmarks of a patient stay in one fold; the bootstrap resamples patients",
            fontsize=8)
    save(fig, figures, "task_protocol")


def information_ladder_figure(figures: Path, tables: Path):
    """AUPRC across the nested information ladder.

    Cited by both manuscripts as figures/information_ladder. Shows all three
    summaries so the ensemble estimate is not read as single-fit performance.
    """
    ensemble = pd.read_csv(tables / "model_crossfitted_ensemble_summary.csv").set_index("model")
    folds = pd.read_csv(tables / "model_fold_summary.csv").set_index("model")
    pooled_path = tables / "model_repeat_summary.csv"
    pooled = pd.read_csv(pooled_path).set_index("model") if pooled_path.exists() else None
    cohort = pd.read_csv(tables / "cohort_summary.csv").iloc[0]

    ladder = [
        ("lgb_static", "$R_0$\nStatic"),
        ("lgb_last", "$R_1$\nLatest"),
        ("lgb_last_trend", "$R_2$\n+trend"),
        ("lgb_dynamic", "$R_3$\nDynamic"),
        ("lgb_obs", "$R_4$\n+obs"),
        ("lgb_full", "$R_5$\nFull care"),
        ("lgb_compact_care", "Compact\ncare-aware"),
    ]
    ladder = [(m, label) for m, label in ladder if m in ensemble.index]
    x = np.arange(len(ladder))
    fig, ax = plt.subplots(figsize=(7.6, 4.3))

    ax.plot(x, [ensemble.loc[m, "auprc"] for m, _ in ladder], "o-", lw=1.5,
            label="Cross-fitted ensemble (5 averaged OOF probabilities)")
    ax.errorbar(
        x,
        [folds.loc[m, "auprc_mean"] for m, _ in ladder],
        yerr=[folds.loc[m, "auprc_sd"] for m, _ in ladder],
        fmt="s--", lw=1.2, capsize=3, alpha=0.85,
        label="Mean $\\pm$ SD across 20 outer folds",
    )
    if pooled is not None:
        ax.errorbar(
            x,
            [pooled.loc[m, "auprc_mean"] for m, _ in ladder],
            yerr=[pooled.loc[m, "auprc_sd"] for m, _ in ladder],
            fmt="^:", lw=1.2, capsize=3, alpha=0.85,
            label="Per-repeat pooled OOF (single fit)",
        )
    ax.axhline(float(cohort["landmark_prevalence"]), ls="--", lw=1, color="grey",
               label="Positive-landmark prevalence (3.01%)")

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in ladder], fontsize=8.5)
    ax.set_ylabel("AUPRC")
    ax.set_title("Information ladder, 48-hour deterioration endpoint")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, figures, "information_ladder")


def main():
    parser = argparse.ArgumentParser(description="Create paper-facing figures from aggregate result tables.")
    parser.add_argument("--results-dir", default="results/tables")
    parser.add_argument("--figures-dir", default="results/figures")
    args = parser.parse_args()
    tables = Path(args.results_dir)
    figures = Path(args.figures_dir)
    figures.mkdir(parents=True, exist_ok=True)

    task_protocol_figure(figures)
    information_ladder_figure(figures, tables)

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
    # Both manuscripts cite this panel as figures/xai_group_audit; emit that name
    # too rather than leaving the citation dangling.
    save_alias = figures / "xai_group_audit"
    for suffix in (".png", ".pdf"):
        (save_alias.with_suffix(suffix)).write_bytes(
            (figures / f"xai_group_share{suffix}").read_bytes()
        )


if __name__ == "__main__":
    main()
