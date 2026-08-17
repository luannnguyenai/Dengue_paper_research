# Longitudinal Forecasting of Critical Deterioration in Severe Dengue

Research code and privacy-safe aggregate results for a leakage-aware clinical forecasting study in adults with severe dengue.

The study asks a specific question: **at a patient-day prediction cutoff, can information already available in the longitudinal record forecast a newly clinically recognized critical deterioration during the subsequent 48 hours?**

The repository contains the analysis workflow, privacy-safe aggregate results, and paper-facing figures used to support the reported study. Patient-level predictions, trained models, and raw clinical spreadsheets are intentionally excluded.

## Study snapshot

- Raw cohort: **1,784 patients**.
- Eligible primary-task cohort: **1,746 patients**.
- Patients with at least one target event: **158**.
- Eligible patient-day landmarks: **6,918**.
- Positive 48-hour landmarks: **208** (3.01%).
- Evaluation: **4-fold patient-disjoint cross-validation repeated 5 times**.
- Split unit: **patient**, never patient-day.
- Calendar year is metadata only; it is not used to define train/validation/test cohorts and is not a predictor.

The event time denotes the date of **clinical recognition/documentation**. It should not be interpreted as exact biological onset.

## Main findings

The primary care-aware LightGBM representation achieved an AUPRC of **0.249** and AUROC of **0.882** when the five repeated cross-fitted predictions for each landmark were averaged. This number is a **cross-fitted ensemble estimate**, not the performance of a single fitted model. Because AUPRC is nonlinear, three summaries are reported and they are not equal:

| Summary | Full care-aware AUPRC |
|---|---|
| Cross-fitted ensemble (5 averaged OOF probabilities) | **0.249** |
| Mean across 20 outer folds | **0.244 ± 0.047** |
| Pooled within repeat (single fit) | **0.225 ± 0.014** |

Quote the pooled value when a single-model expectation is wanted; the 0.024 spread is comparable to several of the increments under study.

The main representation findings (ensemble estimates) are:

- Static LightGBM: AUPRC **0.047**.
- Latest-state representation: **0.198**.
- Latest state + short trend: **0.218**.
- Dynamic values: **0.216**.
- Compact care-aware representation: **0.243**.
- Full care-aware representation: **0.249**.
- MaskedGRU comparator: **0.207**.

Full care-aware exceeded dynamic values by **+0.033 AUPRC** on the ensemble estimate (patient-cluster bootstrap 95% CI **[0.010, 0.055]**) and by **+0.030** across the 20 outer folds (95% CI **[0.019, 0.041]**, Wilcoxon *p* < 0.001). Observation-process features alone did not improve discrimination (**−0.001**, 95% CI **[−0.006, 0.005]**), while a compact care-aware representation used 58.3% fewer candidate inputs and retained similar discrimination.

Two caveats that matter for reading these numbers:

- **The care increment is not identified.** `Full − Dynamic` adds admission-time care context and in-admission treatment history at the same step. `static_care` carries more SHAP attribution than `treatment_process` (6.9% vs. 4.4%), and the admitting unit alone is the 4th-ranked concept, so part of the increment may be triage information rather than accumulated care. The decomposition arms are implemented but not yet run.
- **The MaskedGRU is not information-matched to Full.** It receives no care variables, so it is a comparator for Dynamic/Dynamic+Obs, against which it is statistically indistinguishable (−0.006, 95% CI [−0.029, 0.017]). Its deficit against Full reflects missing inputs, not the architecture.

At a nested-calibrated high-sensitivity operating point, sensitivity was approximately **93.4%**, but PPV was only **6.9%** with **41.3 alerts per 100 eligible patient-days**. The intended interpretation is therefore **risk prioritization**, not an autonomous clinical alarm.

Cross-fitted SHAP concept rankings were highly stable across the five independently reshuffled repeats (mean Spearman **0.945**, minimum **0.933**, mean top-20 overlap **18.9/20**). Dynamic clinical/laboratory values accounted for approximately **76.1%** of total mean absolute SHAP attribution.

See [`docs/RESULTS.md`](docs/RESULTS.md) for complete reporting conventions and uncertainty estimates.

## Repository structure

```text
.
├── .github/workflows/ci.yml
├── artifacts/README.md        # local/private intermediates; directory contents are ignored
├── config/experiment.json     # fixed study protocol and evaluation settings
├── data/README.md             # expected authorized source-file layout
├── docs/
│   ├── DATA_AND_PRIVACY.md
│   ├── EXPERIMENTS.md
│   ├── METHODS.md
│   ├── REPRODUCIBILITY.md
│   ├── RESULTS.md
│   └── PUBLIC_RELEASE_CHECKLIST.md
├── reproducibility/
│   ├── environment_versions.json
│   ├── requirements-exact.txt
│   └── SHA256SUMS.txt
├── results/
│   ├── figures/               # publication-facing PNG/PDF figures
│   └── tables/                # privacy-safe aggregate results
├── scripts/                    # ordered executable experiment stages
│   ├── 01_build_dataset.py
│   ├── 02_run_primary_cv.py
│   ├── 03_run_representation_ablations.py
│   ├── 04_run_patient_weight_sensitivity.py
│   ├── 05_run_nested_calibration.py
│   ├── 06_run_masked_gru.py
│   ├── 07_run_xai.py
│   ├── 08_run_xai_faithfulness.py
│   ├── 09_summarize_results.py
│   ├── 10_make_figures.py
│   ├── 11_paired_fold_inference.py    # fold-level paired tests; public tables only
│   └── 12_check_manuscript_numbers.py # guards manuscript/results drift
├── src/dengue_forecasting/    # reusable analysis modules
├── tests/
├── references.bib             # shared bibliography for the manuscripts
├── pyproject.toml
└── run_all.sh
```

Scripts 11 and 12 need only `results/tables/`, so they can be re-run from a clone with no access to the private data:

```bash
python scripts/11_paired_fold_inference.py
python scripts/12_check_manuscript_numbers.py
```

`artifacts/` is a local working directory and is git-ignored because it contains patient-level landmark data, predictions, calibration objects, and trained models.

The manuscript sources (`main-2.tex`, `main-3.tex`) and the internal review write-up are **not** tracked here; they are maintained separately so that anonymous review is not compromised by an identity-linked repository. Documentation that refers to them by name is describing those external files. `references.bib` is tracked because it is also the bibliography used by this repository's documentation.

## Installation

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

To reproduce the neural comparator as well:

```bash
pip install -e '.[neural]'
```

Exact package versions used for the reported analysis are listed in [`reproducibility/environment_versions.json`](reproducibility/environment_versions.json).

## Data setup

The raw clinical data cannot be distributed in this repository. Place the authorized spreadsheets in `data/raw/` using the names documented in [`data/README.md`](data/README.md).

Then build the leakage-controlled landmark dataset:

```bash
python scripts/01_build_dataset.py \
  --raw-dir data/raw \
  --converted-dir data/converted \
  --work-dir artifacts
```

## Reproducing the experiments

The full sequence is documented in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md). A serial convenience runner is also provided:

```bash
bash run_all.sh
```

The outer folds are independent jobs and can be parallelized on a compute cluster if desired.

## Privacy and review anonymity

Do **not** commit raw spreadsheets, patient-level landmark datasets, patient identifiers, trained models, or out-of-fold prediction files. The included `.gitignore` blocks the main sensitive artifacts.

For a double-blind conference submission, a public personal GitHub repository can reveal author identity. Keep the repository private or use an anonymous artifact host until the review policy permits de-anonymization.

## Scientific scope

This is a single-center retrospective study without external validation. The composite endpoint is used because several individual deterioration types are too sparse for reliable standalone predictive claims. Treatment/care-history features can encode clinician concern and must not be interpreted causally.

No feature uses post-cutoff information, and `tests/test_core.py` asserts this directly on synthetic histories. Two *eligibility* rules do use later information and therefore shape the analysis denominator rather than the features: landmarks whose 48-hour window is not fully covered by the observed admission are dropped (removing the last two cutoffs before discharge or death), and patients with an undated component event are excluded entirely. See [`docs/METHODS.md`](docs/METHODS.md).

More details are in [`docs/METHODS.md`](docs/METHODS.md) and [`docs/DATA_AND_PRIVACY.md`](docs/DATA_AND_PRIVACY.md).
