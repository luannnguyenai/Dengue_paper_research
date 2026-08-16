# Results

## Cohort

The primary analysis contains **1,746 eligible patients**, of whom **158** experience at least one target event. There are **6,918 eligible patient-day landmarks** and **208 positive 48-hour landmarks** (3.01%).

Individual outcome counts are intentionally treated as secondary because several are very sparse. See `results/tables/event_counts.csv`.

## Predictive performance

### Mean across 20 held-out folds

| Model | Mean AUPRC | SD | Mean AUROC |
|---|---:|---:|---:|
| Full care-aware LightGBM | 0.244 | 0.047 | 0.876 |
| Patient-weighted full LightGBM | 0.243 | 0.055 | 0.880 |
| Compact care-aware LightGBM | 0.236 | 0.045 | 0.880 |
| Latest state + short trend | 0.219 | 0.051 | 0.871 |
| Dynamic values | 0.215 | 0.042 | 0.865 |
| Dynamic + observation process | 0.214 | 0.042 | 0.867 |
| MaskedGRU | 0.209 | 0.044 | 0.865 |
| Latest state | 0.201 | 0.046 | 0.856 |
| Static LightGBM | 0.048 | 0.012 | 0.600 |
| Static logistic regression | 0.047 | 0.015 | 0.550 |

### Averaged repeated out-of-fold probabilities

Averaging the five cross-fitted probabilities for each landmark produces a **cross-fitted ensemble estimate**:

- Full care-aware: AUPRC **0.249**, AUROC **0.882**.
- Compact care-aware: **0.243**, AUROC **0.886**.
- Latest state + short trend: **0.218**.
- Dynamic values: **0.216**.
- Latest state: **0.198**.
- Static LightGBM: **0.047**.
- MaskedGRU: **0.207**.

This distinction is important: the 0.249 value should not be described as the expected performance of a single fitted LightGBM model.

## Paired patient-cluster bootstrap

Using the averaged cross-fitted predictions:

- Full − Static LightGBM AUPRC: **+0.206**, 95% CI **[0.151, 0.265]**.
- Full − Dynamic values: **+0.032**, 95% CI **[0.010, 0.055]**.
- Full − Latest + short trend: **+0.029**, 95% CI **[0.002, 0.057]**.
- Full − Compact: **+0.006**, 95% CI **[-0.010, 0.021]**.
- Patient-weighted full − standard full: **−0.002**, 95% CI **[-0.018, 0.014]**.

The strongest interpretation is therefore not architectural novelty. Updated longitudinal patient state accounts for most of the gain over admission-only prediction. The full care-aware representation provides a smaller additional increment; observation-process features alone do not improve discrimination, and the compact care-aware representation retains nearly all discrimination.

## Calibration and alert burden

Across nested-calibrated outer folds:

- Brier: **0.0259**.
- ECE10: **0.0088**.
- Sensitivity: **93.4%**.
- Specificity: **60.3%**.
- PPV: **6.9%**.
- NPV: **99.66%**.
- Alerts per 100 eligible patient-days: **41.3**.
- False alerts per 100 eligible patient-days: **38.5**.

These values support dynamic risk prioritization but not autonomous alerting.

## Explainability

With treatment-history temporal suffixes mapped consistently to base clinical concepts, the cross-fitted concept-level stability analysis gives:

- Mean pairwise Spearman correlation across repeats: **0.945**.
- Minimum Spearman: **0.933**.
- Mean top-20 concept overlap: **18.9/20**.

Attribution share by information group:

- Dynamic clinical/laboratory values: **76.1%**.
- Static biology/history: **8.6%**.
- Static care context: **6.9%**.
- Treatment process: **4.4%**.
- Observation process: **4.0%**.

In the prespecified first-repeat deletion faithfulness audit, top-concept deletion changed predictions more than random deletion by approximately:

- top-1: **3.98×**;
- top-3: **3.16×**;
- top-5: **3.02×**;
- top-10: **5.14×**.

## Limits of the evidence

- single-center retrospective cohort;
- 158 event-positive patients;
- no external validation cohort;
- daily rather than intra-day temporal resolution;
- event dates are clinical recognition/documentation dates;
- lagged treatment variables can encode clinician concern;
- the composite endpoint is statistically more credible than the rare individual event heads;
- high-sensitivity operation produces substantial false-alert burden.
