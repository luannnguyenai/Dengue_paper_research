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

Using the averaged cross-fitted predictions. The point estimate is the **plug-in** difference (consistent with the metric table above); the interval is the percentile interval of the resampled difference. Bootstrap means of the differences are also stored, and differ from the plug-in values by ≤0.004.

- Full − Static LightGBM AUPRC: **+0.202**, 95% CI **[0.151, 0.265]**.
- Full − Dynamic values: **+0.033**, 95% CI **[0.010, 0.055]**.
- Full − Latest + short trend: **+0.031**, 95% CI **[0.002, 0.057]**.
- Full − Compact: **+0.006**, 95% CI **[-0.010, 0.021]**.
- Patient-weighted full − standard full: **−0.003**, 95% CI **[-0.018, 0.014]**.

Resampled AUPRC means exceed the plug-in values by 0.004–0.006 for every model, so these percentile intervals are **not** bias-corrected. Intervals for contrasts involving `lgb_last`, `lgb_obs` and `masked_gru` are emitted by the current `09_summarize_results.py` but were **not** produced by the run that generated the committed tables; use the fold-level table below for those, or re-run script 09.

The strongest interpretation is therefore not architectural novelty. Updated longitudinal patient state accounts for most of the gain over admission-only prediction. The full care-aware representation provides a smaller additional increment; observation-process features alone do not improve discrimination, and the compact care-aware representation retains nearly all discrimination.

## Calibration and alert burden

Across nested-calibrated outer folds:

- Brier: **0.0259**.
- ECE10 (equal-width bins): **0.0088** — see caveat below.
- Sensitivity: **93.4%**.
- Specificity: **60.3%**.
- PPV: **6.9%**.
- NPV: **99.66%**.
- Alerts per 100 eligible patient-days: **41.3**.
- False alerts per 100 eligible patient-days: **38.5**.

These values support dynamic risk prioritization but not autonomous alerting.

**ECE caveat.** `ece10` uses ten equal-width bins on [0, 1]. At 3.01% prevalence with selected thresholds near 0.016, nearly every prediction falls in the first bin, so the statistic collapses towards |mean(y) − mean(p)| and is only weakly diagnostic. Do not present 0.0088 as strong evidence of calibration. `09_summarize_results.py` now also emits `ece10_quantile` (decile bins), `calibration_intercept` and `calibration_slope`; those are the diagnostics to report, and they require re-running script 09.

## Attribution mass vs. incremental value

`xai_temporal_summary.csv` decomposes attribution by temporal feature type: latest values 15.1%, rolling mean 11.9%, rolling SD 11.7%, rolling min 11.2%, rolling max 10.0%, lag1 10.4%, slope 9.1%, delta 5.2%, lag2 4.4%.

The four rolling three-day summaries therefore carry ~45% of temporal attribution mass, while the ablation shows they add **no** measurable AUPRC over latest+trend. Attribution mass and incremental predictive value are not interchangeable — redundant correlated features absorb credit without contributing information. This is a positive argument for information-level ablation over importance ranking, and it belongs in the manuscript rather than only in this table.

## Concept ranking, reported in full

The top ten concepts by mean absolute SHAP are: `lab_AST`, `clin_PULSE`, `lab_LUC`, **`hc_admit_unit`**, `lab_DTCS`, `clin_MAP`, `lab_PLT`, `lab_NEU`, `lab_LYM`, `lab_HCT` (then creatinine, WBC, RBC, INR, potassium, peak temperature, APTT, sodium, respiratory support level, ALT).

`hc_admit_unit` — the admitting department — ranks **fourth**, above MAP and platelet count. Report it. It is an administrative/triage pathway variable that is unlikely to transport to another hospital, and it belongs to `static_care`, which means it contributes to the "+0.030 care context" increment. Omitting it from the narrative in favour of only the clinically expected concepts would be selective reporting that a reviewer can detect from this table.

## Per-repeat pooled out-of-fold predictions (single fit)

Metrics computed once per repeat on that repeat's complete set of held-out predictions, then summarised over the five repeats. This is the least optimistic summary and the closest analogue of deploying one fitted model. See `results/tables/model_repeat_summary.csv`.

| Model | Mean AUPRC | SD | Mean AUROC |
|---|---:|---:|---:|
| Full care-aware | 0.225 | 0.014 | 0.874 |
| Patient-weighted full | 0.226 | 0.017 | 0.878 |
| Compact care-aware | 0.220 | 0.007 | 0.878 |
| Latest state + short trend | 0.200 | 0.005 | 0.868 |
| Dynamic values | 0.200 | 0.013 | 0.862 |
| Dynamic + observation process | 0.197 | 0.017 | 0.864 |
| MaskedGRU | 0.187 | 0.010 | 0.859 |
| Latest state | 0.181 | 0.011 | 0.853 |
| Static LightGBM | 0.044 | 0.004 | 0.599 |

The three summaries differ because AUPRC is nonlinear: **0.249** (ensemble) > **0.244** (fold mean) > **0.225** (pooled) for the Full model. Per-fold AUPRC is upward-biased at ~52 positives per fold, and the ensemble additionally benefits from averaging five models. Quote the pooled value when a single-model expectation is wanted.

## Fold-level paired inference

Paired differences across the 20 outer folds, with paired *t* 95% intervals and Wilcoxon signed-rank *p*-values. These describe single-fit behaviour and are available for **every** contrast, including the ones the patient-cluster bootstrap does not cover. See `results/tables/fold_level_paired_tests.csv`.

| Comparison | ΔAUPRC | 95% CI | Wilcoxon *p* | Folds favouring |
|---|---:|---|---:|---:|
| Full − Static | +0.196 | [0.178, 0.215] | <0.001 | 20/20 |
| Full − Latest state | +0.043 | [0.030, 0.056] | <0.001 | 18/20 |
| Latest+trend − Latest | +0.018 | [0.006, 0.031] | 0.008 | 14/20 |
| Dynamic − Latest+trend | −0.005 | [−0.019, 0.009] | 0.81 | 11/20 |
| Dynamic+Obs − Dynamic | −0.001 | [−0.006, 0.005] | 0.62 | 9/20 |
| Full − Dynamic | +0.030 | [0.019, 0.041] | <0.001 | 17/20 |
| Full − Latest+trend | +0.025 | [0.009, 0.040] | 0.005 | 14/20 |
| Full − Compact | +0.009 | [−0.001, 0.018] | 0.097 | 13/20 |
| Patient-weighted − Full | −0.001 | [−0.015, 0.013] | 0.78 | 8/20 |
| MaskedGRU − Full | −0.035 | [−0.060, −0.011] | 0.011 | 5/20 |
| MaskedGRU − Dynamic | −0.006 | [−0.029, 0.017] | 0.52 | 9/20 |
| MaskedGRU − Dynamic+Obs | −0.005 | [−0.029, 0.019] | 0.45 | 8/20 |

**On the MaskedGRU comparison.** The reported comparator receives only `static_bio` plus the 48 most frequently measured sequence variables. It therefore never sees `static_care` or `treatment_process`, and is information-matched to Dynamic / Dynamic+Obs, **not** to Full care-aware. Against those matched arms it is statistically indistinguishable; its deficit against Full is attributable to the missing care inputs. Its Brier score (0.041) reflects uncalibrated logits under positive-class reweighting and is not comparable to the tree models'. Use `--static-groups static_bio,static_care,treatment_process` for a care-matched run.

## Explainability

With treatment-history temporal suffixes mapped consistently to base clinical concepts, the cross-fitted concept-level stability analysis gives:

- Mean pairwise Spearman correlation across repeats: **0.945**.
- Minimum Spearman: **0.933**.
- Mean top-20 concept overlap: **18.9/20**.

> These supersede an earlier run that reported 0.940 / 0.926 / 18.6. Both manuscripts previously quoted the older values, including in their abstracts. The values in this file and in `results/tables/` are authoritative.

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
