# Methods

## Clinical prediction task

For each eligible hospital day, a prediction cutoff is defined at the end of the available daily record. Only information available through that cutoff is used. The target is whether a **newly clinically recognized critical deterioration** is documented during the next 48 hours.

The target event families are severe hemorrhage, severe hepatic involvement, acute kidney injury, cardiac involvement, neurologic involvement, and respiratory failure. The primary endpoint is the first new occurrence of any of these event families within the 48-hour horizon.

Event dates represent clinical recognition/documentation dates rather than exact biological onset.

## Leakage control

The final discharge/summary spreadsheet is used for outcome construction only. Final phenotype summaries, final treatment totals, discharge information, lengths of stay, future ICU information, future treatment, and other post-cutoff variables are not candidate predictors.

The respiratory-failure endpoint receives an additional guard: when the daily clinical record already documents respiratory failure before a later summary event date, the model is not allowed to treat the later summary date as a new respiratory event from an already-positive state.

`tests/test_core.py` asserts the no-future-information property directly: synthetic patient histories are built with a distinctive value placed after the cutoff, and the tests require that it appears in no generated feature at any earlier cutoff — across latest value, lags, delta, slope, all four rolling summaries, the observation-process block, and the treatment block. Forward-fill is also asserted not to cross patient boundaries.

### Two exclusions that do use post-cutoff information

These affect the analysis **denominator**, not the features, and their size is reported in `results/tables/landmark_attrition.csv` and in `dataset_audit.json`:

1. **Incomplete 48-hour window** (`valid_48 == 0`): a landmark is kept only if the patient's observed admission covers both of the next two days. This drops the last two cutoffs before discharge **or death**. At deployment this condition is not knowable at the cutoff, and for patients who die the dropped days are plausibly the highest-risk ones, so the reported operating characteristics describe a slightly easier population than a live system would face. A 24-hour-window (`valid_24`) sensitivity analysis is the natural check.
2. **Undated component event** (`valid_primary == 0`): a patient flagged positive for a component whose recognition date is missing has **all** of their landmarks removed, because they cannot be placed in a risk set. This is an outcome-dependent exclusion and accounts for the 1,784 → 1,746 patient reduction together with grid-construction failures.

Both belong in the manuscript flow diagram, not only in code.

### Same-day treatment

`treatment_process` includes `*__today`, i.e. treatment recorded on the cutoff day. This is available at the cutoff, but at calendar-day resolution an escalation late on day *t* may reflect a deterioration whose documented date is *t+1*. Only the respiratory endpoint has an explicit guard for this. The `lgb_full_lagged_care_only` arm drops the `__today` columns to bound the channel; it matters because it sits on the causal path of the headline care increment.

## Prediction landmarks

A landmark is a patient-day prediction opportunity. The independent statistical unit for data splitting is the **patient**. All landmarks from the same patient remain in the same outer fold within a repeat.

The eligible analysis set contains 1,746 patients, 6,918 patient-day landmarks, and 208 positive 48-hour landmarks from 158 event-positive patients.

## Information representations

The analysis uses a representation ladder rather than treating longitudinal prediction as a single model comparison.

1. **Static** (`static_bio`): demographic/history/enrollment information. Note that this **excludes** admission-time care variables, which are held back for step 6 so that every care-related variable enters the ladder at one identifiable point.
2. **Latest state**: static information plus the latest available clinical/laboratory values.
3. **Latest state + short trend**: latest values plus one-step change and two-day slope.
4. **Dynamic values**: latest values, lags, deltas, short slopes, three-day summary statistics, **and the two elapsed-time indices**.
5. **Observation process**: measurement indicators, cumulative measurement counts, and time since last measurement.
6. **Care context**: `static_care` + `treatment_process` (see below).
7. **Compact care-aware**: static context + latest values + short trends + care context, without the full dynamic summary set.

### Two things the group definitions do that are easy to misdescribe

**`static_care` is not in-admission treatment.** It holds admission-time care/triage context — admitting unit, referral treatment, baseline organ support (`hc_admit_unit`, `hist_Rx*`, `base_OXYTREAT`, `base_Vận mạch`, `base_CATHETER`, …). `treatment_process` holds in-admission treatment history. Both enter at step 6, so the Full − Dynamic increment is their **joint** effect and does not identify either one. This matters because `static_care` carries a larger attribution share than `treatment_process` (6.9% vs. 4.4%) and `hc_admit_unit` alone is the 4th-ranked concept. Scripts 03 and 09 provide the `lgb_obs_static_care` and `lgb_obs_treatment` arms needed to decompose it; run them before attributing the increment to "prior care".

**The elapsed-time indices land in only some representations.** `time_illness_day_pred` and `time_days_since_enroll` are packed into the `dynamic_values` manifest group, but the Latest / Latest+trend / Compact builders select on the `__last`, `__delta1` and `__slope2d` suffixes and so **exclude** them; Dynamic / Dynamic+Obs / Full include them. Consequently the Compact-vs-Full comparison differs by these two time indices as well as by the rolling summaries. The manifest now also exposes them separately as `time_index`. Changing which representations receive them would alter the published numbers, so the current behaviour is retained and documented rather than silently changed.

## Models

The primary model family is LightGBM with a fixed low-complexity configuration. The study deliberately avoids broad outcome-driven hyperparameter search because the cohort contains only 158 event-positive patients.

Comparators include static logistic regression and a lightweight MaskedGRU using seven-day sequences of values, observation masks, time gaps, and static covariates.

**The MaskedGRU is not information-matched to Full care-aware.** As run, its static branch receives `static_bio` only, and its sequence branch is capped at the 48 most frequently measured variables. It sees no `static_care` and no `treatment_process`. It is therefore a comparator for **Dynamic / Dynamic+Obs**, and against those arms it is statistically indistinguishable (−0.006 and −0.005 AUPRC, both *p* > 0.4). Its deficit against Full (−0.035, *p* = 0.011) is attributable to the missing care inputs, not to the architecture. Its Brier score is also not comparable: positive-class reweighting leaves the logits uncalibrated, which is why it reports 0.041 against ~0.027 for the trees. Pass `--static-groups static_bio,static_care,treatment_process` for a care-matched run. The comparator is additionally small and fixed (hidden 32, 10 epochs, no early stopping, one seed per fold), so a negative result about it does not generalise to sequence models at large.

## Cross-validation

The primary evaluation uses four-fold stratified patient-level cross-validation repeated five times. Stratification is based on whether a patient experiences the primary event at any eligible landmark. The random seed is fixed at 20260816.

This design evaluates generalization to **unseen patients from the same source population**. It does not claim external or multicenter transportability.

Calendar year is retained as metadata only and is not used to define train/validation/test cohorts.

## Calibration and operating point

For each outer fold, a three-fold patient-level inner CV is run only within the outer training patients to generate calibration predictions. Platt scaling is then fitted on those inner out-of-fold predictions. A threshold targeting approximately 90% sensitivity is selected within the same inner predictions and then frozen for the outer held-out fold.

## Statistical reporting

AUPRC is the primary discrimination metric because the landmark prevalence is approximately 3%. AUROC, Brier score, log loss, calibration error, sensitivity, specificity, PPV, NPV, and alert burden are also reported.

`ece10` uses ten equal-width bins and is weakly informative here: with ~3% prevalence and thresholds near 0.016, almost all predictions fall in the first bin and the statistic collapses towards |mean(y) − mean(p)|. Report `ece10_quantile` (decile bins) together with the Cox `calibration_intercept` and `calibration_slope` instead; all three are emitted by `09_summarize_results.py`.

Three complementary repeated-CV summaries are retained, and they are **not** numerically equal because AUPRC is nonlinear:

- **Fold-level summary**: mean and standard deviation across 20 held-out folds. Per-fold AUPRC is upward-biased at ~52 positives per fold.
- **Per-repeat pooled summary**: metrics computed once per repeat on that repeat's complete set of held-out predictions, then summarised over five repeats. This is the least optimistic and the closest analogue of one deployed fit.
- **Averaged repeated OOF estimate**: each landmark receives five held-out probabilities, one per repeat, and those probabilities are averaged before computing metrics. This is a cross-fitted **ensemble** estimate and must be labeled as such.

For the Full model these give 0.225, 0.244 and 0.249 respectively. The 0.024 spread is comparable to several of the increments under study, so quoting only the ensemble value overstates single-model performance.

Two complementary inference procedures are reported:

- **Patient-cluster bootstrap** on the averaged cross-fitted predictions: resamples patients and carries all of each sampled patient's landmarks together, quantifying patient-sampling uncertainty conditional on the fitted models. Point estimates are reported as **plug-in** differences, not bootstrap means, so that the difference column stays consistent with the metric table; the bootstrap mean is retained only as a bias diagnostic (resampled AUPRC means run 0.004–0.006 above plug-in, so intervals are not bias-corrected).
- **Fold-level paired tests** across the 20 outer folds (paired *t* intervals, Wilcoxon signed-rank). These speak to single-fit behaviour rather than to the five-model ensemble, and `11_paired_fold_inference.py` computes them for **every** contrast from the public aggregate tables alone. Prefer these for any claim about whether one representation beats another.

No multiplicity adjustment is applied across the twelve contrasts; the borderline ones (Full − Compact, Full − Latest+trend) should be read with that in mind.

## Explainability

Exact LightGBM SHAP contributions are calculated on held-out outer-fold patients. Explanations are summarized at three levels:

- information group;
- temporal feature type;
- base clinical concept after stripping temporal suffixes.

Stability is measured across repeated resampling using Spearman rank correlation and top-20 overlap. A deletion faithfulness analysis removes top-ranked concepts and compares the resulting prediction change with matched random concept deletion. The reported deletion experiment uses the four folds of a prespecified repeat; the script can optionally run all repeats.

## Clinical interpretation

The model is evaluated as a risk-stratification/prioritization tool. The high false-alert burden at a high-sensitivity threshold does not support autonomous deployment.
