# Methods

## Clinical prediction task

For each eligible hospital day, a prediction cutoff is defined at the end of the available daily record. Only information available through that cutoff is used. The target is whether a **newly clinically recognized critical deterioration** is documented during the next 48 hours.

The target event families are severe hemorrhage, severe hepatic involvement, acute kidney injury, cardiac involvement, neurologic involvement, and respiratory failure. The primary endpoint is the first new occurrence of any of these event families within the 48-hour horizon.

Event dates represent clinical recognition/documentation dates rather than exact biological onset.

## Leakage control

The final discharge/summary spreadsheet is used for outcome construction only. Final phenotype summaries, final treatment totals, discharge information, lengths of stay, future ICU information, future treatment, and other post-cutoff variables are not candidate predictors.

The respiratory-failure endpoint receives an additional guard: when the daily clinical record already documents respiratory failure before a later summary event date, the model is not allowed to treat the later summary date as a new respiratory event from an already-positive state.

## Prediction landmarks

A landmark is a patient-day prediction opportunity. The independent statistical unit for data splitting is the **patient**. All landmarks from the same patient remain in the same outer fold within a repeat.

The eligible analysis set contains 1,746 patients, 6,918 patient-day landmarks, and 208 positive 48-hour landmarks from 158 event-positive patients.

## Information representations

The analysis uses a representation ladder rather than treating longitudinal prediction as a single model comparison.

1. **Static**: demographic/history/enrollment information.
2. **Latest state**: static information plus the latest available clinical/laboratory values.
3. **Latest state + short trend**: latest values plus one-step change and two-day slope.
4. **Dynamic values**: latest values, lags, deltas, short slopes, and three-day summary statistics.
5. **Observation process**: measurement indicators, cumulative measurement counts, and time since last measurement.
6. **Care context**: treatment/support history available through the prediction cutoff and selected static care-context variables.
7. **Compact care-aware**: static context + latest values + short trends + care context, without the full dynamic summary set.

## Models

The primary model family is LightGBM with a fixed low-complexity configuration. The study deliberately avoids broad outcome-driven hyperparameter search because the cohort contains only 158 event-positive patients.

Comparators include static logistic regression and a lightweight MaskedGRU using seven-day sequences of values, observation masks, time gaps, and static covariates.

## Cross-validation

The primary evaluation uses four-fold stratified patient-level cross-validation repeated five times. Stratification is based on whether a patient experiences the primary event at any eligible landmark. The random seed is fixed at 20260816.

This design evaluates generalization to **unseen patients from the same source population**. It does not claim external or multicenter transportability.

Calendar year is retained as metadata only and is not used to define train/validation/test cohorts.

## Calibration and operating point

For each outer fold, a three-fold patient-level inner CV is run only within the outer training patients to generate calibration predictions. Platt scaling is then fitted on those inner out-of-fold predictions. A threshold targeting approximately 90% sensitivity is selected within the same inner predictions and then frozen for the outer held-out fold.

## Statistical reporting

AUPRC is the primary discrimination metric because the landmark prevalence is approximately 3%. AUROC, Brier score, log loss, calibration error, sensitivity, specificity, PPV, NPV, and alert burden are also reported.

Two complementary repeated-CV summaries are retained:

- **Fold-level summary**: mean and standard deviation across 20 held-out folds.
- **Averaged repeated OOF estimate**: each landmark receives five held-out probabilities, one per repeat, and those probabilities are averaged before computing metrics. This is a cross-fitted ensemble estimate and should be labeled as such.

Patient-cluster bootstrap intervals resample patients and carry all of each sampled patient's landmarks together. These intervals quantify patient-sampling uncertainty conditional on the fitted repeated-CV models; the fold/repeat summaries provide additional information about model-resampling variability.

## Explainability

Exact LightGBM SHAP contributions are calculated on held-out outer-fold patients. Explanations are summarized at three levels:

- information group;
- temporal feature type;
- base clinical concept after stripping temporal suffixes.

Stability is measured across repeated resampling using Spearman rank correlation and top-20 overlap. A deletion faithfulness analysis removes top-ranked concepts and compares the resulting prediction change with matched random concept deletion. The reported deletion experiment uses the four folds of a prespecified repeat; the script can optionally run all repeats.

## Clinical interpretation

The model is evaluated as a risk-stratification/prioritization tool. The high false-alert burden at a high-sensitivity threshold does not support autonomous deployment.
