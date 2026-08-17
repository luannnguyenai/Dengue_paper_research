# Experimental sequence

The repository follows the scientific execution order used to construct the cohort, evaluate predictive representations, calibrate the primary model, and audit explanations.

## 1. Cohort and landmark construction

`01_build_dataset.py`

- Load the authorized clinical spreadsheets.
- Normalize patient identifiers.
- Build daily clinical, laboratory, observation-process, and treatment histories.
- Construct leakage-controlled prediction landmarks.
- Construct the 24-hour and 48-hour event labels.
- Write the private landmark dataset and feature manifest to `artifacts/`.

## 2. Primary patient-disjoint evaluation

`02_run_primary_cv.py`

For each of 5 repeats × 4 folds:

- split by patient;
- fit static logistic and LightGBM baselines;
- fit dynamic-value, observation-augmented, and full care-aware LightGBM models;
- save held-out predictions and the tree models required for SHAP analysis.

No patient contributes landmarks to both training and held-out data within a fold.

## 3. Representation ablations

`03_run_representation_ablations.py`

Add controlled representations using the same patient folds:

- latest state;
- latest state + short trend;
- compact care-aware representation;
- `lgb_obs_static_care` — dynamic + observation + **admission-time care context only**;
- `lgb_obs_treatment` — dynamic + observation + **in-admission treatment history only**;
- `lgb_full_lagged_care_only` — full care-aware with the same-day `tx_*__today` columns removed.

This experiment tests whether predictive utility comes from updated patient state, explicit short-term change, broader longitudinal summaries, or care context. The last three arms exist because the headline `Full − Dynamic` increment adds admission-time care context and in-admission treatment together and therefore does not identify either; the final arm bounds the residual same-calendar-day channel. These were added after review and have not yet been run on the private data.

## 4. Landmark-weighting sensitivity

`04_run_patient_weight_sensitivity.py`

Refit the full model with each patient's landmarks weighted to sum to approximately equal total training weight. This tests whether patients with longer eligible stays disproportionately determine the result.

## 5. Nested calibration and clinical operating point

`05_run_nested_calibration.py`

Within each outer training fold:

- generate inner patient-level out-of-fold predictions;
- fit Platt calibration;
- select a threshold targeting ~90% sensitivity;
- apply both to the untouched outer fold.

## 6. Neural sequence comparator

`06_run_masked_gru.py`

Train a fixed lightweight MaskedGRU using seven-day values, observation masks, time gaps, and static covariates. It is a comparator, not a proposed architecture.

As reported, its static branch receives `static_bio` only and its sequence branch is capped at 48 variables, so it is information-matched to **Dynamic / Dynamic+Obs**, not to Full care-aware. `run_all.sh` also runs a care-matched variant into `p_masked_gru_care` via `--static-groups static_bio,static_care,treatment_process`.

## 7. Cross-fitted explainability audit

`07_run_xai.py`

- exact SHAP on held-out patients;
- information-group attribution;
- temporal-type attribution;
- concept-level importance;
- stability across five independently reshuffled repeats.

## 8. Explanation faithfulness

`08_run_xai_faithfulness.py`

Delete top-ranked concepts and compare prediction changes with random concept deletion. The conference analysis used repeat 1 as a prespecified faithfulness audit. Use `--repeats 1,2,3,4,5` for the more computationally expensive all-repeat analysis.

## 9. Aggregate reporting

`09_summarize_results.py`

Generate only privacy-safe aggregate metrics and figures. Patient-level prediction files remain in `artifacts/` and are excluded from Git.

## 10. Paper-facing figures

`10_make_figures.py`

Regenerate the final PNG/PDF figures from aggregate result tables only. No patient-level data are required for this step. Emits `task_protocol`, `information_ladder`, `model_performance`, `feature_efficiency`, `operating_point`, and `xai_group_share` (also written under the `xai_group_audit` name used by the manuscripts).

## 11. Fold-level and pooled paired inference

`11_paired_fold_inference.py`

Compute per-repeat pooled single-fit summaries and paired differences across the 20 outer folds (paired *t* intervals, Wilcoxon signed-rank) for every representation contrast. Runs off `results/tables/` alone, so it is reproducible from the public repository. Use these intervals for any claim that one representation beats another, because the cross-fitted ensemble estimate averages five models and does not describe single-fit behaviour.

## 12. Manuscript consistency check

`12_check_manuscript_numbers.py`

Assert that every value quoted in `main-2.tex` and `main-3.tex` matches the regenerated tables. Exits non-zero on any drift. Run before every submission; `run_all.sh` invokes it as its final step.
