#!/usr/bin/env bash
set -euo pipefail

RAW_DIR="${DENGUE_RAW_DIR:-data/raw}"
CONVERTED_DIR="${DENGUE_CONVERTED_DIR:-data/converted}"
WORK_DIR="${DENGUE_WORK_DIR:-artifacts}"
RESULTS_DIR="${DENGUE_RESULTS_DIR:-results/tables}"
FIGURES_DIR="${DENGUE_FIGURES_DIR:-results/figures}"

python scripts/01_build_dataset.py --raw-dir "$RAW_DIR" --converted-dir "$CONVERTED_DIR" --work-dir "$WORK_DIR"

for repeat in 1 2 3 4 5; do
  for fold in 1 2 3 4; do
    python scripts/02_run_primary_cv.py --work-dir "$WORK_DIR" --repeat "$repeat" --fold "$fold"
  done
  python scripts/03_run_representation_ablations.py --work-dir "$WORK_DIR" --repeat "$repeat"
  python scripts/04_run_patient_weight_sensitivity.py --work-dir "$WORK_DIR" --repeat "$repeat"
  python scripts/05_run_nested_calibration.py --work-dir "$WORK_DIR" --repeat "$repeat"
done

if python -c 'import torch' >/dev/null 2>&1; then
  for repeat in 1 2 3 4 5; do
    for fold in 1 2 3 4; do
      # Reported comparator: static_bio only, so it is information-matched to the
      # Dynamic / Dynamic+Obs tree models rather than to Full care-aware.
      python scripts/06_run_masked_gru.py --work-dir "$WORK_DIR" --repeat "$repeat" --fold "$fold"
      # Care-matched variant, for a like-for-like comparison against Full.
      python scripts/06_run_masked_gru.py --work-dir "$WORK_DIR" --repeat "$repeat" --fold "$fold" \
        --static-groups static_bio,static_care,treatment_process --column p_masked_gru_care
    done
  done
else
  echo "torch not installed: skipping MaskedGRU. Install with: pip install -e '.[neural]'"
fi

python scripts/07_run_xai.py --work-dir "$WORK_DIR" --results-dir "$RESULTS_DIR"
python scripts/08_run_xai_faithfulness.py --work-dir "$WORK_DIR" --results-dir "$RESULTS_DIR" --repeats 1
python scripts/09_summarize_results.py --work-dir "$WORK_DIR" --results-dir "$RESULTS_DIR"

# Fold-level and pooled paired inference. Runs off the aggregate tables only, so it
# can be re-executed from the public repository without patient-level data.
python scripts/11_paired_fold_inference.py --results-dir "$RESULTS_DIR"

python scripts/10_make_figures.py --results-dir "$RESULTS_DIR" --figures-dir "$FIGURES_DIR"

# Guard against manuscript/results drift. Fails loudly if any value quoted in
# main-2.tex or main-3.tex no longer matches the regenerated tables.
python scripts/12_check_manuscript_numbers.py --results-dir "$RESULTS_DIR" --quiet
