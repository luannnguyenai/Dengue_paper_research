# Public release checklist

Before making this repository public:

- confirm the target conference permits a public code repository during review;
- if review is double-blind, keep the repository private or anonymous;
- verify that `data/raw/`, `data/converted/`, and `artifacts/` are not staged by Git;
- run `git status --ignored` and inspect every tracked file for patient-level information;
- add the final software license after all authors/institutions agree on licensing;
- add `CITATION.cff` only after de-anonymization and the final author list is fixed;
- replace manuscript placeholders for ethics/IRB approval with the approved institutional wording;
- confirm the author block in `main-3.tex` is filled in (it ships with a visible placeholder);
- run `python scripts/12_check_manuscript_numbers.py` and confirm it exits 0, so no manuscript value has drifted from `results/tables/`;
- run `PYTHONPATH=src python -m pytest tests/ -q` and confirm the leakage guards pass;
- confirm every `\includegraphics` target in both manuscripts exists in `results/figures/`;
- work through the outstanding items in `REVIEW_NOTES.md`, in particular the care-context decomposition and the quantile-binned calibration metrics;
- confirm the concurrent-submission policy of every venue targeted, since `main-2.tex` and `main-3.tex` report the same cohort and results;
- regenerate `reproducibility/SHA256SUMS.txt` after the final re-run;
- tag the exact commit used for the submitted manuscript.
