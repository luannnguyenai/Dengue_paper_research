# Data access, privacy, and governance

The raw data are private clinical records and are **not included** in this repository. The repository contains only analysis code, aggregate result tables, and figures.

Do not commit:

- raw spreadsheets;
- patient identifiers;
- landmark-level datasets;
- out-of-fold patient-level prediction files;
- trained models that may encode sensitive training data;
- calibration files keyed to patient-level predictions.

The `artifacts/` directory is git-ignored for this reason.

Users with authorized access to the source data can reconstruct the analysis using the expected file layout documented in `data/README.md`.

The final outcome-summary source is used for label construction only. It is not a predictor source.

Ethics/IRB approval identifiers and data-use terms should be documented in the conference manuscript according to the governing institutional approvals. They are not invented or hard-coded in this repository.
