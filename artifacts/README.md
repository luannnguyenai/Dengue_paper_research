# Local working artifacts

This directory is intentionally excluded from Git except for this README.

Pipeline runs may create:

- the patient-day landmark dataset;
- the feature manifest;
- outer-fold patient-level predictions;
- trained LightGBM bundles;
- nested calibration metadata.

These files can contain sensitive clinical information or patient-level outputs and must not be pushed to a public repository.
