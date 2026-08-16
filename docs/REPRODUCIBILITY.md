# Reproducibility notes

## Randomness

The analysis seed is `20260816`. Patient splits are generated deterministically from this seed and the repeat index.

## Environment

The exact package versions used for the reported analysis are stored in `reproducibility/environment_versions.json`, with the core non-neural Python dependencies also pinned in `reproducibility/requirements-exact.txt`. `pyproject.toml` defines portable version ranges for normal installation. The neural comparator used PyTorch `2.10.0+cpu` in the reported environment.

## Cross-validation outputs

Files under `artifacts/` are intermediate and privacy-sensitive. They are not distributed publicly. The public `results/` directory contains only aggregate summaries that are sufficient to reconstruct the manuscript tables and figures.

## Metric reporting

Repeated CV creates several legitimate but different summaries. This repository reports them separately instead of conflating them:

1. fold-specific metrics;
2. pooled metrics within each repeat;
3. metrics after averaging the five held-out predictions per landmark (cross-fitted ensemble estimate);
4. patient-cluster bootstrap intervals on the averaged cross-fitted predictions.

This separation is deliberate because AUPRC is nonlinear and these summaries need not be numerically identical.

## Explainability normalization

Temporal feature suffixes are normalized before concept-level aggregation so that repeated representations of the same clinical variable (for example, latest value, lag, trend, and cumulative treatment-history summaries) are mapped to a common base concept. The aggregate XAI tables are generated directly from the same normalization functions used by the public analysis scripts.

## Double-blind submissions

A public GitHub repository tied to an author's identity can compromise double-blind review. Keep this repository private or mirror it to an anonymous artifact service during anonymous review if required by the target venue.
