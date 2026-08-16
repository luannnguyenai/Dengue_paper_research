from __future__ import annotations

import pandas as pd

INFORMATION_GROUPS = [
    "static_bio",
    "static_care",
    "dynamic_values",
    "observation_process",
    "treatment_process",
]
TEMPORAL_SUFFIXES = [
    "__last", "__lag1", "__lag2", "__delta1", "__slope2d",
    "__mean3d", "__min3d", "__max3d", "__std3d",
]
CONCEPT_SUFFIXES = [
    "__measured_today", "__days_since_last", "__count",
    *TEMPORAL_SUFFIXES,
    "__today", "__cum_active_days", "__days_since_active",
]


def transform_lightgbm_input(test: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    x = test[bundle["cols"]].copy()
    for column in bundle["cols"]:
        if column in bundle["cats"]:
            x[column] = (
                x[column]
                .astype("string")
                .map(bundle["cat_maps"][column])
                .fillna(-1)
                .astype("int32")
            )
        else:
            x[column] = pd.to_numeric(x[column], errors="coerce").astype("float32")
    return x


def information_group(column: str, feature_sets: dict[str, set[str]]) -> str:
    for group in INFORMATION_GROUPS:
        if column in feature_sets[group]:
            return group
    return "other"


def temporal_type(column: str) -> str:
    for suffix in TEMPORAL_SUFFIXES:
        if column.endswith(suffix):
            return suffix[2:]
    if column.startswith("obs_"):
        for suffix in ["__measured_today", "__count", "__days_since_last"]:
            if column.endswith(suffix):
                return "obs_" + suffix[2:]
    if column.startswith("tx_"):
        for suffix in ["__today", "__lag1", "__cum_active_days", "__days_since_active"]:
            if column.endswith(suffix):
                return "tx_" + suffix[2:]
    return "other"


def base_concept(column: str) -> str:
    concept = column[4:] if column.startswith("obs_") else column
    for suffix in CONCEPT_SUFFIXES:
        if concept.endswith(suffix):
            return concept[: -len(suffix)]
    return concept
