from __future__ import annotations

import random
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _cast_str(x):
    return x.astype(str)


def make_tabular_preprocessor(df: pd.DataFrame, columns: list[str], min_frequency: int = 5):
    columns = [
        c
        for c in columns
        if c in df.columns and df[c].isna().mean() <= 0.995 and df[c].nunique(dropna=True) > 1
    ]
    categorical = [
        c for c in columns if df[c].dtype == "object" or str(df[c].dtype).startswith("category")
    ]
    numeric = [c for c in columns if c not in categorical]
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("to_str", FunctionTransformer(_cast_str, validate=False)),
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                min_frequency=min_frequency,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0), columns


def fit_transform_tabular(preprocessor, train: pd.DataFrame, test: pd.DataFrame):
    x_train = np.asarray(preprocessor.fit_transform(train), dtype=np.float32)
    x_test = np.asarray(preprocessor.transform(test), dtype=np.float32)
    return x_train, x_test


def choose_sequence_variables(dev: pd.DataFrame, manifest: dict, max_vars: int = 48):
    last_features = [
        c
        for c in manifest["dynamic_values"]
        if c.endswith("__last") and (c.startswith("clin_") or c.startswith("lab_"))
    ]
    candidates = []
    for feature in last_features:
        base = feature[:-6]
        mask = f"obs_{base}__measured_today"
        gap = f"obs_{base}__days_since_last"
        if mask not in dev.columns or gap not in dev.columns:
            continue
        values = dev[feature]
        if not pd.api.types.is_numeric_dtype(values):
            continue
        measurement_rate = float(dev[mask].fillna(0).astype(float).mean())
        if values.nunique(dropna=True) <= 1 or measurement_rate < 0.01:
            continue
        candidates.append((measurement_rate, feature, mask, gap))

    candidates.sort(reverse=True)
    critical_tokens = [
        "PULSE", "SBP", "DBP", "MAP", "PP", "BREATH", "GCS", "Suy hô hấp",
        "HCT", "PLT", "WBC", "AST", "ALT", "CREATININ", "TQINR", "LACTATE",
        "TROPONIN", "ALBUMIN", "BILIRUBIN", "FIBRINOGEN", "APTT", "PO2", "HCO3", "PHDM",
    ]
    selected = [
        item for item in candidates if any(token.lower() in item[1].lower() for token in critical_tokens)
    ]
    for item in candidates:
        if item not in selected:
            selected.append(item)
        if len(selected) >= max_vars:
            break
    return selected[:max_vars]


class SequenceBuilder:
    """Build trailing daily sequences without using rows after the prediction cutoff."""

    def __init__(self, history_df: pd.DataFrame, variables, seq_len: int = 7):
        self.seq_len = seq_len
        self.variables = variables
        self.value_cols = [x[1] for x in variables]
        self.mask_cols = [x[2] for x in variables]
        self.delta_cols = [x[3] for x in variables]
        history = history_df.sort_values(["pid", "prediction_date"]).copy()
        self.by_pid = {pid: group.reset_index(drop=True) for pid, group in history.groupby("pid", sort=False)}
        self.position = {}
        for pid, group in self.by_pid.items():
            for i, dt in enumerate(pd.to_datetime(group["prediction_date"])):
                self.position[(str(pid), pd.Timestamp(dt))] = i

    def fit_stats(self, train_target_df: pd.DataFrame):
        pids = set(train_target_df["pid"].astype(str))
        rows = pd.concat([self.by_pid[pid] for pid in pids if pid in self.by_pid], ignore_index=True)
        values = rows[self.value_cols].astype(float).to_numpy()
        masks = rows[self.mask_cols].fillna(0).astype(float).to_numpy()
        observed = np.where(masks > 0.5, values, np.nan)
        mean = np.nanmean(observed, axis=0)
        std = np.nanstd(observed, axis=0)
        mean = np.where(np.isfinite(mean), mean, np.nanmedian(values, axis=0))
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        return self

    def build(self, target_df: pd.DataFrame):
        n = len(target_df)
        f = len(self.value_cols)
        length = self.seq_len
        x = np.zeros((n, length, f), np.float32)
        m = np.zeros((n, length, f), np.float32)
        d = np.full((n, length, f), 30.0, np.float32)
        valid = np.zeros((n, length), np.float32)

        for row_index, (_, row) in enumerate(target_df.iterrows()):
            pid = str(row["pid"])
            prediction_date = pd.Timestamp(row["prediction_date"])
            if pid not in self.by_pid or (pid, prediction_date) not in self.position:
                continue
            history = self.by_pid[pid]
            end = self.position[(pid, prediction_date)]
            start = max(0, end - length + 1)
            subset = history.iloc[start : end + 1]
            offset = length - len(subset)

            values = subset[self.value_cols].astype(float).to_numpy()
            masks = subset[self.mask_cols].fillna(0).astype(float).to_numpy()
            gaps = subset[self.delta_cols].astype(float).fillna(30).clip(0, 30).to_numpy()
            standardized = (values - self.mean) / self.std
            standardized = np.where(np.isfinite(standardized), standardized, 0.0)
            standardized = np.where(masks > 0.5, standardized, 0.0)

            x[row_index, offset:] = standardized
            m[row_index, offset:] = masks
            d[row_index, offset:] = gaps
            valid[row_index, offset:] = 1.0
        return x, m, d, valid


def sqrt_pos_weight(y, cap: float = 8.0) -> float:
    y = np.asarray(y)
    positive = max(float(y.sum()), 1.0)
    negative = max(float(len(y) - y.sum()), 1.0)
    return min(cap, max(1.0, float(np.sqrt(negative / positive))))
