from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_SEED = 20260816
N_OUTER_FOLDS = 4
N_REPEATS = 5


def load_dataset(work_dir: Path | str):
    work_dir = Path(work_dir)
    parquet = work_dir / "landmark_dataset.parquet"
    pickle = work_dir / "landmark_dataset.pkl"
    if parquet.exists():
        data = pd.read_parquet(parquet)
    elif pickle.exists():
        data = pd.read_pickle(pickle)
    else:
        raise FileNotFoundError("landmark_dataset.parquet/.pkl not found in work directory")
    data["pid"] = data["pid"].astype(str)
    manifest = json.loads((work_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    return data, manifest


def eligible_landmarks(data: pd.DataFrame) -> pd.DataFrame:
    return data[data["valid_primary"].astype(bool) & data["valid_48"].astype(bool)].copy()


def patient_table(landmarks: pd.DataFrame) -> pd.DataFrame:
    return landmarks.groupby("pid", as_index=False).agg(
        y=("y48_any", "max"),
        n_landmarks=("y48_any", "size"),
    )


def patient_folds(
    patients: pd.DataFrame,
    repeat: int,
    seed: int = DEFAULT_SEED,
    n_splits: int = N_OUTER_FOLDS,
):
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed + repeat * 17,
    )
    folds = []
    for train_idx, test_idx in splitter.split(patients["pid"], patients["y"]):
        train_ids = set(patients.iloc[train_idx]["pid"])
        test_ids = set(patients.iloc[test_idx]["pid"])
        folds.append((train_ids, test_ids))
    return folds


def prune_features(train: pd.DataFrame, columns: list[str]) -> list[str]:
    return [
        c
        for c in columns
        if c in train.columns
        and train[c].isna().mean() <= 0.995
        and train[c].nunique(dropna=True) > 1
    ]


def prepare_lightgbm(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
):
    used = prune_features(train, columns)
    x_train = train[used].copy()
    x_test = test[used].copy()
    categorical = []
    category_maps: dict[str, dict[str, int]] = {}

    for column in used:
        is_cat = train[column].dtype == "object" or str(train[column].dtype).startswith("category")
        if is_cat:
            values = pd.Index(x_train[column].astype("string").dropna().unique())
            mapping = {value: i for i, value in enumerate(values)}
            category_maps[column] = mapping
            x_train[column] = x_train[column].astype("string").map(mapping).fillna(-1).astype("int32")
            x_test[column] = x_test[column].astype("string").map(mapping).fillna(-1).astype("int32")
            categorical.append(column)
        else:
            x_train[column] = pd.to_numeric(x_train[column], errors="coerce").astype("float32")
            x_test[column] = pd.to_numeric(x_test[column], errors="coerce").astype("float32")

    return x_train, x_test, used, categorical, category_maps


def fit_lightgbm(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    seed: int,
    sample_weight: np.ndarray | None = None,
):
    # Imported lazily so that dataset construction, fold splitting and the test
    # suite do not require a working LightGBM/OpenMP build.
    from lightgbm import LGBMClassifier

    x_train, x_test, used, categorical, category_maps = prepare_lightgbm(train, test, columns)
    y_train = train["y48_any"].astype(int).to_numpy()
    positive = max(int(y_train.sum()), 1)
    negative = max(len(y_train) - positive, 1)

    model = LGBMClassifier(
        n_estimators=220,
        learning_rate=0.035,
        num_leaves=15,
        max_depth=5,
        min_child_samples=35,
        subsample=0.9,
        colsample_bytree=0.75,
        reg_lambda=4,
        reg_alpha=0.2,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
        scale_pos_weight=float(np.sqrt(negative / positive)),
    )
    model.fit(
        x_train,
        y_train,
        sample_weight=sample_weight,
        categorical_feature=categorical if categorical else "auto",
    )
    probabilities = model.predict_proba(x_test)[:, 1]
    return probabilities, model, used, categorical, category_maps


def fit_static_logistic(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    seed: int = DEFAULT_SEED,
):
    used = prune_features(train, columns)
    categorical = [
        c for c in used if train[c].dtype == "object" or str(train[c].dtype).startswith("category")
    ]
    numeric = [c for c in used if c not in categorical]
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
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=8)),
                    ]
                ),
                categorical,
            )
        )

    preprocessor = ColumnTransformer(transformers)
    x_train = preprocessor.fit_transform(train[used])
    x_test = preprocessor.transform(test[used])
    model = LogisticRegression(
        max_iter=1200,
        solver="liblinear",
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(x_train, train["y48_any"].astype(int))
    return model.predict_proba(x_test)[:, 1]


def save_lightgbm_bundle(
    output_path: Path | str,
    model,
    columns: list[str],
    categorical: list[str],
    category_maps: dict,
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "cols": columns,
            "cats": categorical,
            "cat_maps": category_maps,
        },
        output_path,
        compress=3,
    )
