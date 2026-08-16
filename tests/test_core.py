import numpy as np
import pandas as pd

from dengue_forecasting.calibration import threshold_for_sensitivity
from dengue_forecasting.data_pipeline import norm_id, yn
from dengue_forecasting.modeling import patient_folds
from dengue_forecasting.xai_utils import base_concept, temporal_type


def test_id_normalization_only_strips_known_prefix():
    assert norm_id("003-12-3-004") == "12-3-004"
    assert norm_id("66-1-015") == "66-1-015"


def test_binary_parser():
    assert yn("Có") == 1.0
    assert yn("không") == 0.0
    assert np.isnan(yn("unknown"))


def test_patient_folds_are_disjoint_and_complete():
    patients = pd.DataFrame(
        {
            "pid": [f"p{i}" for i in range(40)],
            "y": [0] * 32 + [1] * 8,
            "n_landmarks": 1,
        }
    )
    folds = patient_folds(patients, repeat=1, n_splits=4)
    all_test = set()
    for train_ids, test_ids in folds:
        assert train_ids.isdisjoint(test_ids)
        all_test |= test_ids
    assert all_test == set(patients["pid"])


def test_threshold_targets_positive_rank():
    y = np.array([1] * 10 + [0] * 5)
    p = np.array([0.99, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01])
    threshold = threshold_for_sensitivity(y, p, target=0.9)
    assert (p[y == 1] >= threshold).mean() >= 0.9


def test_treatment_temporal_suffix_normalization():
    feature = "tx_NAC__cum_active_days"
    assert temporal_type(feature) == "tx_cum_active_days"
    assert base_concept(feature) == "tx_NAC"
