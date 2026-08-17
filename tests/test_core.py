import numpy as np
import pandas as pd
import pytest

from dengue_forecasting.calibration import threshold_for_sensitivity
from dengue_forecasting.data_pipeline import norm_id, trajectory_features, treatment_features, yn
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


def test_patient_folds_differ_across_repeats():
    patients = pd.DataFrame({"pid": [f"p{i}" for i in range(60)], "y": [0] * 48 + [1] * 12})
    first = patient_folds(patients, repeat=1)[0][1]
    second = patient_folds(patients, repeat=2)[0][1]
    assert first != second, "repeats must produce independent partitions"


def test_threshold_targets_positive_rank():
    y = np.array([1] * 10 + [0] * 5)
    p = np.array([0.99, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01])
    threshold = threshold_for_sensitivity(y, p, target=0.9)
    assert (p[y == 1] >= threshold).mean() >= 0.9


def test_treatment_temporal_suffix_normalization():
    feature = "tx_NAC__cum_active_days"
    assert temporal_type(feature) == "tx_cum_active_days"
    assert base_concept(feature) == "tx_NAC"


# --- Leakage and alignment guards ---------------------------------------------
#
# The central claim of this analysis is that no feature at cutoff t depends on a
# record dated after t. The tests below assert that property directly on synthetic
# data, so a future refactor of the shift/rolling logic cannot silently break it.


def _grid(pid="p1", n_days=6):
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    return pd.DataFrame({"pid": pid, "date": dates})


def test_trajectory_features_never_use_future_records():
    grid = _grid(n_days=6)
    # A single spike on the last day: it must not appear in any feature of any
    # earlier cutoff, for any of the generated summaries.
    daily = pd.DataFrame({"pid": "p1", "date": grid["date"], "clin_X": [1.0, 1.0, 1.0, 1.0, 1.0, 999.0]})
    feat, _ = trajectory_features(grid, daily)
    earlier = feat[feat["date"] < grid["date"].iloc[-1]]
    numeric = earlier.select_dtypes(include=[np.number])
    assert not (numeric == 999.0).any().any(), "a future value leaked into an earlier cutoff"
    # The spike must still be visible at its own cutoff.
    assert feat.loc[feat["date"] == grid["date"].iloc[-1], "clin_X__last"].iloc[0] == 999.0


def test_trajectory_lags_and_deltas_are_backward_looking():
    grid = _grid(n_days=4)
    daily = pd.DataFrame({"pid": "p1", "date": grid["date"], "clin_X": [10.0, 20.0, 40.0, 80.0]})
    feat, _ = trajectory_features(grid, daily)
    row = feat.iloc[2]  # cutoff = third day, value 40
    assert row["clin_X__last"] == 40.0
    assert row["clin_X__lag1"] == 20.0
    assert row["clin_X__lag2"] == 10.0
    assert row["clin_X__delta1"] == 20.0            # 40 - 20
    assert row["clin_X__slope2d"] == 15.0           # (40 - 10) / 2
    assert row["clin_X__max3d"] == 40.0             # max(10, 20, 40), never 80
    assert row["clin_X__mean3d"] == pytest.approx((10 + 20 + 40) / 3)


def test_observation_process_counts_only_past_measurements():
    grid = _grid(n_days=5)
    daily = pd.DataFrame({"pid": "p1", "date": grid["date"], "clin_X": [1.0, np.nan, 3.0, np.nan, np.nan]})
    feat, _ = trajectory_features(grid, daily)
    assert list(feat["obs_clin_X__measured_today"]) == [1.0, 0.0, 1.0, 0.0, 0.0]
    assert list(feat["obs_clin_X__count"]) == [1.0, 1.0, 2.0, 2.0, 2.0]
    # Two days after the last measurement on day 3.
    assert feat["obs_clin_X__days_since_last"].iloc[4] == 2.0


def test_forward_fill_does_not_cross_patients():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    grid = pd.concat([pd.DataFrame({"pid": p, "date": dates}) for p in ("p1", "p2")], ignore_index=True)
    daily = pd.DataFrame(
        {"pid": ["p1", "p1", "p1", "p2", "p2", "p2"], "date": list(dates) * 2,
         "clin_X": [5.0, np.nan, np.nan, np.nan, np.nan, np.nan]}
    )
    feat, _ = trajectory_features(grid, daily)
    p2 = feat[feat["pid"] == "p2"]
    assert p2["clin_X__last"].isna().all(), "p1's value carried into p2"


def test_treatment_features_lag_and_cumulative_are_causal():
    grid = _grid(n_days=4)
    daily = pd.DataFrame({"pid": "p1", "date": grid["date"], "tx_CRRT": [0.0, 1.0, 1.0, 0.0]})
    feat, _ = treatment_features(grid, daily)
    assert list(feat["tx_CRRT__today"]) == [0.0, 1.0, 1.0, 0.0]
    assert feat["tx_CRRT__lag1"].iloc[0] != feat["tx_CRRT__lag1"].iloc[0]  # NaN at first row
    assert list(feat["tx_CRRT__lag1"])[1:] == [0.0, 1.0, 1.0]
    assert list(feat["tx_CRRT__cum_active_days"]) == [0.0, 1.0, 2.0, 2.0]
    assert feat["tx_CRRT__days_since_active"].iloc[3] == 1.0
