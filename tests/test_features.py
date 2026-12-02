import numpy as np
import pandas as pd

from src.features import build_feature_frame, make_supervised, target_calendar_features, training_rows_available_by


def test_release_lag_shifts_series_before_transforms(toy):
    f0 = build_feature_frame(toy, {"iip_index": 0})
    f2 = build_feature_frame(toy, {"iip_index": 2})
    assert np.allclose(f2["log_iip_index_t"].iloc[2:].to_numpy(), f0["log_iip_index_t"].iloc[:-2].to_numpy())
    assert np.isnan(f2["log_iip_index_t"].iloc[:2]).all()


def test_features_at_origin_ignore_future_values(toy):
    base = build_feature_frame(toy)
    changed = toy.copy()
    changed.loc[100:, ["demand_tmt", "iip_index", "retail_price_inr_litre"]] *= 3
    after = build_feature_frame(changed)
    pd.testing.assert_frame_equal(base.iloc[:100], after.iloc[:100])


def test_target_calendar_describes_target_month():
    cal = target_calendar_features(pd.DatetimeIndex(["2024-09-01"]), 1)
    assert cal["target_diwali_month"].iloc[0] == 1  # Oct 2024
    assert cal["target_days_in_month"].iloc[0] == 31


def test_supervised_labels_respect_publication_delay(toy):
    feats = build_feature_frame(toy)
    sup = make_supervised(feats, toy["demand_tmt"], 3)
    origin = feats.index[60]
    train = training_rows_available_by(sup, origin, 1)
    assert train["target_month"].max() <= origin - pd.DateOffset(months=1)
