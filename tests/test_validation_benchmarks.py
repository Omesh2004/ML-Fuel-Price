import numpy as np
import pandas as pd

from src.validation import evaluate_direct_models


def _sample_frame(n=132):
    months = pd.date_range('2012-01-01', periods=n, freq='MS')
    t = np.arange(n)
    demand = 1200 + 8 * t + 100 * np.sin(2 * np.pi * t / 12)
    return pd.DataFrame({
        'month': months,
        'demand_tmt': demand,
        'retail_price_inr_litre': 60 + 0.15 * t,
        'crude_usd_bbl': 70 + 5 * np.sin(2 * np.pi * t / 12),
    })


def test_benchmarks_are_scored_when_ml_training_gate_is_not_met():
    df = _sample_frame(110)
    # Deliberately make the ML threshold unattainable while baseline history exists.
    forecasts, metrics = evaluate_direct_models(
        df, horizons=(1,), initial_train_months=150, test_months=12,
        target_release_lag_months=1,
    )
    assert {'naive', 'seasonal_naive', 'seasonal_drift_36m'}.issubset(set(forecasts.model))
    assert not {'ridge', 'random_forest', 'hist_gradient_boosting'}.intersection(set(forecasts.model))
    assert set(metrics.model) == {'naive', 'seasonal_naive', 'seasonal_drift_36m'}


def test_explicit_evaluation_window_respects_target_month_bounds():
    df = _sample_frame(132)
    forecasts, _ = evaluate_direct_models(
        df, horizons=(1, 3), initial_train_months=36,
        target_release_lag_months=1, start_position=90, end_position=120,
    )
    assert forecasts.target_month.min() >= df.month.iloc[90]
    assert forecasts.target_month.max() < df.month.iloc[120]
