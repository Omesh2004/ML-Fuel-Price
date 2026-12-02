import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (assess_backtest_readiness, common_target_set, diebold_mariano, metric_row,
                            select_models, summarise)


def test_metric_row_matches_hand_calculation():
    m = metric_row([100, 200], [110, 190], mase_scale=20)
    assert m["mae"] == 10 and m["rmse"] == 10
    assert m["mape_pct"] == pytest.approx((10 + 5) / 2)
    assert m["mase"] == pytest.approx(0.5)


def test_diebold_mariano_sign_and_equal_losses():
    rng = np.random.default_rng(0)
    small, big = rng.normal(0, 1, 60), rng.normal(0, 3, 60)
    res = diebold_mariano(small, big, horizon=1)
    assert res["dm_stat"] < 0 and res["p_value"] < 0.01
    same = diebold_mariano(small, small, horizon=3)
    assert same["p_value"] == 1.0


def test_common_set_and_skill_score():
    rows = []
    for t, (a, b) in enumerate([(10, 12), (20, 18), (30, np.nan)]):
        for model, pred in (("seasonal_naive", b), ("m", a + 1)):
            rows.append({"window": "test", "horizon": 1, "target_month": t, "origin_month": pd.Timestamp("2020-01-01"),
                         "model": model, "actual": a, "prediction": pred})
    fc = common_target_set(pd.DataFrame(rows), ["seasonal_naive", "m"], min_coverage=0.5)
    assert fc["target_month"].nunique() == 2
    # Below the coverage threshold, the sparse model is dropped instead of shrinking the set.
    sparse = common_target_set(pd.DataFrame(rows), ["seasonal_naive", "m"], min_coverage=0.8)
    assert set(sparse["model"]) == {"m"} and sparse["target_month"].nunique() == 3
    series = pd.Series(np.arange(30.0), index=pd.date_range("2018-01-01", periods=30, freq="MS"))
    met = summarise(fc, series, 0).set_index("model")
    assert met.loc["seasonal_naive", "skill_vs_seasonal_naive"] == pytest.approx(0)
    assert met.loc["m", "skill_vs_seasonal_naive"] == pytest.approx(1 - 1 / 2)


def test_selection_uses_development_window_only():
    metrics = pd.DataFrame([
        {"window": "development", "horizon": 1, "model": "a", "n": 10, "mae": 1.0, "mape_pct": 1},
        {"window": "development", "horizon": 1, "model": "b", "n": 10, "mae": 2.0, "mape_pct": 2},
        {"window": "test", "horizon": 1, "model": "b", "n": 10, "mae": 0.1, "mape_pct": 0.1},
        {"window": "development", "horizon": 1, "model": "oracle", "n": 10, "mae": 0.5, "mape_pct": 0.5},
    ])
    sel = select_models(metrics, excluded={"oracle"})
    assert sel["selected_model"].tolist() == ["a"]


def test_backtest_readiness_requires_complete_holdout():
    y = pd.Series(np.arange(120, dtype=float))
    assert assess_backtest_readiness(y, test_months=24, min_train_rows=60, target_release_lag_months=1)["ready"]
    y.iloc[-3] = np.nan
    assert not assess_backtest_readiness(y, test_months=24, min_train_rows=60)["ready"]


def test_app_payload_reads_future_forecasts(tmp_path):
    from app import forecast_payload, latest_completed_run
    run = tmp_path / "runs" / "20260101T000000Z_x"
    run.mkdir(parents=True)
    (run / "run_manifest.json").write_text(json.dumps({"status": "COMPLETED"}))
    frame = pd.DataFrame([
        {"stage": "demand", "horizon": 1, "origin_month": "2026-11", "target_month": "2026-12", "model": "seasonal_drift",
         "unit": "thousand tonnes", "forecast": 3800.0, "lower_80": 3600.0, "upper_80": 4000.0, "latest_observed_value": 3795.0},
        {"stage": "price", "horizon": 1, "origin_month": "2026-10", "target_month": "2026-11", "model": "B0_no_change",
         "unit": "INR per litre", "forecast": 102.12, "lower_80": np.nan, "upper_80": np.nan, "latest_observed_value": 102.12},
    ])
    frame.to_csv(run / "future_forecasts.csv", index=False)
    assert latest_completed_run(tmp_path / "runs") == run
    payload = forecast_payload(pd.read_csv(run / "future_forecasts.csv"), run.name, 1)
    assert payload["price"]["forecast"] == 102.12 and payload["price"]["lower_80"] is None
    assert payload["demand"]["target_month"] == "2026-12"
    with pytest.raises(ValueError):
        forecast_payload(frame, run.name, 5)
