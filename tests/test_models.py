import numpy as np
import pandas as pd
import pytest

from src.demand import DemandForecaster, evaluate_demand, seasonal_drift_value, seasonal_naive_value
from src.lstm import NumpyLSTMRegressor
from src.price_stage import PriceForecaster, evaluate_price


def test_lstm_analytic_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    X, S, y = rng.normal(size=(6, 4, 3)), rng.normal(size=(6, 2)), rng.normal(size=6)
    model = NumpyLSTMRegressor(hidden_size=3, l2=1e-3)
    params = model._init_params(3, 2)
    _, grads = model.loss_and_grads(params, X, S, y)
    for key in params:
        for idx in np.ndindex(params[key].shape):
            orig = params[key][idx]
            params[key][idx] = orig + 1e-6
            up, _ = model.loss_and_grads(params, X, S, y)
            params[key][idx] = orig - 1e-6
            down, _ = model.loss_and_grads(params, X, S, y)
            params[key][idx] = orig
            assert (up - down) / 2e-6 == pytest.approx(grads[key][idx], rel=1e-4, abs=1e-8)


def test_lstm_learns_a_simple_sequence_signal():
    rng = np.random.default_rng(0)
    X, S = rng.normal(size=(160, 8, 2)), rng.normal(size=(160, 1))
    y = X[:, -2:, 0].sum(axis=1)
    model = NumpyLSTMRegressor(hidden_size=8, epochs=200).fit(X[:130], S[:130], y[:130])
    pred = model.predict(X[130:], S[130:])
    assert 1 - np.mean((pred - y[130:]) ** 2) / np.var(y[130:]) > 0.6


def test_seasonal_benchmarks_only_use_released_values():
    s = pd.Series(np.arange(40, dtype=float))
    # target 30, latest known 18: same-month value 18 is released.
    assert seasonal_naive_value(s, 30, 18) == 18
    # latest known 17: the 12-month-back value (18) is not yet released -> go back 24.
    assert seasonal_naive_value(s, 30, 17) == 6
    assert seasonal_drift_value(s, 30, 17) == pytest.approx(6 + 2 * 12)


def test_demand_forecasts_do_not_change_when_future_data_change(toy):
    origin, h = 110, 3
    changed = toy.copy()
    # Series released with a >= 1-month lag may change from the origin month on;
    # the same-month (lag 0) Delhi price is known at the origin, so only later months change.
    changed.loc[origin:, ["demand_tmt", "iip_index", "petrol_fleet_vehicles", "ev_share", "rainfall_mm"]] *= 1.5
    changed.loc[origin + 1:, "retail_price_inr_litre"] *= 1.5
    for model in ("seasonal_drift", "mlr_ridge", "random_forest", "hybrid_forecast_fleet", "arimax_forecast_drivers"):
        a = DemandForecaster(toy, initial_train_months=60).predict(model, h, origin)
        b = DemandForecaster(changed, initial_train_months=60).predict(model, h, origin)
        assert np.isfinite(a), model
        assert a == pytest.approx(b), model


def test_time_series_benchmarks_forecast_h_plus_lag_steps(toy, monkeypatch):
    import src.demand as demand
    calls = {}

    def fake(history, horizon):
        calls["n"] = len(history)
        return {"sarima": np.arange(1, horizon + 1, dtype=float), "ets": np.arange(1, horizon + 1, dtype=float)}

    monkeypatch.setattr(demand, "forecast_log_time_series_models", fake)
    fc = DemandForecaster(toy, target_release_lag_months=1)
    # Origin 100 knows demand through 99; target 103 is 4 steps after 99.
    assert fc.predict("sarima", 3, 100) == 4.0
    assert calls["n"] == 100


def test_evaluate_demand_window_and_refit(toy):
    fc = DemandForecaster(toy, horizons=(1, 6), initial_train_months=60)
    out = evaluate_demand(fc, {"test": (120, 140)}, ["naive", "mlr_ridge"], refit_every={"test": 4})
    assert set(out["model"]) == {"naive", "mlr_ridge"}
    assert pd.to_datetime(out["target_month"]).min() == toy["month"].iloc[120]
    assert (out.groupby(["horizon", "model"]).size() == 20).all()


def test_price_stage_models_and_ablation(toy):
    demand = pd.Series(toy["demand_tmt"].to_numpy() * 1.01, index=pd.DatetimeIndex(toy["month"]))
    pf = PriceForecaster(toy, horizons=(1, 3), demand_forecasts={1: demand, 3: demand})
    out = evaluate_price(pf, {"test": (110, 140)})
    b0 = out[out.model == "B0_no_change"]
    current = toy.set_index("month")["retail_price_inr_litre"].reindex(pd.to_datetime(b0["origin_month"])).to_numpy()
    assert np.allclose(b0["prediction"], current)
    assert {"B1_arima", "B2_market_ridge", "B3_demand_index", "B4_market_plus_demand"}.issubset(out["model"])
    assert out.loc[out.model == "B2_market_ridge", "shrinkage_gamma"].between(0, 1).all()
    # B3 proportional reference: P(t) * D_hat / D_known.
    row = out[(out.model == "B3_proportional_reference") & (out.horizon == 1)].iloc[0]
    o = int(np.flatnonzero(pf.months == row["origin_month"])[0])
    expected = pf.price.iloc[o] * demand.iloc[o] / pf.demand.iloc[o - 1]
    assert row["prediction"] == pytest.approx(expected)
