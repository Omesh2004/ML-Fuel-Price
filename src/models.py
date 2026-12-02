"""Model factories (report Table 6) and time-series model wrappers."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeRegressor

ML_MODELS = ("mlr_ridge", "lasso", "decision_tree", "random_forest", "gradient_boosting", "xgboost", "lstm")

# Small grids: the sample is ~150 rows, so tuning is deliberately coarse.
HYPERPARAMETER_GRIDS: dict[str, list[dict]] = {
    "mlr_ridge": [{"alpha": a} for a in (1.0, 10.0, 100.0)],
    "lasso": [{"alpha": a} for a in (1e-4, 1e-3, 1e-2)],
    "decision_tree": [{"max_depth": d} for d in (2, 3, 4)],
    "random_forest": [{"max_depth": d, "min_samples_leaf": 3} for d in (3, 5)],
    "gradient_boosting": [{"learning_rate": lr, "max_iter": 150} for lr in (0.03, 0.1)],
    "xgboost": [{"max_depth": d, "learning_rate": 0.05, "n_estimators": 200} for d in (2, 3)],
    "lstm": [{"hidden_size": 8, "sequence_length": 12, "epochs": 150}],
}


def _imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)


def make_model(name: str, params: dict | None = None, seed: int = 42):
    """Return an unfitted scikit-learn style estimator for a tabular model."""
    params = dict(params or HYPERPARAMETER_GRIDS[name][0])
    if name == "mlr_ridge":
        return Pipeline([("imputer", _imputer()), ("scaler", RobustScaler()), ("model", Ridge(**params))])
    if name == "lasso":
        return Pipeline([("imputer", _imputer()), ("scaler", RobustScaler()),
                         ("model", Lasso(max_iter=20000, **params))])
    if name == "decision_tree":
        return Pipeline([("imputer", _imputer()), ("model", DecisionTreeRegressor(
            min_samples_leaf=5, random_state=seed, **params))])
    if name == "random_forest":
        return Pipeline([("imputer", _imputer()), ("model", RandomForestRegressor(
            n_estimators=250, max_features=0.5, random_state=seed, n_jobs=1, **params))])
    if name == "gradient_boosting":
        return Pipeline([("imputer", _imputer()), ("model", HistGradientBoostingRegressor(
            max_leaf_nodes=7, l2_regularization=2.0, early_stopping=False, random_state=seed, **params))])
    if name == "xgboost":
        from xgboost import XGBRegressor
        return Pipeline([("imputer", _imputer()), ("model", XGBRegressor(
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, min_child_weight=3,
            random_state=seed, n_jobs=1, verbosity=0, **params))])
    raise ValueError(f"Unknown tabular model {name!r}")


def fit_predict(model, X_train: pd.DataFrame, y_train, X_now: pd.DataFrame) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, np.asarray(y_train, dtype=float))
        return float(model.predict(X_now)[0])


# ---------------------------------------------------------------------------
# Time-series benchmarks
# ---------------------------------------------------------------------------
def forecast_log_time_series_models(history, horizon: int) -> dict[str, np.ndarray]:
    """Univariate SARIMA(1,1,0)(1,0,0)12 and damped seasonal ETS on log values."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    values = np.asarray(pd.to_numeric(pd.Series(history), errors="coerce"), dtype=float)
    if values.ndim != 1 or len(values) < 24 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Time-series models require at least 24 complete positive observations.")
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    log_values = np.log(values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sarima = SARIMAX(log_values, order=(1, 1, 0), seasonal_order=(1, 0, 0, 12),
                         enforce_stationarity=False, enforce_invertibility=False,
                         ).fit(disp=False, maxiter=150, method="powell")
        ets = ExponentialSmoothing(log_values, trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=12, initialization_method="estimated").fit(optimized=True)
    predictions = {"sarima": np.exp(np.asarray(sarima.forecast(horizon), dtype=float)),
                   "ets": np.exp(np.asarray(ets.forecast(horizon), dtype=float))}
    if any(not np.isfinite(p).all() for p in predictions.values()):
        raise FloatingPointError("A time-series model produced non-finite forecasts.")
    return predictions


def forecast_arima_log(history, horizon: int, order=(1, 1, 0)) -> np.ndarray:
    """Non-seasonal ARIMA on log values (price-stage benchmark B1)."""
    values = np.asarray(pd.to_numeric(pd.Series(history), errors="coerce"), dtype=float)
    if len(values) < 24 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("ARIMA requires at least 24 complete positive observations.")
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(np.log(values), order=order, enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False, maxiter=150, method="powell")
    return np.exp(np.asarray(fit.forecast(horizon), dtype=float))


def forecast_arimax_log(history, exog_history: np.ndarray, exog_future: dict[str, np.ndarray],
                        horizon: int) -> dict[str, np.ndarray]:
    """Regression with SARIMA(1,1,0)(1,0,0)12 errors on log demand.

    One fit, then one forecast per supplied future-exogenous setting (for
    example ``{"oracle": actual_drivers, "forecast": projected_drivers}``).
    """
    values = np.asarray(history, dtype=float)
    if len(values) < 36 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("ARIMAX requires at least 36 complete positive observations.")
    exog_history = np.asarray(exog_history, dtype=float)
    if not np.isfinite(exog_history).all():
        raise ValueError("ARIMAX exogenous history contains missing values.")
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(np.log(values), exog=exog_history, order=(1, 1, 0), seasonal_order=(1, 0, 0, 12),
                      enforce_stationarity=False, enforce_invertibility=False,
                      ).fit(disp=False, maxiter=200, method="powell")
        out = {}
        for key, future in exog_future.items():
            future = np.asarray(future, dtype=float).reshape(horizon, -1)
            out[key] = np.exp(np.asarray(fit.forecast(horizon, exog=future), dtype=float))
    return out
