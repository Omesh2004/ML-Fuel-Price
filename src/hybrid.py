from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .features import make_supervised, training_rows_available_by


def forecast_fleet(history: pd.Series, horizon: int, lookback: int = 36) -> float:
    """Transparent log-linear fleet-stock trend; requires verified fleet history."""
    values = pd.to_numeric(history, errors="coerce").dropna().tail(lookback)
    values = values[values > 0]
    if len(values) < 6:
        raise ValueError("At least 6 positive fleet observations are required")
    if isinstance(values.index, pd.DatetimeIndex):
        x = ((values.index - values.index.min()) / np.timedelta64(1, "D")).to_numpy(float) / 30.4375
        next_x = float(x[-1]) + horizon
    else:
        x = np.arange(len(values), dtype=float)
        next_x = float(x[-1]) + horizon
    slope, intercept = np.polyfit(x, np.log(values.to_numpy(float)), 1)
    pred = float(np.exp(intercept + slope * next_x))
    if not np.isfinite(pred) or pred <= 0:
        raise ValueError("Fleet forecast is non-positive or non-finite")
    return pred


def hybrid_forecast_at_origin(df: pd.DataFrame, features: pd.DataFrame, origin_pos: int,
                              horizon: int, density_kg_per_litre: float, lookback: int = 36,
                              target_release_lag_months: int = 1) -> float:
    """Forecast demand from fleet stock times cross-fitted fuel-use intensity."""
    if "petrol_fleet_vehicles" not in df:
        raise ValueError("Hybrid model requires petrol_fleet_vehicles")
    if density_kg_per_litre <= 0:
        raise ValueError("density_kg_per_litre must be positive")
    months = pd.DatetimeIndex(df.month)
    origin_month = months[origin_pos]
    fleet = pd.Series(pd.to_numeric(df.petrol_fleet_vehicles, errors="coerce").to_numpy(float), index=months)
    demand_litres = pd.to_numeric(df.demand_tmt, errors="coerce") * 1_000_000.0 / density_kg_per_litre
    intensity = demand_litres / fleet.replace(0, np.nan)
    log_intensity = np.log(intensity.where(intensity > 0))
    supervised = make_supervised(features, log_intensity, horizon)
    train = training_rows_available_by(supervised, origin_month, target_release_lag_months)
    if len(train) < 48:
        raise ValueError(f"Only {len(train)} training intensity rows available; need at least 48")
    X, y = train.drop(columns=["target", "target_month"]), train.target.astype(float)
    model = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                      ("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))])
    model.fit(X, y)
    pred_log = float(model.predict(features.iloc[[origin_pos]])[0])
    residuals = y.to_numpy() - model.predict(X)
    smear = float(np.mean(np.exp(np.clip(residuals, -20, 20))))
    intensity_pred = float(np.exp(pred_log) * smear)
    latest_fleet_pos = origin_pos - target_release_lag_months
    fleet_pred = forecast_fleet(fleet.iloc[:latest_fleet_pos + 1], horizon, lookback)
    return float(fleet_pred * intensity_pred * density_kg_per_litre / 1_000_000.0)
