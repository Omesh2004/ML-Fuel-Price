from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from .features import build_feature_frame, make_supervised, training_rows_available_by


def forecast_fleet(history: pd.Series, horizon: int, lookback: int = 36) -> float:
    """Forecast positive fleet stock with a recent log-linear trend.

    Only fleet observations available at the forecast origin are passed in.
    This is a transparent starter assumption; cohort/survival modelling should
    replace it once registration and scrappage data are assembled.
    """
    values = pd.to_numeric(history, errors="coerce").dropna().tail(lookback)
    values = values[values > 0]
    if len(values) < 6:
        raise ValueError("At least 6 positive fleet observations are required for fleet forecasting.")
    if isinstance(values.index, pd.DatetimeIndex):
        # Preserve elapsed calendar time when there are missing fleet months.
        x = ((values.index - values.index.min()) / np.timedelta64(1, "D")).to_numpy(dtype=float) / 30.4375
        next_x = float(x[-1]) + horizon
    else:
        x = np.arange(len(values), dtype=float)
        next_x = float(x[-1]) + horizon
    slope, intercept = np.polyfit(x, np.log(values.to_numpy(dtype=float)), 1)
    prediction = float(np.exp(intercept + slope * next_x))
    if not np.isfinite(prediction) or prediction <= 0:
        raise ValueError("Fleet forecast was non-positive or non-finite.")
    return prediction


def hybrid_forecast_at_origin(
    df: pd.DataFrame,
    features: pd.DataFrame,
    origin_pos: int,
    horizon: int,
    density_kg_per_litre: float,
    lookback: int = 36,
    target_release_lag_months: int = 1,
) -> float:
    """Forecast demand (TMT) from predicted fleet x predicted fuel intensity."""
    if "petrol_fleet_vehicles" not in df.columns:
        raise ValueError("Hybrid model requires petrol_fleet_vehicles in monthly_master.csv")
    if density_kg_per_litre <= 0:
        raise ValueError("density_kg_per_litre must be positive")

    months = pd.DatetimeIndex(df["month"])
    origin_month = months[origin_pos]
    target_pos = origin_pos + horizon
    if target_pos >= len(df):
        raise IndexError("Target month is beyond the available dataset")

    # Historical intensity labels: convert TMT to litres, then divide by fleet.
    fleet = pd.Series(pd.to_numeric(df["petrol_fleet_vehicles"], errors="coerce").to_numpy(), index=months)
    demand_litres = df["demand_tmt"].astype(float) * 1_000_000.0 / density_kg_per_litre
    intensity = demand_litres / fleet.replace(0, np.nan)
    log_intensity = np.log(intensity.where(intensity > 0))

    supervised = make_supervised(features, log_intensity, horizon)
    train = training_rows_available_by(supervised, origin_month, target_release_lag_months)
    if len(train) < 48:
        raise ValueError(f"Only {len(train)} training intensity rows available; need at least 48.")

    X_train = train.drop(columns=["target", "target_month"])
    y_train = train["target"].astype(float)
    X_now = features.iloc[[origin_pos]]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0)),
    ])
    model.fit(X_train, y_train)
    log_u_pred = float(model.predict(X_now)[0])

    # Duan smearing correction reduces log-to-level retransformation bias.
    fitted_log_u = model.predict(X_train)
    residuals = y_train.to_numpy() - fitted_log_u
    smearing = float(np.mean(np.exp(np.clip(residuals, -20, 20))))
    intensity_pred = float(np.exp(log_u_pred) * smearing)

    latest_fleet_pos = origin_pos - target_release_lag_months
    fleet_history = fleet.iloc[: latest_fleet_pos + 1]
    fleet_pred = forecast_fleet(fleet_history, horizon=horizon, lookback=lookback)
    litres_pred = fleet_pred * intensity_pred
    demand_tmt_pred = litres_pred * density_kg_per_litre / 1_000_000.0
    return float(demand_tmt_pred)
