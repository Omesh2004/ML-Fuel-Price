from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge

from .features import build_feature_frame, make_supervised, training_rows_available_by
from .models import make_models
from .validation import _metric_row

PRICE_MARKET_SERIES = [
    "crude_inr_bbl", "crude_usd_bbl", "usd_inr", "petrol_fob_usd_bbl",
    "central_excise_inr_litre", "delhi_vat_rate_pct", "tax_inr_litre",
]


def build_price_features(df: pd.DataFrame, release_lags_months: dict[str, int] | None = None) -> pd.DataFrame:
    """Build monthly price-stage predictors from observed canonical columns."""
    idx = pd.DatetimeIndex(df["month"], name="month")
    columns: dict[str, np.ndarray] = {}
    price = pd.to_numeric(df["retail_price_inr_litre"], errors="coerce")
    columns["price_t"] = price.to_numpy()
    for lag in (1, 2, 3, 6, 12):
        columns[f"price_lag_{lag}"] = price.shift(lag).to_numpy()
    for period in (1, 3, 6, 12):
        columns[f"price_pct_change_{period}"] = price.pct_change(periods=period, fill_method=None).to_numpy()
        columns[f"price_diff_{period}"] = price.diff(periods=period).to_numpy()

    release_lags = {"petrol_fob_usd_bbl": 1}
    if release_lags_months:
        for key, value in release_lags_months.items():
            if int(value) < 0:
                raise ValueError(f"Release lag for {key} cannot be negative.")
            release_lags[key] = int(value)

    for col in PRICE_MARKET_SERIES:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if release_lags.get(col, 0):
            s = s.shift(int(release_lags[col]))
        if not s.notna().any():
            continue
        columns[f"{col}_t"] = s.to_numpy()
        for lag in (1, 2, 3, 6, 12):
            columns[f"{col}_lag_{lag}"] = s.shift(lag).to_numpy()
        for period in (1, 3, 6, 12):
            columns[f"{col}_pct_change_{period}"] = s.pct_change(periods=period, fill_method=None).to_numpy()
            columns[f"{col}_diff_{period}"] = s.diff(periods=period).to_numpy()
        for window in (3, 6, 12):
            columns[f"{col}_rolling_mean_{window}"] = s.rolling(window, min_periods=window).mean().to_numpy()
            columns[f"{col}_rolling_std_{window}"] = s.rolling(window, min_periods=window).std().to_numpy()

    month_num = idx.month.to_numpy()
    columns["month_sin"] = np.sin(2 * np.pi * month_num / 12.0)
    columns["month_cos"] = np.cos(2 * np.pi * month_num / 12.0)
    columns["time_index_years"] = np.arange(len(idx), dtype=float) / 12.0
    columns["daily_pricing_regime_post_2017_06"] = (idx >= "2017-06-01").astype(int)
    return pd.DataFrame(columns, index=idx).replace([np.inf, -np.inf], np.nan)


def _ridge_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scaler", RobustScaler()),
        ("model", Ridge(alpha=10.0)),
    ])


def _cross_fitted_demand_predictions(
    df: pd.DataFrame,
    horizon: int,
    initial_train_months: int,
    demand_model_name: str = "ridge",
    release_lags_months: dict[str, int] | None = None,
    target_release_lag_months: int = 1,
) -> pd.Series:
    """Forecast D(t+h) at each historical origin t using only labels known by t."""
    months = pd.DatetimeIndex(df["month"])
    demand = pd.Series(pd.to_numeric(df["demand_tmt"], errors="coerce").to_numpy(), index=months)
    features = build_feature_frame(df, release_lags_months=release_lags_months)
    supervised = make_supervised(features, demand, horizon)
    predictions = pd.Series(np.nan, index=months, name="demand_forecast_oof", dtype=float)
    models = make_models()
    if demand_model_name not in models:
        raise ValueError(f"Unknown demand_model_name {demand_model_name!r}; choose from {list(models)}")

    for origin_pos, origin_month in enumerate(months):
        if origin_pos + 1 < initial_train_months + horizon:
            continue
        train = training_rows_available_by(supervised, origin_month, target_release_lag_months)
        if len(train) < initial_train_months:
            continue
        X_train = train.drop(columns=["target", "target_month"])
        y_train = train["target"].astype(float)
        model = make_models()[demand_model_name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)
            predictions.iloc[origin_pos] = float(model.predict(features.iloc[[origin_pos]])[0])
    return predictions


def evaluate_price_stage(
    df: pd.DataFrame,
    horizons=(1, 3, 6, 12),
    initial_train_months: int = 84,
    test_months: int = 24,
    demand_model_name: str = "ridge",
    stage2_min_train_rows: int = 48,
    release_lags_months: dict[str, int] | None = None,
    demand_target_release_lag_months: int = 1,
    price_target_release_lag_months: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate B0, B2 and B4 on reconstructed price levels.

    B0 and B2 are independent of Stage-1 demand availability. B4 is evaluated
    only where genuine cross-fitted demand forecasts exist. The scored target is
    actual retail price in INR/litre, reconstructed from predicted log changes.
    """
    if price_target_release_lag_months < 0:
        raise ValueError("price_target_release_lag_months must be non-negative")
    months = pd.DatetimeIndex(df["month"])
    price = pd.Series(pd.to_numeric(df["retail_price_inr_litre"], errors="coerce").to_numpy(), index=months)
    if price.notna().sum() < stage2_min_train_rows + max(horizons):
        raise ValueError("Not enough observed retail-price months for Stage-2 rolling validation.")

    test_start_pos = max(0, len(df) - test_months)
    test_start_month = months[test_start_pos]
    price_features = build_price_features(df, release_lags_months=release_lags_months)
    log_price = np.log(price.where(price > 0))
    all_forecasts: list[dict] = []

    demand_available = "demand_tmt" in df.columns and pd.to_numeric(df["demand_tmt"], errors="coerce").notna().sum() >= initial_train_months + max(horizons)

    for horizon in horizons:
        demand_oof = (
            _cross_fitted_demand_predictions(
                df, horizon, initial_train_months, demand_model_name,
                release_lags_months=release_lags_months,
                target_release_lag_months=demand_target_release_lag_months,
            )
            if demand_available else pd.Series(np.nan, index=months, name="demand_forecast_oof")
        )
        target_change = log_price.shift(-horizon) - log_price
        target_month = pd.Series(months, index=months).shift(-horizon)
        supervised = price_features.copy()
        supervised["target"] = target_change
        supervised["target_month"] = target_month
        supervised["demand_forecast_oof"] = demand_oof
        supervised = supervised.dropna(subset=["target", "target_month"])

        base_cols = list(price_features.columns)
        for target_pos in range(test_start_pos, len(df)):
            origin_pos = target_pos - horizon
            if origin_pos < 0:
                continue
            origin_month = months[origin_pos]
            target_month_value = months[target_pos]
            if target_month_value < test_start_month:
                continue
            actual_price = price.iloc[target_pos]
            current_price = price.iloc[origin_pos]
            if not np.isfinite(actual_price) or not np.isfinite(current_price) or actual_price <= 0 or current_price <= 0:
                continue

            price_label_cutoff = origin_month - pd.DateOffset(months=price_target_release_lag_months)
            train = supervised.loc[supervised["target_month"] <= price_label_cutoff]
            if len(train) < stage2_min_train_rows:
                continue

            # B0: no-change price forecast.
            all_forecasts.append({
                "horizon": horizon, "origin_month": origin_month,
                "target_month": target_month_value, "model": "B0_no_change",
                "actual": float(actual_price), "prediction": float(current_price),
            })

            # B2: market and price-history features only.
            b2 = _ridge_pipeline()
            X2_train = train[base_cols]
            y_train = train["target"].astype(float)
            X2_now = price_features.iloc[[origin_pos]][base_cols]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                b2.fit(X2_train, y_train)
                change2 = float(b2.predict(X2_now)[0])
            price2 = current_price * float(np.exp(np.clip(change2, -2, 2)))
            all_forecasts.append({
                "horizon": horizon, "origin_month": origin_month,
                "target_month": target_month_value, "model": "B2_market_only",
                "actual": float(actual_price), "prediction": price2,
            })

            # B4: same Stage-2 features plus genuinely cross-fitted demand.
            demand_pred_now = demand_oof.iloc[origin_pos]
            train_b4 = train.loc[train["demand_forecast_oof"].notna()]
            if np.isfinite(demand_pred_now) and len(train_b4) >= stage2_min_train_rows:
                X4_train = train_b4[base_cols + ["demand_forecast_oof"]]
                y4_train = train_b4["target"].astype(float)
                X4_now = price_features.iloc[[origin_pos]][base_cols].copy()
                X4_now["demand_forecast_oof"] = float(demand_pred_now)
                b4 = _ridge_pipeline()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    b4.fit(X4_train, y4_train)
                    change4 = float(b4.predict(X4_now)[0])
                price4 = current_price * float(np.exp(np.clip(change4, -2, 2)))
                all_forecasts.append({
                    "horizon": horizon, "origin_month": origin_month,
                    "target_month": target_month_value, "model": "B4_market_plus_demand",
                    "actual": float(actual_price), "prediction": price4,
                })

    forecasts = pd.DataFrame(all_forecasts)
    if forecasts.empty:
        raise ValueError("No price forecasts generated. Check price coverage and training-window settings.")

    metrics_rows = []
    for horizon, group in forecasts.groupby("horizon"):
        for model_name, part in group.groupby("model"):
            first_origin = part["origin_month"].min()
            history = price.loc[price.index <= first_origin]
            scale = float((history - history.shift(12)).abs().dropna().mean())
            metrics = _metric_row(part["actual"], part["prediction"], scale)
            metrics_rows.append({"horizon": horizon, "model": model_name, **metrics})
    metrics = pd.DataFrame(metrics_rows).sort_values(["horizon", "mae"]).reset_index(drop=True)
    return forecasts, metrics
