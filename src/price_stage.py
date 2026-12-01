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
    """Build predictors known at the forecast origin (end of the labelled month).

    Price-history terms are computed from the last completed month. A market
    source's configured publication lag is applied before deriving lags/trends.
    Point-in-time revisions are still unavailable for current PPAC vintages.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(df["month"]), name="month")
    columns: dict[str, np.ndarray] = {}
    price = pd.to_numeric(df["retail_price_inr_litre"], errors="coerce")
    # Retail monthly price is complete at the end of that month. For a forecast
    # origin at month t, this value is available; historical lags remain useful.
    columns["price_t"] = price.to_numpy()
    for lag in (1, 2, 3, 6, 12):
        columns[f"price_lag_{lag}"] = price.shift(lag).to_numpy()
    for period in (1, 3, 6, 12):
        columns[f"price_pct_change_{period}"] = price.pct_change(periods=period, fill_method=None).to_numpy()
        columns[f"price_diff_{period}"] = price.diff(periods=period).to_numpy()
    for window in (3, 6, 12):
        columns[f"price_rolling_mean_{window}"] = price.rolling(window, min_periods=window).mean().to_numpy()
        columns[f"price_rolling_std_{window}"] = price.rolling(window, min_periods=window).std().to_numpy()

    lags = {"petrol_fob_usd_bbl": 1, "crude_usd_bbl": 1, "usd_inr": 1,
            "crude_inr_bbl": 1, "central_excise_inr_litre": 0,
            "delhi_vat_rate_pct": 0, "tax_inr_litre": 0}
    if release_lags_months:
        for key, value in release_lags_months.items():
            if int(value) < 0:
                raise ValueError(f"Release lag for {key} cannot be negative")
            lags[key] = int(value)
    for col in PRICE_MARKET_SERIES:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").shift(lags.get(col, 0))
        if not s.notna().any():
            continue
        columns[f"{col}_available"] = s.to_numpy()
        for lag in (1, 2, 3, 6, 12):
            columns[f"{col}_lag_{lag}"] = s.shift(lag).to_numpy()
        for period in (1, 3, 6, 12):
            columns[f"{col}_pct_change_{period}"] = s.pct_change(periods=period, fill_method=None).to_numpy()
            columns[f"{col}_diff_{period}"] = s.diff(periods=period).to_numpy()
        for window in (3, 6, 12):
            columns[f"{col}_rolling_mean_{window}"] = s.rolling(window, min_periods=window).mean().to_numpy()
            columns[f"{col}_rolling_std_{window}"] = s.rolling(window, min_periods=window).std().to_numpy()

    month = idx.month.to_numpy()
    columns["month_sin"] = np.sin(2 * np.pi * month / 12)
    columns["month_cos"] = np.cos(2 * np.pi * month / 12)
    columns["time_index_years"] = np.arange(len(idx), dtype=float) / 12
    columns["daily_pricing_regime_post_2017_06"] = (idx >= "2017-06-01").astype(int)
    return pd.DataFrame(columns, index=idx).replace([np.inf, -np.inf], np.nan)


def _ridge_pipeline(alpha: float = 10.0) -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                     ("scaler", RobustScaler()), ("model", Ridge(alpha=alpha))])


def _cross_fitted_demand_predictions(df, horizon, initial_train_months,
                                     demand_model_name="ridge", release_lags_months=None,
                                     target_release_lag_months=1) -> pd.Series:
    months = pd.DatetimeIndex(df.month)
    demand = pd.Series(pd.to_numeric(df.demand_tmt, errors="coerce").to_numpy(float), index=months)
    features = build_feature_frame(df, release_lags_months=release_lags_months)
    supervised = make_supervised(features, demand, horizon)
    predictions = pd.Series(np.nan, index=months, name="demand_forecast_oof", dtype=float)
    models = make_models()
    if demand_model_name not in models:
        raise ValueError(f"Unknown demand model {demand_model_name!r}")
    for pos, origin in enumerate(months):
        train = training_rows_available_by(supervised, origin, target_release_lag_months)
        if len(train) < initial_train_months:
            continue
        model = make_models()[demand_model_name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(train.drop(columns=["target", "target_month"]), train.target.astype(float))
            predictions.iloc[pos] = float(model.predict(features.iloc[[pos]])[0])
    return predictions


def evaluate_price_stage(df: pd.DataFrame, horizons=(1, 3, 6, 12),
                         initial_train_months=84, test_months=24,
                         demand_model_name="ridge", stage2_min_train_rows=48,
                         release_lags_months=None, demand_target_release_lag_months=1,
                         price_target_release_lag_months=0,
                         start_position: int | None = None,
                         end_position: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare price persistence and market models on rolling origins.

    All models share a common set of target months per horizon. Forecasts use
    the same month-end information set; B4 adds a cross-fitted demand estimate.
    """
    if price_target_release_lag_months < 0:
        raise ValueError("price_target_release_lag_months must be non-negative")
    months = pd.DatetimeIndex(pd.to_datetime(df.month))
    price = pd.Series(pd.to_numeric(df.retail_price_inr_litre, errors="coerce").to_numpy(float), index=months)
    features = build_price_features(df, release_lags_months=release_lags_months)
    logp = np.log(price.where(price > 0))
    start = max(0, len(df) - test_months) if start_position is None else int(start_position)
    end = len(df) if end_position is None else int(end_position)
    if not 0 <= start < end <= len(df):
        raise ValueError("Invalid price evaluation window")
    demand_available = "demand_tmt" in df and pd.to_numeric(df.demand_tmt, errors="coerce").notna().sum() >= initial_train_months
    rows = []
    for h in horizons:
        d_oof = (_cross_fitted_demand_predictions(df, h, initial_train_months, demand_model_name,
                  release_lags_months, demand_target_release_lag_months) if demand_available
                 else pd.Series(np.nan, index=months))
        target_change = logp.shift(-h) - logp
        target_month = pd.Series(months, index=months).shift(-h)
        supervised = features.copy()
        supervised["target"] = target_change
        supervised["target_month"] = target_month
        supervised["demand_forecast_oof"] = d_oof
        supervised = supervised.dropna(subset=["target", "target_month"])
        cols = list(features.columns)
        for target_pos in range(start, end):
            origin_pos = target_pos - h
            if origin_pos < 0:
                continue
            actual, current = price.iloc[target_pos], price.iloc[origin_pos]
            if not np.isfinite(actual) or not np.isfinite(current) or actual <= 0 or current <= 0:
                continue
            origin = months[origin_pos]
            cutoff = origin - pd.DateOffset(months=price_target_release_lag_months)
            train = supervised.loc[supervised.target_month <= cutoff]
            # Baseline B0 has no fitted-data threshold and must not be suppressed
            # just because a learned model cannot be trained at this origin.
            rows.append({"horizon": h, "origin_month": origin, "target_month": months[target_pos],
                         "model": "B0_no_change", "actual": float(actual), "prediction": float(current)})
            if len(train) < stage2_min_train_rows:
                continue
            # A robust local drift benchmark, based only on observations released by origin.
            latest = origin - pd.DateOffset(months=price_target_release_lag_months)
            hist = price.loc[price.index <= latest]
            diffs = hist.diff().dropna().tail(12)
            drift = float(diffs.median()) if len(diffs) else 0.0
            rows.append({"horizon": h, "origin_month": origin, "target_month": months[target_pos],
                         "model": "B1_robust_drift", "actual": float(actual),
                         "prediction": float(current + h * drift)})
            X = train[cols]
            y = train.target.astype(float)
            model = _ridge_pipeline()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X, y)
                delta = float(model.predict(features.iloc[[origin_pos]][cols])[0])
            pred = float(current * np.exp(np.clip(delta, -0.5, 0.5)))
            rows.append({"horizon": h, "origin_month": origin, "target_month": months[target_pos],
                         "model": "B2_market_only_ridge", "actual": float(actual), "prediction": pred})
            demand_now = d_oof.iloc[origin_pos]
            train4 = train.loc[train.demand_forecast_oof.notna()]
            if np.isfinite(demand_now) and len(train4) >= stage2_min_train_rows:
                cols4 = cols + ["demand_forecast_oof"]
                x4 = features.iloc[[origin_pos]][cols].copy()
                x4["demand_forecast_oof"] = float(demand_now)
                b4 = _ridge_pipeline()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    b4.fit(train4[cols4], train4.target.astype(float))
                    delta4 = float(b4.predict(x4)[0])
                rows.append({"horizon": h, "origin_month": origin, "target_month": months[target_pos],
                             "model": "B4_market_plus_demand", "actual": float(actual),
                             "prediction": float(current * np.exp(np.clip(delta4, -0.5, 0.5)))})
    forecasts = pd.DataFrame(rows)
    if forecasts.empty:
        raise ValueError("No price forecasts generated")
    metrics = []
    for (h, name), group in forecasts.groupby(["horizon", "model"]):
        first_origin = pd.to_datetime(group.origin_month).min()
        history = price.loc[price.index <= first_origin]
        scale = float(history.diff(12).abs().dropna().mean())
        metrics.append({"horizon": h, "model": name, **_metric_row(group.actual, group.prediction, scale)})
    return forecasts, pd.DataFrame(metrics).sort_values(["horizon", "mae"]).reset_index(drop=True)


def forecast_future_price(df, horizon: int, initial_train_rows=48,
                          release_lags_months=None, price_target_release_lag_months=0) -> dict:
    """Produce a future price forecast from the most recent complete month."""
    if type(horizon) is not int or horizon not in (1, 3, 6, 12):
        raise ValueError("horizon must be one of 1, 3, 6, or 12 months")
    if initial_train_rows < 1 or price_target_release_lag_months < 0:
        raise ValueError("Invalid training-row or release-lag setting")
    df = df.copy().reset_index(drop=True)
    price = pd.to_numeric(df.retail_price_inr_litre, errors="coerce")
    observed = np.flatnonzero(price.notna().to_numpy())
    if len(observed) == 0:
        raise ValueError("No observed Delhi petrol prices are available")
    df = df.iloc[:observed[-1] + 1].copy().reset_index(drop=True)
    months = pd.DatetimeIndex(pd.to_datetime(df.month))
    price = pd.Series(pd.to_numeric(df.retail_price_inr_litre, errors="coerce").to_numpy(float), index=months)
    pos, origin, current = len(df) - 1, months[-1], float(price.iloc[-1])
    if horizon == 1:
        pred, name, pairs = current, "B0_no_change", 0
        description = "No-change baseline using the latest observed complete monthly price."
    else:
        feats = build_price_features(df, release_lags_months)
        lp = np.log(price.where(price > 0))
        sup = feats.copy()
        sup["target"] = lp.shift(-horizon) - lp
        sup["target_month"] = pd.Series(months, index=months).shift(-horizon)
        sup = sup.dropna(subset=["target", "target_month"])
        cutoff = origin - pd.DateOffset(months=price_target_release_lag_months)
        train = sup.loc[sup.target_month <= cutoff]
        if len(train) < initial_train_rows:
            raise ValueError(f"Only {len(train)} training pairs available; need {initial_train_rows}")
        model = _ridge_pipeline()
        cols = list(feats.columns)
        model.fit(train[cols], train.target.astype(float))
        delta = float(model.predict(feats.iloc[[pos]][cols])[0])
        pred = float(current * np.exp(np.clip(delta, -0.5, 0.5)))
        name, pairs = "B2_market_only_ridge", int(len(train))
        description = "Horizon-specific Ridge model using available market and retail-price history."
    return {"fuel": "petrol", "location": "Delhi", "currency": "INR", "unit": "litre",
            "horizon_months": horizon, "last_observed_month": origin.strftime("%Y-%m"),
            "target_month": (origin + pd.DateOffset(months=horizon)).strftime("%Y-%m"),
            "current_price_inr_litre": current, "predicted_price_inr_litre": float(pred),
            "model": name, "model_description": description, "training_pairs": pairs}
