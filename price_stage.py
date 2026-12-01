from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge

from .features import build_feature_frame
from .validation import _metric_row, _seasonal_drift_value, _calibrate_nonnegative_shrinkage

PRICE_MARKET_SERIES = [
    "crude_usd_bbl", "crude_inr_bbl", "usd_inr", "petrol_fob_usd_bbl",
    "central_excise_inr_litre", "delhi_vat_rate_pct", "tax_inr_litre",
]


def build_price_features(df: pd.DataFrame, release_lags_months: dict[str, int] | None = None) -> pd.DataFrame:
    """Create a compact, causal price feature set to limit overfit on 187 rows.

    The target is a future log-price change. The model intentionally avoids a
    large grid of redundant lags/rolling statistics and does not treat crude as
    a substitute for refined petrol FOB or a complete retail-price build-up.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(df["month"]), name="month")
    price = pd.to_numeric(df["retail_price_inr_litre"], errors="coerce")
    cols: dict[str, np.ndarray] = {
        "price_level": price.to_numpy(float),
        "price_change_1m": price.diff(1).to_numpy(float),
        "price_change_3m": price.diff(3).to_numpy(float),
        "price_change_6m": price.diff(6).to_numpy(float),
        "price_change_12m": price.diff(12).to_numpy(float),
        "price_return_1m": price.pct_change(1, fill_method=None).to_numpy(float),
        "price_return_3m": price.pct_change(3, fill_method=None).to_numpy(float),
        "price_return_6m": price.pct_change(6, fill_method=None).to_numpy(float),
        "price_return_12m": price.pct_change(12, fill_method=None).to_numpy(float),
        "price_volatility_6m": price.rolling(6, min_periods=6).std().to_numpy(float),
        "price_volatility_12m": price.rolling(12, min_periods=12).std().to_numpy(float),
    }

    default_lags = {
        "crude_usd_bbl": 1, "crude_inr_bbl": 1, "usd_inr": 1,
        "petrol_fob_usd_bbl": 1, "central_excise_inr_litre": 0,
        "delhi_vat_rate_pct": 0, "tax_inr_litre": 0,
    }
    if release_lags_months:
        for key, value in release_lags_months.items():
            if int(value) < 0:
                raise ValueError(f"Release lag for {key} cannot be negative")
            default_lags[key] = int(value)

    for col in PRICE_MARKET_SERIES:
        if col not in df:
            continue
        raw = pd.to_numeric(df[col], errors="coerce")
        if not raw.notna().any():
            continue
        known = raw.shift(default_lags.get(col, 0))
        cols[f"{col}_available"] = known.to_numpy(float)
        cols[f"{col}_change_1m"] = known.diff(1).to_numpy(float)
        cols[f"{col}_change_3m"] = known.diff(3).to_numpy(float)
        cols[f"{col}_change_6m"] = known.diff(6).to_numpy(float)
        cols[f"{col}_change_12m"] = known.diff(12).to_numpy(float)

    month = idx.month.to_numpy()
    cols["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    cols["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    cols["post_daily_pricing_regime"] = (idx >= "2017-06-01").astype(int)

    out = pd.DataFrame(cols, index=idx).replace([np.inf, -np.inf], np.nan)
    return out.loc[:, out.notna().any(axis=0)]


def _ridge_pipeline(alpha: float = 30.0) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scaler", RobustScaler()),
        ("model", Ridge(alpha=alpha)),
    ])


def _price_supervised(features: pd.DataFrame, log_price: pd.Series, horizon: int) -> pd.DataFrame:
    out = features.copy()
    out["target"] = log_price.shift(-horizon) - log_price
    out["target_month"] = pd.Series(features.index, index=features.index).shift(-horizon)
    return out.dropna(subset=["target", "target_month"])


def _price_oof_predictions(features: pd.DataFrame, supervised: pd.DataFrame,
                           min_train_rows: int, release_lag: int) -> pd.Series:
    """Historical rolling-origin predictions used only to calibrate shrinkage."""
    months = pd.DatetimeIndex(features.index)
    output = pd.Series(np.nan, index=months, dtype=float, name="price_delta_oof")
    cols = list(features.columns)
    for pos, origin in enumerate(months):
        cutoff = origin - pd.DateOffset(months=release_lag)
        train = supervised.loc[supervised.target_month <= cutoff]
        if len(train) < min_train_rows:
            continue
        model = _ridge_pipeline()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(train[cols], train.target.astype(float))
            output.iloc[pos] = float(model.predict(features.iloc[[pos]][cols])[0])
    return output


def _robust_price_drift(history: pd.Series, lookback: int = 18) -> float:
    """Median pairwise monthly slope; flat regulated-price periods correctly yield 0."""
    values = pd.to_numeric(history, errors="coerce").dropna().tail(lookback).to_numpy(float)
    if len(values) < 3:
        return 0.0
    slopes = []
    for i in range(len(values) - 1):
        for j in range(i + 1, len(values)):
            slopes.append((values[j] - values[i]) / (j - i))
    return float(np.median(slopes)) if slopes else 0.0


def _seasonal_demand_oof(df: pd.DataFrame, horizon: int,
                         release_lag: int) -> pd.Series:
    """Cross-fitted seasonal-drift demand forecasts for the price model."""
    months = pd.DatetimeIndex(pd.to_datetime(df.month))
    demand = pd.Series(pd.to_numeric(df.demand_tmt, errors="coerce").to_numpy(float), index=months)
    forecasts = pd.Series(np.nan, index=months, dtype=float, name="demand_forecast_oof")
    for origin_pos in range(len(df) - horizon):
        target_pos = origin_pos + horizon
        known_pos = origin_pos - release_lag
        forecasts.iloc[origin_pos] = _seasonal_drift_value(demand, target_pos, known_pos)
    return forecasts


def evaluate_price_stage(
    df: pd.DataFrame,
    horizons=(1, 3, 6, 12),
    initial_train_months=84,
    test_months=24,
    demand_model_name="seasonal_drift_36m",
    stage2_min_train_rows=48,
    release_lags_months=None,
    demand_target_release_lag_months=1,
    price_target_release_lag_months=0,
    start_position: int | None = None,
    end_position: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare persistence, robust drift, raw Ridge and OOF-calibrated Ridge."""
    if price_target_release_lag_months < 0:
        raise ValueError("price_target_release_lag_months must be non-negative")
    months = pd.DatetimeIndex(pd.to_datetime(df.month))
    price = pd.Series(pd.to_numeric(df.retail_price_inr_litre, errors="coerce").to_numpy(float), index=months)
    if (price.dropna() <= 0).any():
        raise ValueError("Retail price must be positive when observed")
    features = build_price_features(df, release_lags_months=release_lags_months)
    log_price = np.log(price.where(price > 0))
    start = max(0, len(df) - test_months) if start_position is None else int(start_position)
    end = len(df) if end_position is None else int(end_position)
    if not 0 <= start < end <= len(df):
        raise ValueError("Invalid price evaluation window")

    rows: list[dict] = []
    demand = pd.Series(pd.to_numeric(df.demand_tmt, errors="coerce").to_numpy(float), index=months) if "demand_tmt" in df else None
    for h in horizons:
        supervised = _price_supervised(features, log_price, h)
        oof = _price_oof_predictions(features, supervised, stage2_min_train_rows,
                                     price_target_release_lag_months)
        d_oof = _seasonal_demand_oof(df, h, demand_target_release_lag_months) if demand is not None else pd.Series(np.nan, index=months)
        supervised4 = supervised.copy()
        supervised4["demand_forecast_oof"] = d_oof
        cols = list(features.columns)

        for target_pos in range(start, end):
            origin_pos = target_pos - h
            if origin_pos < 0:
                continue
            actual = price.iloc[target_pos]
            current = price.iloc[origin_pos]
            if not np.isfinite(actual) or not np.isfinite(current) or actual <= 0 or current <= 0:
                continue
            origin = months[origin_pos]
            target_month = months[target_pos]
            cutoff = origin - pd.DateOffset(months=price_target_release_lag_months)
            train = supervised.loc[supervised.target_month <= cutoff]

            rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                         "model": "B0_no_change", "actual": float(actual), "prediction": float(current),
                         "drift_monthly": 0.0, "shrinkage_gamma": np.nan, "calibration_n": 0})

            history = price.loc[price.index <= cutoff]
            drift = _robust_price_drift(history)
            rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                         "model": "B1_robust_pairwise_drift", "actual": float(actual),
                         "prediction": float(current + h * drift), "drift_monthly": drift,
                         "shrinkage_gamma": np.nan, "calibration_n": 0})

            if len(train) < stage2_min_train_rows:
                continue
            model = _ridge_pipeline()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(train[cols], train.target.astype(float))
                raw_delta = float(model.predict(features.iloc[[origin_pos]][cols])[0])

            calibration_rows = supervised.loc[supervised.target_month <= cutoff]
            calibration_pred = oof.reindex(calibration_rows.index).to_numpy(float)
            gamma, calibration_n = _calibrate_nonnegative_shrinkage(
                calibration_pred, calibration_rows.target.to_numpy(float), min_rows=18
            )
            raw_price = float(current * np.exp(np.clip(raw_delta, -0.5, 0.5)))
            calibrated_price = float(current * np.exp(np.clip(gamma * raw_delta, -0.5, 0.5)))
            rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                         "model": "B2_ridge_raw_diagnostic", "actual": float(actual), "prediction": raw_price,
                         "raw_log_change": raw_delta, "shrinkage_gamma": 1.0, "calibration_n": calibration_n})
            rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                         "model": "B2_ridge_oof_calibrated", "actual": float(actual), "prediction": calibrated_price,
                         "raw_log_change": raw_delta, "shrinkage_gamma": gamma, "calibration_n": calibration_n})

            # B4 uses a cross-fitted seasonal-drift demand estimate, not an
            # absolute-level Ridge demand forecast that is weak on this sample.
            now_demand = d_oof.iloc[origin_pos]
            train4 = supervised4.loc[(supervised4.target_month <= cutoff) & supervised4.demand_forecast_oof.notna()]
            if np.isfinite(now_demand) and len(train4) >= stage2_min_train_rows:
                cols4 = cols + ["demand_forecast_oof"]
                x4 = features.iloc[[origin_pos]][cols].copy()
                x4["demand_forecast_oof"] = float(now_demand)
                b4 = _ridge_pipeline()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    b4.fit(train4[cols4], train4.target.astype(float))
                    delta4 = float(b4.predict(x4)[0])
                pred4 = float(current * np.exp(np.clip(delta4, -0.5, 0.5)))
                rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                             "model": "B4_market_plus_seasonal_demand_raw", "actual": float(actual),
                             "prediction": pred4, "raw_log_change": delta4,
                             "shrinkage_gamma": 1.0, "calibration_n": 0})

    forecasts = pd.DataFrame(rows)
    if forecasts.empty:
        raise ValueError("No price forecasts generated")
    metrics = []
    for (h, name), part in forecasts.groupby(["horizon", "model"]):
        first_origin = pd.to_datetime(part.origin_month).min()
        history = price.loc[price.index <= first_origin]
        scale = float(history.diff(12).abs().dropna().mean())
        metrics.append({"horizon": h, "model": name, **_metric_row(part.actual, part.prediction, scale)})
    return forecasts, pd.DataFrame(metrics).sort_values(["horizon", "mae"]).reset_index(drop=True)


def forecast_future_price(df: pd.DataFrame, horizon: int, initial_train_rows=48,
                          release_lags_months=None, price_target_release_lag_months=0) -> dict:
    """Use no-change for 1M and OOF-calibrated Ridge for longer horizons."""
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
    origin, current = months[-1], float(price.iloc[-1])
    if horizon == 1:
        return {"fuel": "petrol", "location": "Delhi", "currency": "INR", "unit": "litre",
                "horizon_months": 1, "last_observed_month": origin.strftime("%Y-%m"),
                "target_month": (origin + pd.DateOffset(months=1)).strftime("%Y-%m"),
                "current_price_inr_litre": current, "predicted_price_inr_litre": current,
                "model": "B0_no_change", "model_description": "Persistence baseline; one-month price changes are difficult to anticipate without policy/OMC announcements.",
                "training_pairs": 0, "shrinkage_gamma": 0.0, "calibration_n": 0}

    features = build_price_features(df, release_lags_months=release_lags_months)
    log_price = np.log(price.where(price > 0))
    supervised = _price_supervised(features, log_price, horizon)
    cutoff = origin - pd.DateOffset(months=price_target_release_lag_months)
    train = supervised.loc[supervised.target_month <= cutoff]
    if len(train) < initial_train_rows:
        raise ValueError(f"Only {len(train)} training pairs available; need {initial_train_rows}")
    cols = list(features.columns)
    model = _ridge_pipeline()
    model.fit(train[cols], train.target.astype(float))
    raw_delta = float(model.predict(features.iloc[[-1]][cols])[0])

    oof = _price_oof_predictions(features, supervised, initial_train_rows, price_target_release_lag_months)
    calibration_rows = supervised.loc[supervised.target_month <= cutoff]
    gamma, calibration_n = _calibrate_nonnegative_shrinkage(
        oof.reindex(calibration_rows.index).to_numpy(float),
        calibration_rows.target.to_numpy(float), min_rows=18,
    )
    prediction = float(current * np.exp(np.clip(gamma * raw_delta, -0.5, 0.5)))
    return {"fuel": "petrol", "location": "Delhi", "currency": "INR", "unit": "litre",
            "horizon_months": horizon, "last_observed_month": origin.strftime("%Y-%m"),
            "target_month": (origin + pd.DateOffset(months=horizon)).strftime("%Y-%m"),
            "current_price_inr_litre": current, "predicted_price_inr_litre": prediction,
            "raw_ridge_price_inr_litre": float(current * np.exp(np.clip(raw_delta, -0.5, 0.5))),
            "model": "B2_ridge_oof_calibrated", "model_description": "Ridge log-change forecast shrunk by a slope calibrated on historical rolling-origin predictions; can collapse to no-change when historical evidence does not justify movement.",
            "training_pairs": int(len(train)), "shrinkage_gamma": gamma, "calibration_n": calibration_n}
