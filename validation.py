from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .features import build_feature_frame, make_supervised, training_rows_available_by
from .models import make_models
from .hybrid import hybrid_forecast_at_origin


def assess_backtest_readiness(
    target: pd.Series,
    horizons=(1, 3, 6, 12),
    test_months: int = 24,
    min_train_rows: int = 84,
    target_release_lag_months: int = 0,
    require_origin_target: bool = False,
) -> dict:
    """Check whether every requested horizon has sufficient chronological data."""
    if test_months < 1 or min_train_rows < 1:
        raise ValueError("test_months and min_train_rows must be positive")
    if target_release_lag_months < 0:
        raise ValueError("target_release_lag_months cannot be negative")
    y = pd.to_numeric(pd.Series(target), errors="coerce").reset_index(drop=True)
    n = len(y)
    test_start = max(0, n - test_months)
    test_observed = int(y.iloc[test_start:].notna().sum())
    train_counts: dict[int, int] = {}
    test_origin_observed: dict[int, int] = {}

    for h in horizons:
        if type(h) is not int or h < 1:
            raise ValueError("All horizons must be positive integers")
        last_train_target_pos = test_start - h - target_release_lag_months
        last_train_feature_pos = last_train_target_pos - h
        if last_train_feature_pos < 0:
            train_counts[h] = 0
        elif require_origin_target:
            valid_pairs = y.notna() & y.shift(-h).notna()
            train_counts[h] = int(valid_pairs.iloc[:last_train_feature_pos + 1].sum())
        else:
            train_counts[h] = int(y.iloc[h:last_train_target_pos + 1].notna().sum()) if last_train_target_pos >= h else 0

        if require_origin_target:
            origin_start = max(0, test_start - h)
            origin_stop = max(origin_start, n - h)
            test_origin_observed[h] = int(y.iloc[origin_start:origin_stop].notna().sum())

    enough = all(v >= min_train_rows for v in train_counts.values())
    complete = n >= test_months and test_observed == test_months
    if require_origin_target:
        complete = complete and all(v == test_months for v in test_origin_observed.values())
    return {
        "ready": bool(enough and complete),
        "test_start_position": test_start,
        "test_months_expected": int(test_months),
        "test_months_observed": test_observed,
        "train_rows_by_horizon": train_counts,
        "test_origin_observed_by_horizon": test_origin_observed,
        "min_train_rows": int(min_train_rows),
        "complete_holdout": bool(complete),
        "enough_history": bool(enough),
    }


def _seasonal_naive_value(series: pd.Series, target_pos: int) -> float:
    source_pos = target_pos - 12
    if source_pos < 0:
        return float("nan")
    value = series.iloc[source_pos]
    return float(value) if np.isfinite(value) else float("nan")


def _seasonal_drift_value(
    series: pd.Series,
    target_pos: int,
    latest_known_pos: int,
    lookback_months: int = 36,
) -> float:
    """Same-season anchor plus median YoY change using only known observations."""
    if latest_known_pos < 12:
        return float("nan")
    changes = series.diff(12).iloc[
        max(12, latest_known_pos - lookback_months + 1):latest_known_pos + 1
    ].dropna()
    if changes.empty:
        return float("nan")
    annual_drift = float(changes.median())
    source_pos = target_pos - 12
    annual_steps = 1
    while source_pos > latest_known_pos:
        source_pos -= 12
        annual_steps += 1
    if source_pos < 0 or not np.isfinite(series.iloc[source_pos]):
        return float("nan")
    return float(series.iloc[source_pos] + annual_steps * annual_drift)


def _metric_row(y_true, y_pred, mase_scale: float) -> dict:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    if len(yt) == 0:
        return {"n": 0, "mae": np.nan, "mse": np.nan, "rmse": np.nan,
                "mape_pct": np.nan, "smape_pct": np.nan, "wape_pct": np.nan,
                "bias": np.nan, "bias_pct": np.nan, "mase": np.nan, "r2": np.nan}
    ae = np.abs(yt - yp)
    mae = float(np.mean(ae))
    mse = float(np.mean((yt - yp) ** 2))
    total = float(np.sum(np.abs(yt)))
    mape_mask = np.abs(yt) > 1e-12
    smape_denom = np.abs(yt) + np.abs(yp)
    smape_mask = smape_denom > 1e-12
    bias_values = yp - yt
    return {
        "n": int(len(yt)), "mae": mae, "mse": mse, "rmse": float(np.sqrt(mse)),
        "mape_pct": float(np.mean(ae[mape_mask] / np.abs(yt[mape_mask])) * 100) if mape_mask.any() else np.nan,
        "smape_pct": float(np.mean(2 * ae[smape_mask] / smape_denom[smape_mask]) * 100) if smape_mask.any() else np.nan,
        "wape_pct": float(np.sum(ae) / total * 100) if total > 1e-12 else np.nan,
        "bias": float(np.mean(bias_values)),
        "bias_pct": float(np.sum(bias_values) / total * 100) if total > 1e-12 else np.nan,
        "mase": float(mae / mase_scale) if mase_scale > 0 and np.isfinite(mase_scale) else np.nan,
        "r2": float(r2_score(yt, yp)) if len(yt) >= 2 else np.nan,
    }


def _summarise_forecasts(forecasts: pd.DataFrame, target: pd.Series,
                         release_lag: int, group_cols=("horizon", "model")) -> pd.DataFrame:
    rows = []
    for keys, part in forecasts.groupby(list(group_cols), dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        first_origin = pd.to_datetime(part.origin_month).min()
        cutoff = first_origin - pd.DateOffset(months=release_lag)
        hist = target.loc[target.index <= cutoff]
        scale = float(hist.diff(12).abs().dropna().mean())
        row = dict(zip(group_cols, keys))
        row.update(_metric_row(part.actual, part.prediction, scale))
        rows.append(row)
    return pd.DataFrame(rows).sort_values([*group_cols, "mae"]).reset_index(drop=True)


def _build_drift_residual_supervised(
    features: pd.DataFrame,
    demand: pd.Series,
    horizon: int,
    target_release_lag_months: int,
) -> pd.DataFrame:
    """Construct targets as errors of the seasonal-drift forecast, not raw demand."""
    months = pd.DatetimeIndex(features.index)
    residual = np.full(len(demand), np.nan, dtype=float)
    target_month = pd.Series(months, index=months).shift(-horizon)
    for origin_pos in range(len(demand) - horizon):
        target_pos = origin_pos + horizon
        latest_known_pos = origin_pos - target_release_lag_months
        baseline = _seasonal_drift_value(demand, target_pos, latest_known_pos)
        actual = demand.iloc[target_pos]
        if np.isfinite(baseline) and np.isfinite(actual):
            residual[origin_pos] = float(actual - baseline)
    out = features.copy()
    out["target"] = residual
    out["target_month"] = target_month
    return out.dropna(subset=["target", "target_month"])


def _residual_oof_predictions(
    features: pd.DataFrame,
    supervised_residuals: pd.DataFrame,
    initial_train_months: int,
    target_release_lag_months: int,
    seed: int,
) -> pd.Series:
    """Expanding-origin predictions of residuals; each row is predicted before its label."""
    months = pd.DatetimeIndex(features.index)
    predictions = pd.Series(np.nan, index=months, dtype=float, name="residual_oof_prediction")
    for origin_pos, origin_month in enumerate(months):
        train = training_rows_available_by(supervised_residuals, origin_month, target_release_lag_months)
        if len(train) < initial_train_months:
            continue
        model = make_models(seed=seed)["ridge"]
        X_train = train.drop(columns=["target", "target_month"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, train["target"].astype(float))
            predictions.iloc[origin_pos] = float(model.predict(features.iloc[[origin_pos]])[0])
    return predictions


def _calibrate_nonnegative_shrinkage(predicted: np.ndarray, actual: np.ndarray,
                                     min_rows: int = 18) -> tuple[float, int]:
    """Fit one bounded slope on historical OOF errors; never use outer test labels."""
    p = np.asarray(predicted, dtype=float)
    a = np.asarray(actual, dtype=float)
    ok = np.isfinite(p) & np.isfinite(a)
    p, a = p[ok], a[ok]
    if len(p) < min_rows or float(np.dot(p, p)) < 1e-9:
        return 0.0, int(len(p))
    gamma = float(np.dot(p, a) / (np.dot(p, p) + 1e-9))
    return float(np.clip(gamma, 0.0, 1.0)), int(len(p))


def evaluate_direct_models(
    df: pd.DataFrame,
    horizons=(1, 3, 6, 12),
    initial_train_months: int = 84,
    test_months: int = 24,
    seed: int = 42,
    release_lags_months: dict[str, int] | None = None,
    target_release_lag_months: int = 1,
    start_position: int | None = None,
    end_position: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate standard models and a seasonal-drift residual learner chronologically."""
    if "demand_tmt" not in df:
        raise ValueError("Dataset missing demand_tmt")
    features = build_feature_frame(df, release_lags_months=release_lags_months)
    months = pd.DatetimeIndex(pd.to_datetime(df.month))
    demand = pd.Series(pd.to_numeric(df.demand_tmt, errors="coerce").to_numpy(float), index=months)
    start = max(0, len(df) - test_months) if start_position is None else int(start_position)
    end = len(df) if end_position is None else int(end_position)
    if not (0 <= start < end <= len(df)):
        raise ValueError("Invalid evaluation window")

    rows: list[dict] = []
    model_names = list(make_models(seed=seed).keys())
    for h in horizons:
        supervised = make_supervised(features, demand, h)
        residual_supervised = _build_drift_residual_supervised(features, demand, h, target_release_lag_months)
        residual_oof = _residual_oof_predictions(
            features, residual_supervised, initial_train_months,
            target_release_lag_months, seed,
        )

        for target_pos in range(start, end):
            origin_pos = target_pos - h
            if origin_pos < 0 or not np.isfinite(demand.iloc[target_pos]):
                continue
            origin = months[origin_pos]
            target_month = months[target_pos]
            actual = float(demand.iloc[target_pos])
            latest_known_pos = origin_pos - target_release_lag_months
            known_value = demand.iloc[latest_known_pos] if latest_known_pos >= 0 else np.nan
            if np.isfinite(known_value):
                rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                             "model": "naive", "actual": actual, "prediction": float(known_value)})

            seasonal = _seasonal_naive_value(demand, target_pos)
            if target_pos - 12 <= latest_known_pos and np.isfinite(seasonal):
                rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                             "model": "seasonal_naive", "actual": actual, "prediction": seasonal})

            drift = _seasonal_drift_value(demand, target_pos, latest_known_pos)
            if np.isfinite(drift):
                rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                             "model": "seasonal_drift_36m", "actual": actual, "prediction": drift,
                             "baseline_prediction": drift, "shrinkage_gamma": np.nan, "calibration_n": 0})

            # Absolute-level ML models are retained as challengers, not assumed champions.
            train = training_rows_available_by(supervised, origin, target_release_lag_months)
            if len(train) >= initial_train_months:
                X_train = train.drop(columns=["target", "target_month"])
                y_train = train["target"].astype(float)
                X_now = features.iloc[[origin_pos]]
                for name in model_names:
                    model = make_models(seed=seed)[name]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model.fit(X_train, y_train)
                        pred = float(model.predict(X_now)[0])
                    rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                                 "model": name, "actual": actual, "prediction": pred})

            # New challenger: Ridge learns only the correction to seasonal drift.
            residual_train = training_rows_available_by(residual_supervised, origin, target_release_lag_months)
            if len(residual_train) >= initial_train_months and np.isfinite(drift):
                residual_model = make_models(seed=seed)["ridge"]
                Xr = residual_train.drop(columns=["target", "target_month"])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    residual_model.fit(Xr, residual_train["target"].astype(float))
                    residual_prediction = float(residual_model.predict(features.iloc[[origin_pos]])[0])

                cutoff = origin - pd.DateOffset(months=target_release_lag_months)
                calibration_rows = residual_supervised.loc[residual_supervised.target_month <= cutoff]
                calibration_predictions = residual_oof.reindex(calibration_rows.index).to_numpy(float)
                gamma, calibration_n = _calibrate_nonnegative_shrinkage(
                    calibration_predictions, calibration_rows.target.to_numpy(float), min_rows=18
                )
                prediction = float(drift + gamma * residual_prediction)
                rows.append({
                    "horizon": h, "origin_month": origin, "target_month": target_month,
                    "model": "seasonal_drift_ridge_residual", "actual": actual,
                    "prediction": prediction, "baseline_prediction": float(drift),
                    "residual_prediction": residual_prediction,
                    "shrinkage_gamma": gamma, "calibration_n": calibration_n,
                })

    forecasts = pd.DataFrame(rows)
    if forecasts.empty:
        raise ValueError("No demand forecasts generated")
    metrics = _summarise_forecasts(forecasts, demand, target_release_lag_months)
    return forecasts, metrics


def evaluate_hybrid(df: pd.DataFrame, horizons=(1, 3, 6, 12), initial_train_months=84,
                    test_months=24, density_kg_per_litre=0.745,
                    release_lags_months=None, target_release_lag_months=1):
    """Evaluate the fleet-intensity model only when a verified fleet history exists."""
    if "petrol_fleet_vehicles" not in df.columns:
        raise ValueError("Hybrid model requires verified petrol_fleet_vehicles.")
    overlap = df[["demand_tmt", "petrol_fleet_vehicles"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(overlap) < initial_train_months + max(horizons):
        raise ValueError("Insufficient overlapping observed demand and active petrol-fleet data.")
    features = build_feature_frame(df, release_lags_months=release_lags_months)
    months = pd.DatetimeIndex(df.month)
    test_start = max(0, len(df) - test_months)
    rows = []
    for h in horizons:
        for target_pos in range(test_start, len(df)):
            origin_pos = target_pos - h
            if origin_pos < 0 or not np.isfinite(df.loc[target_pos, "demand_tmt"]):
                continue
            origin, target_month = months[origin_pos], months[target_pos]
            try:
                pred = hybrid_forecast_at_origin(df, features, origin_pos, h, density_kg_per_litre,
                                                 target_release_lag_months=target_release_lag_months)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                             "model": "hybrid_ridge_intensity", "actual": float(df.loc[target_pos, "demand_tmt"]),
                             "prediction": np.nan, "error": str(exc)})
            else:
                rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                             "model": "hybrid_ridge_intensity", "actual": float(df.loc[target_pos, "demand_tmt"]),
                             "prediction": float(pred), "error": ""})
    forecasts = pd.DataFrame(rows)
    valid = forecasts.dropna(subset=["prediction"]) if not forecasts.empty else forecasts
    metrics = _summarise_forecasts(valid, pd.Series(df.demand_tmt.to_numpy(float), index=months),
                                   target_release_lag_months) if not valid.empty else pd.DataFrame()
    return forecasts, metrics


def evaluate_development_windows(df: pd.DataFrame, horizons=(1, 3, 6, 12),
                                 initial_train_months=84, release_lags_months=None,
                                 target_release_lag_months=1, start_position=None,
                                 end_position=None):
    """Evaluate a pre-holdout model-development span; this is not final validation."""
    n = len(df)
    start = initial_train_months if start_position is None else int(start_position)
    end = n - 24 if end_position is None else int(end_position)
    if end <= start:
        raise ValueError("Development window is empty")
    forecasts, metrics = evaluate_direct_models(
        df, horizons=horizons, initial_train_months=initial_train_months,
        test_months=max(1, end - start), release_lags_months=release_lags_months,
        target_release_lag_months=target_release_lag_months,
        start_position=start, end_position=end,
    )
    forecasts["window"] = "development_pre_holdout"
    metrics["window"] = "development_pre_holdout"
    return forecasts, metrics
