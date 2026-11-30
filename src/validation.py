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
    """Check chronological train and holdout coverage before fitting models.

    For direct forecasts, each supervised row needs its future target label.
    For price-change models, ``require_origin_target=True`` also requires the
    price at the feature origin because the target is a log change from origin
    to future month. The final holdout is a fixed calendar window, not the last
    N non-missing observations.
    """
    if test_months < 1 or min_train_rows < 1:
        raise ValueError("test_months and min_train_rows must be positive")
    if target_release_lag_months < 0:
        raise ValueError("target_release_lag_months cannot be negative")
    y = pd.to_numeric(pd.Series(target), errors="coerce").reset_index(drop=True)
    n = len(y)
    test_start = max(0, n - test_months)
    test_window = y.iloc[test_start:]
    test_observed = int(test_window.notna().sum())
    train_counts: dict[int, int] = {}
    test_origin_observed: dict[int, int] = {}

    for horizon in horizons:
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("All horizons must be positive integers")
        # First scored target is at position test_start. Its forecast origin is
        # test_start-horizon; training labels must be published by that origin.
        last_train_target_pos = test_start - horizon - target_release_lag_months
        last_train_feature_pos = last_train_target_pos - horizon
        if last_train_feature_pos < 0:
            train_counts[horizon] = 0
        elif require_origin_target:
            valid_pairs = y.notna() & y.shift(-horizon).notna()
            train_counts[horizon] = int(valid_pairs.iloc[: last_train_feature_pos + 1].sum())
        else:
            first_label_pos = horizon
            if last_train_target_pos < first_label_pos:
                train_counts[horizon] = 0
            else:
                train_counts[horizon] = int(
                    y.iloc[first_label_pos : last_train_target_pos + 1].notna().sum()
                )

        if require_origin_target:
            origin_start = max(0, test_start - horizon)
            origin_stop = max(origin_start, n - horizon)
            test_origin_observed[horizon] = int(y.iloc[origin_start:origin_stop].notna().sum())

    enough_history = all(count >= min_train_rows for count in train_counts.values())
    complete_holdout = n >= test_months and test_observed == test_months
    if require_origin_target:
        complete_holdout = complete_holdout and all(
            count == test_months for count in test_origin_observed.values()
        )
    return {
        "ready": bool(enough_history and complete_holdout),
        "test_start_position": test_start,
        "test_months_expected": int(test_months),
        "test_months_observed": test_observed,
        "train_rows_by_horizon": train_counts,
        "test_origin_observed_by_horizon": test_origin_observed,
        "min_train_rows": int(min_train_rows),
        "complete_holdout": bool(complete_holdout),
        "enough_history": bool(enough_history),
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
    """Forecast from a known seasonal value plus robust recent annual drift."""
    if latest_known_pos < 12:
        return float("nan")

    changes = series.diff(12).iloc[
        max(12, latest_known_pos - lookback_months + 1) : latest_known_pos + 1
    ].dropna()
    if changes.empty:
        return float("nan")
    annual_drift = float(changes.median())
    if not np.isfinite(annual_drift):
        return float("nan")

    source_pos = target_pos - 12
    annual_steps = 1
    while source_pos > latest_known_pos:
        source_pos -= 12
        annual_steps += 1
    if source_pos < 0:
        return float("nan")

    seasonal_value = series.iloc[source_pos]
    if not np.isfinite(seasonal_value):
        return float("nan")
    return float(seasonal_value + annual_steps * annual_drift)


def _metric_row(y_true, y_pred, mase_scale: float) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[valid], y_pred[valid]
    if len(y_true) == 0:
        return {"n": 0, "mae": np.nan, "mse": np.nan, "rmse": np.nan, "mape_pct": np.nan, "smape_pct": np.nan, "wape_pct": np.nan, "bias": np.nan, "bias_pct": np.nan, "mase": np.nan, "r2": np.nan}
    mae = mean_absolute_error(y_true, y_pred)
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    abs_error = np.abs(y_true - y_pred)
    nonzero = np.abs(y_true) > 1e-12
    mape = float(np.mean(abs_error[nonzero] / np.abs(y_true[nonzero])) * 100) if nonzero.any() else np.nan
    denom_smape = np.abs(y_true) + np.abs(y_pred)
    smape_mask = denom_smape > 1e-12
    smape = float(np.mean(2.0 * abs_error[smape_mask] / denom_smape[smape_mask]) * 100) if smape_mask.any() else np.nan
    total_actual = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(abs_error) / total_actual * 100) if total_actual > 1e-12 else np.nan
    bias = float(np.mean(y_pred - y_true))
    bias_pct = float(np.sum(y_pred - y_true) / total_actual * 100) if total_actual > 1e-12 else np.nan
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan
    mase = float(mae / mase_scale) if mase_scale > 0 and np.isfinite(mase_scale) else np.nan
    return {
        "n": int(len(y_true)), "mae": float(mae), "mse": mse, "rmse": rmse,
        "mape_pct": mape, "smape_pct": smape, "wape_pct": wape,
        "bias": bias, "bias_pct": bias_pct, "mase": mase, "r2": r2,
    }


def evaluate_direct_models(
    df: pd.DataFrame,
    horizons=(1, 3, 6, 12),
    initial_train_months: int = 84,
    test_months: int = 24,
    seed: int = 42,
    release_lags_months: dict[str, int] | None = None,
    target_release_lag_months: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window evaluation with only labels released by each origin."""
    features = build_feature_frame(df, release_lags_months=release_lags_months)
    months = pd.DatetimeIndex(df["month"])
    demand = pd.Series(pd.to_numeric(df["demand_tmt"], errors="coerce").to_numpy(dtype=float), index=months)
    test_start_pos = max(0, len(df) - test_months)
    test_start_month = months[test_start_pos]
    all_forecasts = []

    for horizon in horizons:
        supervised = make_supervised(features, demand, horizon)
        for target_pos in range(test_start_pos, len(df)):
            origin_pos = target_pos - horizon
            if origin_pos < 0:
                continue
            origin_month = months[origin_pos]
            target_month = months[target_pos]
            if target_month < test_start_month:
                continue
            actual_value = demand.iloc[target_pos]
            if not np.isfinite(actual_value):
                continue

            train = training_rows_available_by(supervised, origin_month, target_release_lag_months)
            if len(train) < initial_train_months:
                continue
            X_train = train.drop(columns=["target", "target_month"])
            y_train = train["target"].astype(float)
            X_now = features.iloc[[origin_pos]]
            actual = float(actual_value)

            latest_known_pos = origin_pos - target_release_lag_months
            origin_value = demand.iloc[latest_known_pos] if latest_known_pos >= 0 else np.nan
            if np.isfinite(origin_value):
                all_forecasts.append({
                    "horizon": horizon, "origin_month": origin_month,
                    "target_month": target_month, "model": "naive",
                    "actual": actual, "prediction": float(origin_value),
                })
            seasonal_source_pos = target_pos - 12
            sn = (
                _seasonal_naive_value(demand, target_pos)
                if seasonal_source_pos <= latest_known_pos
                else float("nan")
            )
            if np.isfinite(sn):
                all_forecasts.append({
                    "horizon": horizon, "origin_month": origin_month,
                    "target_month": target_month, "model": "seasonal_naive",
                    "actual": actual, "prediction": sn,
                })
            seasonal_drift = _seasonal_drift_value(
                demand, target_pos, latest_known_pos
            )
            if np.isfinite(seasonal_drift):
                all_forecasts.append({
                    "horizon": horizon, "origin_month": origin_month,
                    "target_month": target_month, "model": "seasonal_drift_36m",
                    "actual": actual, "prediction": seasonal_drift,
                })

            for name, model in make_models(seed=seed).items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_train, y_train)
                    pred = float(model.predict(X_now)[0])
                all_forecasts.append({
                    "horizon": horizon, "origin_month": origin_month,
                    "target_month": target_month, "model": name,
                    "actual": actual, "prediction": pred,
                })

    forecasts = pd.DataFrame(all_forecasts)
    if forecasts.empty:
        raise ValueError("No demand forecasts generated. Check observed demand coverage and training-window settings.")

    metric_rows = []
    for horizon, group in forecasts.groupby("horizon"):
        for model, part in group.groupby("model"):
            first_origin = part["origin_month"].min()
            history_cutoff = first_origin - pd.DateOffset(months=target_release_lag_months)
            history = demand.loc[demand.index <= history_cutoff]
            seasonal_diff = (history - history.shift(12)).abs().dropna()
            scale = float(seasonal_diff.mean()) if len(seasonal_diff) else np.nan
            metrics = _metric_row(part["actual"], part["prediction"], scale)
            metric_rows.append({"horizon": horizon, "model": model, **metrics})
    metrics = pd.DataFrame(metric_rows).sort_values(["horizon", "mae"]).reset_index(drop=True)
    return forecasts, metrics


def evaluate_hybrid(
    df: pd.DataFrame,
    horizons=(1, 3, 6, 12),
    initial_train_months: int = 84,
    test_months: int = 24,
    density_kg_per_litre: float = 0.745,
    release_lags_months: dict[str, int] | None = None,
    target_release_lag_months: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate fleet x intensity only when actual active-fleet history exists."""
    if "petrol_fleet_vehicles" not in df.columns:
        raise ValueError("Hybrid model requires verified petrol_fleet_vehicles.")
    overlap = df[["demand_tmt", "petrol_fleet_vehicles"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(overlap) < initial_train_months + max(horizons):
        raise ValueError("Insufficient overlapping observed demand and active petrol-fleet data.")

    features = build_feature_frame(df, release_lags_months=release_lags_months)
    months = pd.DatetimeIndex(df["month"])
    test_start_pos = max(0, len(df) - test_months)
    rows = []

    for horizon in horizons:
        for target_pos in range(test_start_pos, len(df)):
            origin_pos = target_pos - horizon
            if origin_pos < 0:
                continue
            origin_month, target_month = months[origin_pos], months[target_pos]
            actual_value = pd.to_numeric(pd.Series([df.loc[target_pos, "demand_tmt"]]), errors="coerce").iloc[0]
            if not np.isfinite(actual_value):
                continue
            if origin_pos + 1 < initial_train_months + horizon:
                continue
            try:
                prediction = hybrid_forecast_at_origin(
                    df=df, features=features, origin_pos=origin_pos, horizon=horizon,
                    density_kg_per_litre=density_kg_per_litre,
                    target_release_lag_months=target_release_lag_months,
                )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                rows.append({
                    "horizon": horizon, "origin_month": origin_month, "target_month": target_month,
                    "model": "hybrid_ridge_intensity", "actual": float(actual_value),
                    "prediction": np.nan, "error": str(exc),
                })
                continue
            rows.append({
                "horizon": horizon, "origin_month": origin_month, "target_month": target_month,
                "model": "hybrid_ridge_intensity", "actual": float(actual_value),
                "prediction": prediction, "error": "",
            })

    forecasts = pd.DataFrame(rows)
    valid = forecasts.dropna(subset=["prediction"]) if not forecasts.empty else forecasts
    metric_rows = []
    if not valid.empty:
        for horizon, part in valid.groupby("horizon"):
            history_cutoff = part["origin_month"].min() - pd.DateOffset(months=target_release_lag_months)
            history = df.loc[df["month"] <= history_cutoff, "demand_tmt"].astype(float)
            scale = float((history - history.shift(12)).abs().dropna().mean())
            metrics = _metric_row(part["actual"], part["prediction"], scale)
            metric_rows.append({"horizon": horizon, "model": "hybrid_ridge_intensity", **metrics})
    return forecasts, pd.DataFrame(metric_rows)
