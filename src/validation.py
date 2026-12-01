from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .features import build_feature_frame, make_supervised, training_rows_available_by
from .models import make_models
from .hybrid import hybrid_forecast_at_origin


def assess_backtest_readiness(target, horizons=(1, 3, 6, 12), test_months=24,
                              min_train_rows=84, target_release_lag_months=0,
                              require_origin_target=False) -> dict:
    if test_months < 1 or min_train_rows < 1:
        raise ValueError("test_months and min_train_rows must be positive")
    if target_release_lag_months < 0:
        raise ValueError("target_release_lag_months cannot be negative")
    y = pd.to_numeric(pd.Series(target), errors="coerce").reset_index(drop=True)
    n = len(y)
    test_start = max(0, n - test_months)
    test_observed = int(y.iloc[test_start:].notna().sum())
    train_counts, test_origin_observed = {}, {}
    for h in horizons:
        if type(h) is not int or h < 1:
            raise ValueError("All horizons must be positive integers")
        last_train_feature_pos = test_start - h - target_release_lag_months - h
        if last_train_feature_pos < 0:
            train_counts[h] = 0
        elif require_origin_target:
            pairs = y.notna() & y.shift(-h).notna()
            train_counts[h] = int(pairs.iloc[:last_train_feature_pos + 1].sum())
        else:
            end = test_start - h - target_release_lag_months
            train_counts[h] = int(y.iloc[h:end + 1].notna().sum()) if end >= h else 0
        if require_origin_target:
            a = max(0, test_start - h)
            b = max(a, n - h)
            test_origin_observed[h] = int(y.iloc[a:b].notna().sum())
    enough = all(v >= min_train_rows for v in train_counts.values())
    complete = n >= test_months and test_observed == test_months
    if require_origin_target:
        complete = complete and all(v == test_months for v in test_origin_observed.values())
    return {"ready": bool(enough and complete), "test_start_position": test_start,
            "test_months_expected": int(test_months), "test_months_observed": test_observed,
            "train_rows_by_horizon": train_counts,
            "test_origin_observed_by_horizon": test_origin_observed,
            "min_train_rows": int(min_train_rows), "complete_holdout": bool(complete),
            "enough_history": bool(enough)}


def _seasonal_naive_value(series: pd.Series, target_pos: int) -> float:
    p = target_pos - 12
    if p < 0:
        return float("nan")
    v = series.iloc[p]
    return float(v) if np.isfinite(v) else float("nan")


def _seasonal_drift_value(series: pd.Series, target_pos: int, latest_known_pos: int,
                          lookback_months: int = 36) -> float:
    if latest_known_pos < 12:
        return float("nan")
    changes = series.diff(12).iloc[max(12, latest_known_pos - lookback_months + 1):latest_known_pos + 1].dropna()
    if changes.empty:
        return float("nan")
    drift = float(changes.median())
    source_pos, steps = target_pos - 12, 1
    while source_pos > latest_known_pos:
        source_pos -= 12
        steps += 1
    if source_pos < 0 or not np.isfinite(series.iloc[source_pos]):
        return float("nan")
    return float(series.iloc[source_pos] + steps * drift)


def _metric_row(y_true, y_pred, mase_scale: float) -> dict:
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[ok], yp[ok]
    if len(yt) == 0:
        return {"n": 0, **{k: np.nan for k in ("mae", "mse", "rmse", "mape_pct", "smape_pct", "wape_pct", "bias", "bias_pct", "mase", "r2")}}
    ae = np.abs(yt - yp)
    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    denom = np.abs(yt) + np.abs(yp)
    total = float(np.abs(yt).sum())
    return {"n": int(len(yt)), "mae": mae, "mse": mse, "rmse": float(np.sqrt(mse)),
            "mape_pct": float(np.mean(ae[np.abs(yt) > 1e-12] / np.abs(yt[np.abs(yt) > 1e-12])) * 100) if np.any(np.abs(yt) > 1e-12) else np.nan,
            "smape_pct": float(np.mean(2 * ae[denom > 1e-12] / denom[denom > 1e-12]) * 100) if np.any(denom > 1e-12) else np.nan,
            "wape_pct": float(ae.sum() / total * 100) if total > 1e-12 else np.nan,
            "bias": float(np.mean(yp - yt)), "bias_pct": float(np.sum(yp - yt) / total * 100) if total > 1e-12 else np.nan,
            "mase": float(mae / mase_scale) if mase_scale > 0 and np.isfinite(mase_scale) else np.nan,
            "r2": float(r2_score(yt, yp)) if len(yt) >= 2 else np.nan}


def _summarise_forecasts(forecasts: pd.DataFrame, target: pd.Series,
                         release_lag: int, group_cols=("horizon", "model")) -> pd.DataFrame:
    rows = []
    for keys, part in forecasts.groupby(list(group_cols), dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        first_origin = pd.to_datetime(part.origin_month).min()
        cutoff = first_origin - pd.DateOffset(months=release_lag)
        hist = target.loc[target.index <= cutoff]
        scale = float((hist - hist.shift(12)).abs().dropna().mean())
        row = dict(zip(group_cols, keys))
        row.update(_metric_row(part.actual, part.prediction, scale))
        rows.append(row)
    return pd.DataFrame(rows).sort_values([*group_cols, "mae"]).reset_index(drop=True)


def evaluate_direct_models(df: pd.DataFrame, horizons=(1, 3, 6, 12),
                           initial_train_months=84, test_months=24, seed=42,
                           release_lags_months=None, target_release_lag_months=1,
                           start_position: int | None = None,
                           end_position: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rolling-origin demand evaluation; benchmarks are independent of ML readiness.

    start_position/end_position select a chronological development window. They
    are positional [start, end), enabling a separate pre-holdout validation run.
    """
    if "demand_tmt" not in df:
        raise ValueError("Dataset missing demand_tmt")
    features = build_feature_frame(df, release_lags_months=release_lags_months)
    months = pd.DatetimeIndex(pd.to_datetime(df.month))
    demand = pd.Series(pd.to_numeric(df.demand_tmt, errors="coerce").to_numpy(float), index=months)
    start = max(0, len(df) - test_months) if start_position is None else int(start_position)
    end = len(df) if end_position is None else int(end_position)
    if not (0 <= start < end <= len(df)):
        raise ValueError("Invalid evaluation position window")
    rows = []
    model_factories = make_models(seed=seed)
    for h in horizons:
        supervised = make_supervised(features, demand, h)
        for target_pos in range(start, end):
            origin_pos = target_pos - h
            if origin_pos < 0 or not np.isfinite(demand.iloc[target_pos]):
                continue
            origin, target_month = months[origin_pos], months[target_pos]
            actual = float(demand.iloc[target_pos])
            # Evaluate each benchmark on its own data availability, irrespective
            # of whether the feature-rich ML model has enough training rows.
            known_pos = origin_pos - target_release_lag_months
            naive = demand.iloc[known_pos] if known_pos >= 0 else np.nan
            if np.isfinite(naive):
                rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                             "model": "naive", "actual": actual, "prediction": float(naive)})
            sn = _seasonal_naive_value(demand, target_pos)
            seasonal_known = target_pos - 12 <= known_pos
            if seasonal_known and np.isfinite(sn):
                rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                             "model": "seasonal_naive", "actual": actual, "prediction": sn})
            sd = _seasonal_drift_value(demand, target_pos, known_pos)
            if np.isfinite(sd):
                rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                             "model": "seasonal_drift_36m", "actual": actual, "prediction": sd})
            train = training_rows_available_by(supervised, origin, target_release_lag_months)
            if len(train) < initial_train_months:
                continue
            X_train = train.drop(columns=["target", "target_month"])
            y_train = train.target.astype(float)
            X_now = features.iloc[[origin_pos]]
            for name, factory in model_factories.items():
                model = factory
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X_train, y_train)
                    pred = float(model.predict(X_now)[0])
                rows.append({"horizon": h, "origin_month": origin, "target_month": target_month,
                             "model": name, "actual": actual, "prediction": pred})
    forecasts = pd.DataFrame(rows)
    if forecasts.empty:
        raise ValueError("No demand forecasts generated")
    metrics = _summarise_forecasts(forecasts, demand, target_release_lag_months)
    return forecasts, metrics


def evaluate_hybrid(df: pd.DataFrame, horizons=(1, 3, 6, 12), initial_train_months=84,
                    test_months=24, density_kg_per_litre=0.745,
                    release_lags_months=None, target_release_lag_months=1):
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
    metrics = _summarise_forecasts(valid, pd.Series(df.demand_tmt.to_numpy(float), index=months), target_release_lag_months) if not valid.empty else pd.DataFrame()
    return forecasts, metrics


def evaluate_development_windows(df: pd.DataFrame, horizons=(1, 3, 6, 12),
                                 initial_train_months=84, release_lags_months=None,
                                 target_release_lag_months=1, start_position=None,
                                 end_position=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate rolling forecasts over a pre-holdout development span.

    This supports walk-forward model development. It is not an untouched final
    test and must not be relabelled independent validation.
    """
    n = len(df)
    start = initial_train_months if start_position is None else int(start_position)
    end = n - 24 if end_position is None else int(end_position)
    if end <= start:
        raise ValueError("Development window is empty")
    forecasts, _ = evaluate_direct_models(
        df, horizons=horizons, initial_train_months=initial_train_months,
        test_months=max(1, end - start), release_lags_months=release_lags_months,
        target_release_lag_months=target_release_lag_months,
        start_position=start, end_position=end)
    forecasts["window"] = "development_pre_holdout"
    return forecasts, _summarise_forecasts(
        forecasts, pd.Series(pd.to_numeric(df.demand_tmt, errors="coerce").to_numpy(float),
                              index=pd.DatetimeIndex(df.month)), target_release_lag_months)
