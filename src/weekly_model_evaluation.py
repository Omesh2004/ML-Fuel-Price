from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


LAGS = (1, 2, 4, 13, 26, 52)
ROLLING_WINDOWS = (4, 13, 52)


def _features(history: list[float], week_start: pd.Timestamp, position: int) -> dict[str, float]:
    row = {f"lag_{lag}": history[-lag] if len(history) >= lag else np.nan for lag in LAGS}
    for window in ROLLING_WINDOWS:
        recent = history[-window:]
        row[f"rolling_mean_{window}"] = (
            float(np.mean(recent)) if len(recent) == window else np.nan
        )
        row[f"rolling_std_{window}"] = (
            float(np.std(recent, ddof=1)) if len(recent) == window else np.nan
        )
    week_of_year = int(week_start.isocalendar().week)
    row["week_of_year_sin"] = np.sin(2 * np.pi * week_of_year / 52.18)
    row["week_of_year_cos"] = np.cos(2 * np.pi * week_of_year / 52.18)
    row["time_index_years"] = position / 52.18
    return row


def _estimators(seed: int) -> dict[str, object]:
    return {
        "ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", RobustScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=250,
                        min_samples_leaf=3,
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=150,
                        l2_regularization=1.0,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def _metric_row(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    error = predicted - actual
    absolute_error = np.abs(error)
    denominator = np.abs(actual)
    return {
        "n_test": int(len(actual)),
        "mae": float(np.mean(absolute_error)),
        "mse": float(np.mean(error**2)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape_pct": float(np.mean(absolute_error / denominator) * 100),
        "wape_pct": float(absolute_error.sum() / denominator.sum() * 100),
        "bias": float(np.mean(error)),
        "r2": float(1 - np.sum(error**2) / np.sum((actual - np.mean(actual)) ** 2))
        if len(actual) > 1 and np.sum((actual - np.mean(actual)) ** 2) > 0
        else np.nan,
    }


def evaluate_weekly_target(
    weekly: pd.DataFrame,
    *,
    target: str,
    coverage_column: str,
    label_quality: str,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate recursive fixed-origin forecasts on a chronological holdout."""
    if target not in weekly or coverage_column not in weekly:
        raise ValueError(f"Weekly dataset must contain {target!r} and {coverage_column!r}.")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    data = weekly.loc[
        weekly[coverage_column].astype(bool) & weekly[target].notna(),
        ["week_start", target],
    ].copy()
    data["week_start"] = pd.to_datetime(data["week_start"], errors="raise")
    data[target] = pd.to_numeric(data[target], errors="coerce")
    data = data.dropna(subset=[target]).sort_values("week_start").reset_index(drop=True)
    if data["week_start"].duplicated().any():
        raise ValueError(f"Duplicate weekly dates found for {target}.")
    if len(data) < 2 * max(LAGS) + 10:
        raise ValueError(f"Not enough complete weeks to train/test {target}: {len(data)}.")
    if not np.isfinite(data[target].to_numpy(dtype=float)).all():
        raise ValueError(f"{target} contains non-finite target values.")

    split = int(len(data) * (1 - test_fraction))
    split = max(split, max(LAGS) + 1)
    if split >= len(data):
        raise ValueError("Test split leaves no holdout observations.")
    dates = pd.DatetimeIndex(data["week_start"])
    values = data[target].to_numpy(dtype=float)

    train_features = pd.DataFrame(
        [
            _features(values[:position].tolist(), dates[position], position)
            for position in range(max(LAGS), split)
        ]
    )
    train_targets = values[max(LAGS):split]
    if len(train_targets) < max(LAGS):
        raise ValueError("Insufficient supervised training rows after creating weekly lags.")

    summaries = []
    forecast_rows = []
    for model_name, estimator in _estimators(seed).items():
        estimator.fit(train_features, train_targets)
        history = values[:split].tolist()
        predictions = []
        for position in range(split, len(values)):
            features = pd.DataFrame(
                [_features(history, dates[position], position)],
                columns=train_features.columns,
            )
            prediction = float(estimator.predict(features)[0])
            predictions.append(prediction)
            history.append(prediction)
        actual = values[split:]
        summaries.append(
            {
                "target": target,
                "label_quality": label_quality,
                "model": model_name,
                "train_start": dates[max(LAGS)].date().isoformat(),
                "train_end": dates[split - 1].date().isoformat(),
                "test_start": dates[split].date().isoformat(),
                "test_end": dates[-1].date().isoformat(),
                "n_train": int(len(train_targets)),
                **_metric_row(actual, np.asarray(predictions)),
            }
        )
        forecast_rows.extend(
            {
                "target": target,
                "label_quality": label_quality,
                "model": model_name,
                "week_start": dates[position].date().isoformat(),
                "actual": float(values[position]),
                "prediction": prediction,
            }
            for position, prediction in zip(range(split, len(values)), predictions)
        )

    baseline_predictions: dict[str, list[float]] = {
        "naive_last_week": [],
        "seasonal_naive_52_week": [],
    }
    history = values[:split].tolist()
    for position in range(split, len(values)):
        naive_prediction = history[-1]
        seasonal_prediction = history[-52]
        baseline_predictions["naive_last_week"].append(naive_prediction)
        baseline_predictions["seasonal_naive_52_week"].append(seasonal_prediction)
        history.append(naive_prediction)
    for model_name, predictions in baseline_predictions.items():
        actual = values[split:]
        summaries.append(
            {
                "target": target,
                "label_quality": label_quality,
                "model": model_name,
                "train_start": dates[max(LAGS)].date().isoformat(),
                "train_end": dates[split - 1].date().isoformat(),
                "test_start": dates[split].date().isoformat(),
                "test_end": dates[-1].date().isoformat(),
                "n_train": int(len(train_targets)),
                **_metric_row(actual, np.asarray(predictions)),
            }
        )
        forecast_rows.extend(
            {
                "target": target,
                "label_quality": label_quality,
                "model": model_name,
                "week_start": dates[position].date().isoformat(),
                "actual": float(values[position]),
                "prediction": prediction,
            }
            for position, prediction in zip(range(split, len(values)), predictions)
        )

    return (
        pd.DataFrame(summaries).sort_values(["target", "rmse"]).reset_index(drop=True),
        pd.DataFrame(forecast_rows),
    )


def evaluate_weekly_dataset(
    weekly: pd.DataFrame,
    *,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate weekly estimated demand and daily-averaged retail price."""
    demand_metrics, demand_forecasts = evaluate_weekly_target(
        weekly,
        target="demand_tmt",
        coverage_column="demand_is_full_week",
        label_quality="estimated_from_monthly_totals_not_observed_weekly_demand",
        test_fraction=test_fraction,
        seed=seed,
    )
    price_metrics, price_forecasts = evaluate_weekly_target(
        weekly,
        target="delhi_petrol_retail_price_inr_litre",
        coverage_column="price_is_full_week",
        label_quality="daily_price_mean",
        test_fraction=test_fraction,
        seed=seed,
    )
    return (
        pd.concat([demand_metrics, price_metrics], ignore_index=True),
        pd.concat([demand_forecasts, price_forecasts], ignore_index=True),
    )
