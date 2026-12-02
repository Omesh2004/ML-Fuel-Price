"""Stage 1: petrol demand forecasting (report Sections 6.7, 6.8, 6.10).

Everything is origin-driven: ``DemandForecaster.predict(model, h, origin_pos)``
returns the forecast of D(origin + h) using only information released by the
end of the origin month.  The rolling-origin backtest and the live forecast use
exactly the same function.

Specification A (direct) models predict the log growth from the latest
released demand to the target month, y = ln D(t+h) - ln D(t-lag), so tree
models never have to extrapolate a trending level (report Section 6.8).
Specification B (hybrid) is implemented in ``src/hybrid.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import (build_feature_frame, extend_months, resolve_release_lags,
                       target_calendar_features)
from .lstm import NumpyLSTMRegressor
from .models import (HYPERPARAMETER_GRIDS, fit_predict, forecast_arimax_log,
                     forecast_log_time_series_models, make_model)

BENCHMARKS = ("naive", "seasonal_naive", "seasonal_drift")
TIME_SERIES = ("sarima", "ets")
ARIMAX = ("arimax_forecast_drivers", "arimax_oracle_drivers")
SPEC_A = ("mlr_ridge", "lasso", "decision_tree", "random_forest", "gradient_boosting", "xgboost", "lstm")
HYBRID = ("hybrid_forecast_fleet", "hybrid_oracle_fleet")
ORACLE_MODELS = {"arimax_oracle_drivers", "hybrid_oracle_fleet"}
MODEL_FAMILY = {**{m: "benchmark" for m in BENCHMARKS}, **{m: "time_series" for m in TIME_SERIES},
                **{m: "arimax" for m in ARIMAX}, **{m: "spec_A_direct" for m in SPEC_A},
                **{m: "spec_B_hybrid" for m in HYBRID}}
ARIMAX_DRIVERS = ("log_iip", "log_price", "ev_share", "working_days", "covid_lockdown")


def seasonal_naive_value(series: pd.Series, target_pos: int, latest_known_pos: int) -> float:
    """Most recent released value for the same calendar month as the target."""
    source = target_pos - 12
    while source > latest_known_pos:
        source -= 12
    if source < 0 or not np.isfinite(series.iloc[source]):
        return float("nan")
    return float(series.iloc[source])


def seasonal_drift_value(series: pd.Series, target_pos: int, latest_known_pos: int,
                         lookback_months: int = 36) -> float:
    """Same-season anchor plus the median released year-on-year change."""
    if latest_known_pos < 12:
        return float("nan")
    changes = series.diff(12).iloc[max(12, latest_known_pos - lookback_months + 1):latest_known_pos + 1].dropna()
    if changes.empty:
        return float("nan")
    drift = float(changes.median())
    source, steps = target_pos - 12, 1
    while source > latest_known_pos:
        source -= 12
        steps += 1
    if source < 0 or not np.isfinite(series.iloc[source]):
        return float("nan")
    return float(series.iloc[source] + steps * drift)


@dataclass
class DemandForecaster:
    df: pd.DataFrame
    horizons: tuple[int, ...] = (1, 3, 6, 12)
    release_lags_months: dict | None = None
    target_release_lag_months: int = 1
    initial_train_months: int = 84
    seed: int = 42
    lstm_seeds: int = 3
    drop_series: set | None = None
    extra_months: int = 0
    tuned_params: dict = field(default_factory=dict)
    training_filter: object = None  # optional callable(target_months) -> bool mask (sensitivity runs)

    def __post_init__(self):
        self.data = extend_months(self.df, self.extra_months).reset_index(drop=True)
        self.months = pd.DatetimeIndex(pd.to_datetime(self.data["month"]))
        self.demand = pd.Series(pd.to_numeric(self.data["demand_tmt"], errors="coerce").to_numpy(float), index=self.months)
        self.log_demand = np.log(self.demand.where(self.demand > 0))
        self.lag = int(self.target_release_lag_months)
        self.release_lags = resolve_release_lags(self.release_lags_months)
        self.features = build_feature_frame(self.data, self.release_lags_months, drop_series=self.drop_series)
        self._sup: dict[int, tuple[pd.DataFrame, pd.Series]] = {}
        self._seq: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._fits: dict = {}
        self._ts_cache: dict[int, dict] = {}
        self._arimax_cache: dict[int, dict] = {}

    # ------------------------------------------------------------------ data
    def latest_known(self, origin_pos: int) -> int:
        return origin_pos - self.lag

    def supervised(self, h: int) -> tuple[pd.DataFrame, pd.Series]:
        if h not in self._sup:
            X = self.features.copy()
            cal = target_calendar_features(self.months, h)
            X = X.join(cal.set_axis(X.index))
            anchor = np.full(len(X), np.nan)
            y = np.full(len(X), np.nan)
            for o in range(len(X)):
                k = self.latest_known(o)
                if k < 0 or not np.isfinite(self.log_demand.iloc[k]):
                    continue
                sd = seasonal_drift_value(self.demand, o + h, k)
                if np.isfinite(sd) and sd > 0:
                    anchor[o] = np.log(sd) - self.log_demand.iloc[k]
                if o + h < len(X) and np.isfinite(self.log_demand.iloc[o + h]):
                    y[o] = self.log_demand.iloc[o + h] - self.log_demand.iloc[k]
            X["seasonal_drift_log_ratio"] = anchor
            self._sup[h] = (X, pd.Series(y, index=X.index))
        return self._sup[h]

    def train_positions(self, h: int, origin_pos: int) -> np.ndarray:
        """Origins whose target month was released by the forecast origin."""
        _, y = self.supervised(h)
        last = origin_pos - self.lag - h
        if last < 0:
            return np.array([], dtype=int)
        pos = np.arange(0, last + 1)
        pos = pos[np.isfinite(y.iloc[pos].to_numpy())]
        if self.training_filter is not None:
            pos = pos[self.training_filter(self.months[pos + h])]
        return pos

    def sequences(self, h: int, length: int = 12) -> tuple[np.ndarray, np.ndarray]:
        """LSTM inputs: per-month [relative log level, monthly growth, month sin, month cos]."""
        if h not in self._seq:
            X, _ = self.supervised(h)
            n = len(self.months)
            seq = np.full((n, length, 4), np.nan)
            ld = self.log_demand.to_numpy()
            msin, mcos = np.sin(2 * np.pi * self.months.month / 12), np.cos(2 * np.pi * self.months.month / 12)
            for o in range(n):
                k = self.latest_known(o)
                if k - length < 0:
                    continue
                s = np.arange(k - length + 1, k + 1)
                seq[o] = np.column_stack([ld[s] - ld[k], ld[s] - ld[s - 1], msin[s], mcos[s]])
            static = X[["target_month_sin", "target_month_cos", "target_working_days",
                        "target_diwali_month", "seasonal_drift_log_ratio"]].to_numpy(float)
            self._seq[h] = (seq, static)
        return self._seq[h]

    # ----------------------------------------------------------- predictions
    def predict(self, model: str, h: int, origin_pos: int, fit_origin: int | None = None) -> float:
        fit_origin = origin_pos if fit_origin is None else min(fit_origin, origin_pos)
        k = self.latest_known(origin_pos)
        if k < 0 or not np.isfinite(self.demand.iloc[k]):
            return float("nan")
        target_pos = origin_pos + h
        if model == "naive":
            return float(self.demand.iloc[k])
        if model == "seasonal_naive":
            return seasonal_naive_value(self.demand, target_pos, k)
        if model == "seasonal_drift":
            return seasonal_drift_value(self.demand, target_pos, k)
        if model in TIME_SERIES:
            return self._time_series(model, k, h)
        if model in ARIMAX:
            return self._arimax(model, origin_pos, h)
        if model in HYBRID:
            from .hybrid import hybrid_predict
            return hybrid_predict(self, model, h, origin_pos, fit_origin)
        if model in SPEC_A:
            return self._spec_a(model, h, origin_pos, fit_origin)
        raise ValueError(f"Unknown demand model {model!r}")

    def _time_series(self, model: str, k: int, h: int) -> float:
        if k < 23:
            return float("nan")
        steps = h + self.lag  # the target is h + lag months after the latest released value
        if k not in self._ts_cache:
            history = self.demand.iloc[:k + 1]
            self._ts_cache[k] = forecast_log_time_series_models(history, max(self.horizons) + self.lag)
        return float(self._ts_cache[k][model][steps - 1])

    def _spec_a(self, model: str, h: int, origin_pos: int, fit_origin: int) -> float:
        pos = self.train_positions(h, fit_origin)
        if len(pos) < self.initial_train_months:
            return float("nan")
        X, y = self.supervised(h)
        k = self.latest_known(origin_pos)
        if model == "lstm":
            delta = self._lstm(h, origin_pos, fit_origin, pos)
        else:
            key = (model, h, fit_origin)
            if key not in self._fits:
                est = make_model(model, self.tuned_params.get((model, h)), self.seed)
                fit_predict(est, X.iloc[pos], y.iloc[pos], X.iloc[[pos[-1]]])
                self._fits[key] = est
            delta = float(self._fits[key].predict(X.iloc[[origin_pos]])[0])
        return float(np.exp(self.log_demand.iloc[k] + delta)) if np.isfinite(delta) else float("nan")

    def _lstm(self, h: int, origin_pos: int, fit_origin: int, pos: np.ndarray) -> float:
        seq, static = self.sequences(h)
        _, y = self.supervised(h)
        ok = pos[np.isfinite(seq[pos]).all(axis=(1, 2)) & np.isfinite(static[pos]).all(axis=1)]
        if len(ok) < 24 or not np.isfinite(seq[origin_pos]).all():
            return float("nan")
        key = ("lstm", h, fit_origin)
        if key not in self._fits:
            params = dict(self.tuned_params.get(("lstm", h)) or HYPERPARAMETER_GRIDS["lstm"][0])
            params.pop("sequence_length", None)
            self._fits[key] = [NumpyLSTMRegressor(seed=self.seed + s, **params).fit(
                seq[ok], static[ok], y.iloc[ok].to_numpy()) for s in range(self.lstm_seeds)]
        static_now = np.nan_to_num(static[[origin_pos]], nan=0.0)
        preds = [m.predict(seq[[origin_pos]], static_now)[0] for m in self._fits[key]]
        self.last_lstm_seed_std = float(np.std(preds))
        return float(np.mean(preds))

    # ---------------------------------------------------------------- ARIMAX
    def arimax_exog(self) -> pd.DataFrame:
        d = self.data
        num = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)
        from .drivers import calendar_features
        exog = pd.DataFrame({
            "log_iip": np.log(num("iip_index")), "log_price": np.log(num("retail_price_inr_litre")),
            "ev_share": num("ev_share"),
            "working_days": calendar_features(self.months)["working_days"].to_numpy(float),
            "covid_lockdown": self.months.isin(pd.DatetimeIndex(["2020-04-01", "2020-05-01", "2021-05-01"])).astype(float),
        })
        exog.index = self.months
        return exog

    def projected_exog(self, origin_pos: int, last_pos: int) -> pd.DataFrame:
        """Drivers as a forecaster at the origin would know them (report 6.7 strategy ii)."""
        exog = self.arimax_exog().iloc[:last_pos + 1].copy()
        released = {"log_iip": origin_pos - self.release_lags.get("iip_index", 2),
                    "log_price": origin_pos - self.release_lags.get("retail_price_inr_litre", 0),
                    "ev_share": origin_pos - self.release_lags.get("ev_share", 1),
                    "covid_lockdown": origin_pos}
        for col, rel in released.items():
            series = exog[col].copy()
            known = series.iloc[:rel + 1].dropna()
            if known.empty:
                continue
            for p in range(rel + 1, last_pos + 1):
                if col == "log_iip":  # seasonal drift in logs
                    yoy = known.diff(12).dropna().tail(24)
                    drift = float(yoy.median()) if len(yoy) else 0.0
                    src, steps = p - 12, 1
                    while src > rel:
                        src -= 12
                        steps += 1
                    series.iloc[p] = series.iloc[src] + steps * drift if src >= 0 else known.iloc[-1]
                elif col == "ev_share":
                    tail = known.tail(12)
                    slope = np.polyfit(np.arange(len(tail)), tail.to_numpy(), 1)[0] if len(tail) > 2 else 0.0
                    series.iloc[p] = known.iloc[-1] + slope * (p - rel)
                elif col == "covid_lockdown":
                    series.iloc[p] = 0.0
                else:  # price: persistence
                    series.iloc[p] = known.iloc[-1]
            exog[col] = series
        return exog

    def _arimax(self, model: str, origin_pos: int, h: int) -> float:
        k = self.latest_known(origin_pos)
        if k < 47:
            return float("nan")
        if origin_pos not in self._arimax_cache:
            steps = min(max(self.horizons) + self.lag, len(self.months) - 1 - k)
            last = k + steps
            if steps < h + self.lag:
                return float("nan")
            projected = self.projected_exog(origin_pos, last)
            actual = self.arimax_exog().iloc[:last + 1]
            fit_x = projected.iloc[:k + 1].to_numpy()
            future = {"forecast": projected.iloc[k + 1:last + 1].to_numpy()}
            # Oracle: actual future drivers.  The forecast at step s depends only on
            # the exogenous row at step s, so months past the data (never scored)
            # are padded with projections without affecting any oracle forecast.
            future["oracle"] = actual.iloc[k + 1:last + 1].fillna(projected.iloc[k + 1:last + 1]).to_numpy()
            try:
                self._arimax_cache[origin_pos] = forecast_arimax_log(self.demand.iloc[:k + 1].to_numpy(), fit_x, future, steps)
            except (ValueError, np.linalg.LinAlgError):
                self._arimax_cache[origin_pos] = {}
        key = "oracle" if model == "arimax_oracle_drivers" else "forecast"
        out = self._arimax_cache.get(origin_pos, {}).get(key)
        return float(out[h + self.lag - 1]) if out is not None and len(out) >= h + self.lag else float("nan")

    # --------------------------------------------------------------- tuning
    def tune(self, model: str, h: int, last_target_pos: int, folds: int = 3, block: int = 12, gap: int = 12) -> dict:
        """Forward-chaining tuning inside the pre-test data only (report 6.10).

        Validation blocks of 12 origins are separated from their training rows
        by a 12-month gap (the longest feature lag).
        """
        grid = HYPERPARAMETER_GRIDS[model]
        if len(grid) == 1 or model == "lstm":
            self.tuned_params[(model, h)] = grid[0]
            return grid[0]
        X, y = self.supervised(h)
        candidates = np.array([o for o in range(len(X)) if o + h <= last_target_pos and np.isfinite(y.iloc[o])])
        scores = {i: [] for i in range(len(grid))}
        for f in range(folds):
            val = candidates[len(candidates) - block * (folds - f): len(candidates) - block * (folds - f - 1)]
            if len(val) == 0:
                continue
            train = candidates[candidates + h <= val[0] - self.lag - gap]
            if len(train) < 48:
                continue
            for i, params in enumerate(grid):
                est = make_model(model, params, self.seed)
                fit_predict(est, X.iloc[train], y.iloc[train], X.iloc[[val[0]]])
                pred = est.predict(X.iloc[val])
                scores[i].append(float(np.mean(np.abs(pred - y.iloc[val].to_numpy()))))
        best = min(scores, key=lambda i: np.mean(scores[i]) if scores[i] else np.inf)
        self.tuned_params[(model, h)] = grid[best]
        return grid[best]


def evaluate_demand(fc: DemandForecaster, windows: dict[str, tuple[int, int]], models: list[str],
                    refit_every: dict[str, int] | None = None, progress=None) -> pd.DataFrame:
    """Rolling-origin forecasts for each window ([start, end) target positions)."""
    refit_every = refit_every or {}
    rows = []
    for window, (start, end) in windows.items():
        step = max(1, int(refit_every.get(window, 1)))
        for h in fc.horizons:
            if progress:
                progress(f"demand {window} h={h}")
            first_origin = start - h
            for target_pos in range(start, end):
                origin = target_pos - h
                actual = fc.demand.iloc[target_pos]
                if origin - fc.lag < 0 or not np.isfinite(actual):
                    continue
                fit_origin = first_origin + ((origin - first_origin) // step) * step
                for model in models:
                    fc.last_lstm_seed_std = np.nan
                    pred = fc.predict(model, h, origin, fit_origin)
                    if not np.isfinite(pred):
                        continue
                    rows.append({"window": window, "horizon": h, "origin_month": fc.months[origin],
                                 "target_month": fc.months[target_pos], "model": model,
                                 "family": MODEL_FAMILY[model], "actual": float(actual),
                                 "prediction": float(pred),
                                 "lstm_seed_std": fc.last_lstm_seed_std if model == "lstm" else np.nan})
    return pd.DataFrame(rows)


def demand_oof_series(fc: DemandForecaster, model: str, h: int, refit_every: int = 1) -> pd.Series:
    """Out-of-fold demand forecasts D(t+h|t) at every origin t (Stage-2 input).

    A model refitted every k months reuses the fit from the most recent refit
    origin, which only ever uses earlier data.
    """
    values = np.full(len(fc.months), np.nan)
    k = max(1, int(refit_every))
    for origin in range(len(fc.months)):
        values[origin] = fc.predict(model, h, origin, (origin // k) * k)
    return pd.Series(values, index=fc.months, name=f"demand_forecast_{model}_h{h}")
