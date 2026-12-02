"""Stage 2: Delhi retail petrol price forecasting (report Section 6.9).

Target: ln P(t+h) - ln P(t)  (Eq. 7).  Models:
  B0  no change                              P_hat = P(t)
  B1  ARIMA(1,1,0) on ln P
  B2  ridge on market/tax/price-history features (no demand)
  B3  demand index P(t)[1 + beta_D (D_hat(t+h) - D(t)) / D(t)]  (Eq. 8; beta_D fitted)
      plus the proportional reference with beta_D = 1
  B4  B2 + the out-of-fold Stage-1 demand forecast (ablation partner of B2, H3)

B2 and B4 use identical pipelines, hyperparameters and shrinkage calibration;
the only difference is the demand-forecast column.  Shrinkage: the raw ridge
log-change is multiplied by gamma in [0, 1], fitted on earlier out-of-fold
predictions only, so the model can fall back to no-change when history says
its movements are not reliable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from .demand import seasonal_naive_value
from .features import resolve_release_lags
from .models import forecast_arima_log

PRICE_MODELS = ("B0_no_change", "seasonal_naive", "B1_arima", "B2_market_ridge",
                "B3_demand_index", "B3_proportional_reference", "B4_market_plus_demand")
PRICE_ALPHA_GRID = (3.0, 30.0, 300.0, 3000.0)


def months_since_change(price: pd.Series, threshold: float = 0.005) -> np.ndarray:
    out, run = [], np.nan
    prev = np.nan
    for value in price.to_numpy(float):
        if not np.isfinite(value):
            out.append(np.nan)
            continue
        if not np.isfinite(prev) or abs(value / prev - 1) > threshold:
            run = 0
        else:
            run = run + 1
        out.append(run)
        prev = value
    return np.asarray(out, float)


def build_price_features(df: pd.DataFrame, release_lags_months: dict | None = None) -> pd.DataFrame:
    """Compact causal price-stage features at each month-end origin."""
    idx = pd.DatetimeIndex(pd.to_datetime(df["month"]), name="month")
    lags = resolve_release_lags(release_lags_months)
    num = lambda c: pd.to_numeric(df[c], errors="coerce").reset_index(drop=True) if c in df else pd.Series(np.nan, index=range(len(df)))
    price = num("retail_price_inr_litre")
    lp = np.log(price.where(price > 0))
    cols = {"log_price": lp, "months_since_price_change": pd.Series(months_since_change(price))}
    for p in (1, 3, 6, 12):
        cols[f"price_log_change_{p}"] = lp.diff(p)
    for w in (6, 12):
        cols[f"price_volatility_{w}"] = lp.diff().rolling(w, min_periods=w).std()
    fx = num("usd_inr")
    market = {"crude_inr_bbl": num("crude_usd_bbl") * fx, "usd_inr": fx,
              "fob_inr_bbl": num("petrol_fob_usd_bbl") * fx}
    lag_map = {"crude_inr_bbl": lags.get("crude_inr_bbl", 1), "usd_inr": lags.get("usd_inr", 1),
               "fob_inr_bbl": max(lags.get("petrol_fob_usd_bbl", 1), lags.get("usd_inr", 1))}
    for name, series in market.items():
        if not series.notna().any():
            continue
        ls = np.log(series.where(series > 0)).shift(lag_map[name])
        cols[f"log_{name}"] = ls
        for p in (1, 3, 12):
            cols[f"{name}_log_change_{p}"] = ls.diff(p)
    for name in ("central_excise_inr_litre", "delhi_vat_rate_pct"):
        s = num(name).shift(lags.get(name, 0))
        if s.notna().any():
            cols[name] = s
            cols[f"{name}_change_1"] = s.diff(1)
            cols[f"{name}_change_3"] = s.diff(3)
    cols["month_sin"] = pd.Series(np.sin(2 * np.pi * idx.month / 12.0))
    cols["month_cos"] = pd.Series(np.cos(2 * np.pi * idx.month / 12.0))
    cols["post_daily_pricing_regime"] = pd.Series((idx >= "2017-06-01").astype(int))
    out = pd.DataFrame({k: np.asarray(v, float) for k, v in cols.items()}, index=idx)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.loc[:, out.notna().any(axis=0)]


def _ridge(alpha: float) -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                     ("scaler", RobustScaler()), ("model", Ridge(alpha=alpha))])


def calibrate_shrinkage(predicted, actual, min_rows: int = 18) -> tuple[float, int]:
    """Least-squares slope of actual on predicted log changes, clipped to [0, 1]."""
    p, a = np.asarray(predicted, float), np.asarray(actual, float)
    ok = np.isfinite(p) & np.isfinite(a)
    p, a = p[ok], a[ok]
    if len(p) < min_rows or float(p @ p) < 1e-12:
        return 0.0, int(len(p))
    return float(np.clip((p @ a) / (p @ p), 0.0, 1.0)), int(len(p))


@dataclass
class PriceForecaster:
    df: pd.DataFrame
    horizons: tuple[int, ...] = (1, 3, 6, 12)
    release_lags_months: dict | None = None
    price_release_lag_months: int = 0
    demand_release_lag_months: int = 1
    min_train_rows: int = 48
    demand_forecasts: dict = field(default_factory=dict)  # h -> Series D_hat(t+h|t) indexed by origin month
    alpha: dict = field(default_factory=dict)              # h -> ridge alpha (shared by B2 and B4)
    beta_d_override: float | None = None

    def __post_init__(self):
        self.df = self.df.reset_index(drop=True)
        self.months = pd.DatetimeIndex(pd.to_datetime(self.df["month"]))
        self.price = pd.Series(pd.to_numeric(self.df["retail_price_inr_litre"], errors="coerce").to_numpy(float), index=self.months)
        self.log_price = np.log(self.price.where(self.price > 0))
        demand = pd.to_numeric(self.df["demand_tmt"], errors="coerce") if "demand_tmt" in self.df else pd.Series(np.nan, index=self.df.index)
        self.demand = pd.Series(demand.to_numpy(float), index=self.months)
        self.features = build_price_features(self.df, self.release_lags_months)
        self.lag = int(self.price_release_lag_months)
        self._cache: dict = {}

    # ------------------------------------------------------------- design
    def demand_growth(self, h: int) -> pd.Series:
        """ln D_hat(t+h|t) - ln D(latest released), per origin."""
        key = ("demand_growth", h)
        if key not in self._cache:
            dhat = self.demand_forecasts.get(h)
            if dhat is None:
                self._cache[key] = pd.Series(np.nan, index=self.months)
            else:
                known = self.demand.shift(self.demand_release_lag_months)
                self._cache[key] = np.log(dhat.reindex(self.months)) - np.log(known)
        return self._cache[key]

    def target(self, h: int) -> pd.Series:
        return self.log_price.shift(-h) - self.log_price

    def train_positions(self, h: int, origin_pos: int, need_demand: bool = False) -> np.ndarray:
        y = self.target(h).to_numpy()
        last = origin_pos - self.lag - h
        if last < 0:
            return np.array([], dtype=int)
        pos = np.arange(0, last + 1)
        ok = np.isfinite(y[pos])
        if need_demand:
            ok &= np.isfinite(self.demand_growth(h).to_numpy()[pos])
        return pos[ok]

    def design(self, h: int, with_demand: bool) -> pd.DataFrame:
        X = self.features.copy()
        if with_demand:
            X["demand_growth_forecast"] = self.demand_growth(h).to_numpy()
        return X

    # ----------------------------------------------------- learned models
    def _raw_ridge(self, h: int, origin_pos: int, with_demand: bool) -> float:
        key = ("raw", h, origin_pos, with_demand)
        if key not in self._cache:
            pos = self.train_positions(h, origin_pos, need_demand=with_demand)
            value = float("nan")
            if len(pos) >= self.min_train_rows:
                X = self.design(h, with_demand)
                if np.isfinite(X.iloc[origin_pos].get("demand_growth_forecast", 0.0)):
                    est = _ridge(self.alpha.get(h, 30.0))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        est.fit(X.iloc[pos], self.target(h).iloc[pos])
                        value = float(est.predict(X.iloc[[origin_pos]])[0])
            self._cache[key] = value
        return self._cache[key]

    def _calibrated(self, h: int, origin_pos: int, with_demand: bool) -> tuple[float, float, int]:
        raw = self._raw_ridge(h, origin_pos, with_demand)
        if not np.isfinite(raw):
            return float("nan"), float("nan"), 0
        pos = self.train_positions(h, origin_pos, need_demand=with_demand)
        oof = np.array([self._raw_ridge(h, p, with_demand) for p in pos])
        gamma, n = calibrate_shrinkage(oof, self.target(h).iloc[pos].to_numpy())
        return raw, gamma, n

    def predict(self, model: str, h: int, origin_pos: int) -> dict:
        current = self.price.iloc[origin_pos] if origin_pos < len(self.price) else np.nan
        if not np.isfinite(current):
            return {"prediction": np.nan}
        if model == "B0_no_change":
            return {"prediction": float(current)}
        known = origin_pos - self.lag
        if model == "seasonal_naive":
            return {"prediction": seasonal_naive_value(self.price, origin_pos + h, known)}
        if model == "B1_arima":
            if known < 23:
                return {"prediction": np.nan}
            if ("arima", known) not in self._cache:
                self._cache[("arima", known)] = forecast_arima_log(self.price.iloc[:known + 1], max(self.horizons) + self.lag)
            return {"prediction": float(self._cache[("arima", known)][h + self.lag - 1])}
        if model in ("B2_market_ridge", "B4_market_plus_demand"):
            raw, gamma, n = self._calibrated(h, origin_pos, model == "B4_market_plus_demand")
            if not np.isfinite(raw):
                return {"prediction": np.nan}
            return {"prediction": float(current * np.exp(np.clip(gamma * raw, -0.5, 0.5))),
                    "raw_log_change": raw, "shrinkage_gamma": gamma, "calibration_n": n}
        if model in ("B3_demand_index", "B3_proportional_reference"):
            g = np.exp(self.demand_growth(h)) - 1.0
            g_now = g.iloc[origin_pos]
            if not np.isfinite(g_now):
                return {"prediction": np.nan}
            if model == "B3_proportional_reference":
                beta = 1.0
            elif self.beta_d_override is not None:
                beta = float(self.beta_d_override)
            else:
                pos = self.train_positions(h, origin_pos, need_demand=True)
                if len(pos) < self.min_train_rows:
                    return {"prediction": np.nan}
                gx = g.iloc[pos].to_numpy()
                ry = np.exp(self.target(h).iloc[pos].to_numpy()) - 1.0
                beta = float(gx @ ry / (gx @ gx)) if gx @ gx > 1e-12 else 0.0
            return {"prediction": float(current * (1 + beta * g_now)), "beta_d": beta}
        raise ValueError(f"Unknown price model {model!r}")

    def tune_alpha(self, h: int, last_target_pos: int, folds: int = 3, block: int = 12, gap: int = 12) -> float:
        """Forward-chaining choice of the ridge alpha (shared by B2 and B4) on pre-test data."""
        X, y = self.design(h, False), self.target(h)
        cand = np.array([o for o in range(len(X)) if o + h <= last_target_pos and np.isfinite(y.iloc[o])])
        scores = {a: [] for a in PRICE_ALPHA_GRID}
        for f in range(folds):
            val = cand[len(cand) - block * (folds - f): len(cand) - block * (folds - f - 1)]
            train = cand[cand + h <= (val[0] if len(val) else 0) - self.lag - gap]
            if len(val) == 0 or len(train) < self.min_train_rows:
                continue
            for a in PRICE_ALPHA_GRID:
                est = _ridge(a)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est.fit(X.iloc[train], y.iloc[train])
                scores[a].append(float(np.mean(np.abs(est.predict(X.iloc[val]) - y.iloc[val].to_numpy()))))
        best = min(scores, key=lambda a: np.mean(scores[a]) if scores[a] else np.inf)
        self.alpha[h] = best
        self._cache = {k: v for k, v in self._cache.items() if k[0] != "raw"}
        return best


def evaluate_price(pf: PriceForecaster, windows: dict[str, tuple[int, int]], models=PRICE_MODELS,
                   progress=None) -> pd.DataFrame:
    rows = []
    for window, (start, end) in windows.items():
        for h in pf.horizons:
            if progress:
                progress(f"price {window} h={h}")
            for target_pos in range(start, end):
                origin = target_pos - h
                if origin < 0:
                    continue
                actual, current = pf.price.iloc[target_pos], pf.price.iloc[origin]
                if not (np.isfinite(actual) and np.isfinite(current)):
                    continue
                changed = abs(actual / current - 1) > 0.005
                for model in models:
                    out = pf.predict(model, h, origin)
                    if not np.isfinite(out.get("prediction", np.nan)):
                        continue
                    rows.append({"window": window, "horizon": h, "origin_month": pf.months[origin],
                                 "target_month": pf.months[target_pos], "model": model,
                                 "actual": float(actual), "prediction": float(out["prediction"]),
                                 "price_changed": bool(changed),
                                 **{k: v for k, v in out.items() if k != "prediction"}})
    return pd.DataFrame(rows)
