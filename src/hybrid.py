"""Specification B: physically interpretable hybrid demand model (report 6.6).

    D_L(t) = N_p(t) * u(t)         (Eq. 5; u = litres per petrol vehicle per month)
    ln u(t+h) = g_h(ln P(t), ln Y(t), W(t), C(t+h), EV(t), ...) + e     (Eq. 6)
    D_hat(t+h) = N_p_hat(t+h) * exp(ln u_hat(t+h)) * smear

g_h is a linear (ridge) model so its coefficients stay interpretable.  The
fleet N_p(t+h) is either projected from released fleet data (realistic
"forecast" setting) or taken as its actual value ("oracle" setting, report 6.7).
The density used to convert TMT to litres cancels exactly in the TMT forecast,
so it only affects the reported intensity level.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DENSITY_KG_PER_LITRE = 0.745
INTENSITY_FEATURES = ["log_u_known", "log_price_t", "log_iip_t", "ev_share_t", "rainfall_mm_t",
                      "covid_period", "target_month_sin", "target_month_cos",
                      "target_working_days", "target_diwali_month", "target_days_in_month"]


def forecast_fleet(history: pd.Series, horizon: int, lookback: int = 36) -> float:
    """Log-linear trend on released fleet stock, preserving calendar spacing."""
    values = pd.to_numeric(history, errors="coerce").dropna().tail(lookback)
    values = values[values > 0]
    if len(values) < 6:
        raise ValueError("At least 6 positive fleet observations are required")
    if isinstance(values.index, pd.DatetimeIndex):
        x = ((values.index - values.index.min()) / np.timedelta64(1, "D")).to_numpy(float) / 30.4375
    else:
        x = np.arange(len(values), dtype=float)
    slope, intercept = np.polyfit(x, np.log(values.to_numpy(float)), 1)
    pred = float(np.exp(intercept + slope * (x[-1] + horizon)))
    if not np.isfinite(pred) or pred <= 0:
        raise ValueError("Fleet forecast is non-positive or non-finite")
    return pred


def intensity_series(fc, density: float = DENSITY_KG_PER_LITRE) -> pd.Series:
    fleet = pd.to_numeric(fc.data.get("petrol_fleet_vehicles"), errors="coerce").to_numpy(float)
    litres = fc.demand.to_numpy() * 1e6 / density
    with np.errstate(divide="ignore", invalid="ignore"):
        u = litres / fleet
    return pd.Series(np.where(u > 0, u, np.nan), index=fc.months)


def intensity_design(fc, h: int, density: float = DENSITY_KG_PER_LITRE) -> tuple[pd.DataFrame, pd.Series]:
    key = ("hybrid_design", h, density)
    if key not in fc._fits:
        log_u = np.log(intensity_series(fc, density))
        X_full, _ = fc.supervised(h)
        lags = fc.release_lags
        num = lambda c: pd.to_numeric(fc.data[c], errors="coerce").reset_index(drop=True) if c in fc.data else pd.Series(np.nan, index=range(len(fc.months)))
        X = pd.DataFrame(index=fc.months)
        X["log_u_known"] = log_u.shift(fc.lag).to_numpy()
        X["log_price_t"] = np.log(num("retail_price_inr_litre").shift(lags.get("retail_price_inr_litre", 0))).to_numpy()
        X["log_iip_t"] = np.log(num("iip_index").shift(lags.get("iip_index", 2))).to_numpy()
        X["ev_share_t"] = num("ev_share").shift(lags.get("ev_share", 1)).to_numpy()
        X["rainfall_mm_t"] = num("rainfall_mm").shift(lags.get("rainfall_mm", 1)).to_numpy()
        for col in ("covid_period", "target_month_sin", "target_month_cos", "target_working_days",
                    "target_diwali_month", "target_days_in_month"):
            X[col] = X_full[col].to_numpy()
        y = log_u.shift(-h)
        fc._fits[key] = (X[INTENSITY_FEATURES], y)
    return fc._fits[key]


def _intensity_model(alpha: float = 1.0) -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("scaler", StandardScaler()), ("model", Ridge(alpha=alpha))])


def hybrid_predict(fc, model: str, h: int, origin_pos: int, fit_origin: int,
                   density: float = DENSITY_KG_PER_LITRE) -> float:
    if "petrol_fleet_vehicles" not in fc.data or pd.to_numeric(fc.data["petrol_fleet_vehicles"], errors="coerce").notna().sum() < 48:
        return float("nan")
    X, y = intensity_design(fc, h, density)
    pos = fc.train_positions(h, fit_origin)
    pos = pos[np.isfinite(y.iloc[pos].to_numpy())]
    if len(pos) < 48:
        return float("nan")
    key = ("hybrid_model", h, fit_origin, density)
    if key not in fc._fits:
        est = _intensity_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(X.iloc[pos], y.iloc[pos])
        resid = y.iloc[pos].to_numpy() - est.predict(X.iloc[pos])
        smear = float(np.mean(np.exp(np.clip(resid, -5, 5))))  # Duan retransformation
        fc._fits[key] = (est, smear)
    est, smear = fc._fits[key]
    log_u_hat = float(est.predict(X.iloc[[origin_pos]])[0])
    fleet = pd.Series(pd.to_numeric(fc.data["petrol_fleet_vehicles"], errors="coerce").to_numpy(float), index=fc.months)
    target = origin_pos + h
    if model == "hybrid_oracle_fleet":
        fleet_hat = float(fleet.iloc[target]) if target < len(fleet) else float("nan")
    else:
        released = origin_pos - fc.release_lags.get("petrol_fleet_vehicles", 1)
        if released < 6:
            return float("nan")
        try:
            fleet_hat = forecast_fleet(fleet.iloc[:released + 1], target - released)
        except ValueError:
            return float("nan")
    if not np.isfinite(fleet_hat):
        return float("nan")
    return float(fleet_hat * np.exp(log_u_hat) * smear * density / 1e6)


def intensity_elasticities(fc, h: int = 1, last_target_pos: int | None = None,
                           density: float = DENSITY_KG_PER_LITRE) -> pd.DataFrame:
    """OLS of ln u(t+h) on drivers with HAC errors, for comparison with [1, 2].

    The lagged intensity is excluded so the price/income coefficients are
    static (long-run style) responses rather than short-run adjustments.
    """
    import statsmodels.api as sm
    X, y = intensity_design(fc, h, density)
    X = X.drop(columns=["log_u_known"])
    last = len(X) - 1 if last_target_pos is None else last_target_pos - h
    frame = X.iloc[:last + 1].assign(y=y.iloc[:last + 1]).dropna()
    fit = sm.OLS(frame["y"], sm.add_constant(frame.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})
    out = pd.DataFrame({"coefficient": fit.params, "std_error": fit.bse, "p_value": fit.pvalues})
    out.index.name = "term"
    out["interpretation"] = ""
    out.loc["log_price_t", "interpretation"] = "price elasticity of per-vehicle petrol use"
    out.loc["log_iip_t", "interpretation"] = "activity (income proxy) elasticity of per-vehicle use"
    out["n_obs"], out["r2"] = int(fit.nobs), float(fit.rsquared)
    return out.reset_index()
