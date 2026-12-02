"""Leakage-safe monthly feature construction (report Sections 6.2 and 6.5).

Every series is first shifted by its publication (release) lag, so a feature
dated at forecast origin t only contains information published by the end of
month t.  Calendar variables of the *target* month are the only inputs dated
after the origin (report Section 6.2) and are added separately by
``target_calendar_features``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .drivers import calendar_features

# Conservative publication-lag assumptions (months); overridable from config.
DEFAULT_RELEASE_LAGS_MONTHS = {
    "demand_tmt": 1, "iip_index": 2, "gdp_real": 5, "petrol_fob_usd_bbl": 1,
    "petrol_fleet_vehicles": 1, "vehicle_registrations": 1, "ev_share": 1,
    "crude_usd_bbl": 1, "usd_inr": 1, "crude_inr_bbl": 1, "rainfall_mm": 1,
    "temperature_c": 1,
}

# series -> transforms.  "log" = log level; "lags" = log lags; "yoy" = 12m log growth;
# "mom" = 1m log growth; "roll" = rolling log means; "level" = raw level.
DEMAND_FEATURE_SPEC = {
    "demand_tmt": ("log", "lags", "yoy", "mom", "roll"),
    "retail_price_inr_litre": ("log", "yoy", "mom"),
    "iip_index": ("log", "yoy"),
    "gdp_real": ("yoy",),
    "crude_inr_bbl": ("log", "yoy"),
    "usd_inr": ("log",),
    "petrol_fleet_vehicles": ("log", "yoy"),
    "vehicle_registrations": ("yoy",),
    "ev_share": ("level",),
    "rainfall_mm": ("level",),
    "temperature_c": ("level",),
    "central_excise_inr_litre": ("level",),
    "delhi_vat_rate_pct": ("level",),
}
# Series whose values are wholly or mostly synthetic estimates (sensitivity runs drop them).
SYNTHETIC_DRIVER_SERIES = {
    "gdp_real", "petrol_fleet_vehicles", "vehicle_registrations", "ev_share",
    "temperature_c", "central_excise_inr_litre", "delhi_vat_rate_pct",
}
COVID_START, COVID_END = pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-01")
LOCKDOWN_MONTHS = pd.DatetimeIndex(["2020-04-01", "2020-05-01", "2021-05-01"])


def resolve_release_lags(release_lags_months: dict[str, int] | None) -> dict[str, int]:
    lags = DEFAULT_RELEASE_LAGS_MONTHS.copy()
    for key, value in (release_lags_months or {}).items():
        if int(value) < 0:
            raise ValueError(f"Release lag for {key} cannot be negative")
        lags[key] = int(value)
    return lags


def _log(s: pd.Series) -> pd.Series:
    return np.log(s.where(s > 0))


def build_feature_frame(df: pd.DataFrame, release_lags_months: dict[str, int] | None = None,
                        spec: dict | None = None, drop_series: set[str] | None = None) -> pd.DataFrame:
    """Features known at each month-end origin, after applying publication lags."""
    idx = pd.DatetimeIndex(pd.to_datetime(df["month"]), name="month")
    lags = resolve_release_lags(release_lags_months)
    spec = DEMAND_FEATURE_SPEC if spec is None else spec
    drop_series = drop_series or set()
    cols: dict[str, np.ndarray] = {}
    frame = df.copy()
    if "crude_inr_bbl" not in frame or frame["crude_inr_bbl"].isna().all():
        if {"crude_usd_bbl", "usd_inr"}.issubset(frame.columns):
            frame["crude_inr_bbl"] = pd.to_numeric(frame["crude_usd_bbl"], errors="coerce") * pd.to_numeric(frame["usd_inr"], errors="coerce")
    for col, transforms in spec.items():
        if col in drop_series or col not in frame:
            continue
        raw = pd.to_numeric(frame[col], errors="coerce").reset_index(drop=True)
        if not raw.notna().any():
            continue
        s = raw.shift(lags.get(col, 0))
        ls = _log(s)
        name = col.replace("_inr_litre", "").replace("_tmt", "")
        if "log" in transforms:
            cols[f"log_{name}_t"] = ls.to_numpy()
        if "lags" in transforms:
            for lag in (1, 2, 3, 6, 12):
                cols[f"log_{name}_lag_{lag}"] = ls.shift(lag).to_numpy()
        if "yoy" in transforms:
            cols[f"{name}_yoy_growth"] = ls.diff(12).to_numpy()
        if "mom" in transforms:
            cols[f"{name}_mom_growth"] = ls.diff(1).to_numpy()
        if "roll" in transforms:
            for window in (3, 12):
                cols[f"log_{name}_rolling_mean_{window}"] = ls.rolling(window, min_periods=window).mean().to_numpy()
        if "level" in transforms:
            cols[f"{name}_t"] = s.to_numpy()
    month_num = idx.month.to_numpy()
    cols["origin_month_sin"] = np.sin(2 * np.pi * month_num / 12.0)
    cols["origin_month_cos"] = np.cos(2 * np.pi * month_num / 12.0)
    cols["time_index_years"] = np.arange(len(idx), dtype=float) / 12.0
    cols["covid_period"] = ((idx >= COVID_START) & (idx <= COVID_END)).astype(int)
    cols["covid_lockdown"] = idx.isin(LOCKDOWN_MONTHS).astype(int)
    cols["daily_pricing_regime_post_2017_06"] = (idx >= "2017-06-01").astype(int)
    out = pd.DataFrame(cols, index=idx).replace([np.inf, -np.inf], np.nan)
    return out.loc[:, out.notna().any(axis=0)]


def target_calendar_features(origin_months: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
    """Calendar facts about the target month t+h (known in advance; report 6.2)."""
    origin_months = pd.DatetimeIndex(origin_months)
    targets = origin_months + pd.DateOffset(months=horizon)
    cal = calendar_features(targets).set_index("month")
    out = pd.DataFrame(index=origin_months)
    out["target_month_sin"] = np.sin(2 * np.pi * targets.month / 12.0)
    out["target_month_cos"] = np.cos(2 * np.pi * targets.month / 12.0)
    for col in ("working_days", "weekend_days", "holidays", "diwali_month"):
        out[f"target_{col}"] = cal[col].to_numpy()
    out["target_days_in_month"] = targets.days_in_month.to_numpy()
    return out


def make_supervised(features: pd.DataFrame, target: pd.Series, horizon: int) -> pd.DataFrame:
    """Pair features known at origin t with the target observed at t+h."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    target = pd.Series(np.asarray(target, dtype=float), index=features.index, name="target")
    result = features.copy()
    result["target"] = target.shift(-horizon)
    result["target_month"] = pd.Series(features.index, index=features.index).shift(-horizon)
    return result.dropna(subset=["target", "target_month"])


def training_rows_available_by(supervised: pd.DataFrame, origin_month: pd.Timestamp,
                                target_release_lag_months: int = 0) -> pd.DataFrame:
    """Only include supervised labels already released at the forecast origin."""
    if type(target_release_lag_months) is not int or target_release_lag_months < 0:
        raise ValueError("target_release_lag_months must be a non-negative integer")
    cutoff = pd.Timestamp(origin_month) - pd.DateOffset(months=target_release_lag_months)
    return supervised.loc[supervised["target_month"] <= cutoff]


def extend_months(df: pd.DataFrame, extra_months: int) -> pd.DataFrame:
    """Append empty future months so origin-based code can forecast past the data."""
    if extra_months <= 0:
        return df.copy()
    last = pd.Timestamp(pd.to_datetime(df["month"]).max())
    future = pd.DataFrame({"month": pd.date_range(last + pd.DateOffset(months=1), periods=extra_months, freq="MS")})
    return pd.concat([df, future], ignore_index=True)
