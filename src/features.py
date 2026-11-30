from __future__ import annotations

import numpy as np
import pandas as pd

# Conservative publication-lag assumptions for sources whose observation month
# is not necessarily available to an analyst at that month's close. Replace
# these with row-level publication timestamps when point-in-time vintages exist.
DEFAULT_RELEASE_LAGS_MONTHS = {
    "demand_tmt": 1,   # PPAC monthly demand is published after the observation month.
    "iip_index": 2,    # conservative lag for monthly IIP releases.
    "gdp_real": 2,      # conservative lag; quarterly values should be carried forward by release date.
    "petrol_fob_usd_bbl": 1,  # monthly product-price average is published after month-end.
    "petrol_fleet_vehicles": 1,  # conservative until VAHAN/stock release dates are stored.
}

FEATURE_SERIES = [
    "demand_tmt", "retail_price_inr_litre", "petrol_fleet_vehicles", "iip_index",
    "gdp_real", "crude_inr_bbl", "crude_usd_bbl", "usd_inr", "petrol_fob_usd_bbl",
    "central_excise_inr_litre", "delhi_vat_rate_pct", "tax_inr_litre",
    "rainfall_mm", "temperature_c", "ev_share", "working_days", "holidays",
]
LAG_SERIES = set(FEATURE_SERIES) - {"rainfall_mm", "temperature_c", "working_days", "holidays"}


def build_feature_frame(
    df: pd.DataFrame,
    release_lags_months: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Build features available at each month-end forecast origin.

    Known-late series are shifted by conservative publication lags before any
    lags, differences or rolling statistics are computed. This reduces obvious
    look-ahead, but is not a substitute for point-in-time source vintages.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(df["month"]), name="month")
    release_lags = DEFAULT_RELEASE_LAGS_MONTHS.copy()
    if release_lags_months:
        for key, value in release_lags_months.items():
            if int(value) < 0:
                raise ValueError(f"Release lag for {key} cannot be negative.")
            release_lags[key] = int(value)
    columns: dict[str, np.ndarray] = {}

    for col in FEATURE_SERIES:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if not s.notna().any():
            continue
        release_lag = int(release_lags.get(col, 0))
        if release_lag:
            s = s.shift(release_lag)
        columns[f"{col}_t"] = s.to_numpy()

        if col in LAG_SERIES:
            for lag in (1, 2, 3, 6, 12):
                columns[f"{col}_lag_{lag}"] = s.shift(lag).to_numpy()

        if col in {
            "demand_tmt", "retail_price_inr_litre", "crude_inr_bbl", "crude_usd_bbl",
            "usd_inr", "petrol_fob_usd_bbl", "iip_index", "gdp_real",
        }:
            for period in (1, 3, 6, 12):
                columns[f"{col}_pct_change_{period}"] = s.pct_change(periods=period, fill_method=None).to_numpy()
                columns[f"{col}_diff_{period}"] = s.diff(periods=period).to_numpy()

        if col in {"demand_tmt", "retail_price_inr_litre", "crude_inr_bbl", "crude_usd_bbl", "petrol_fob_usd_bbl"}:
            for window in (3, 6, 12):
                columns[f"{col}_rolling_mean_{window}"] = s.rolling(window, min_periods=window).mean().to_numpy()
                columns[f"{col}_rolling_std_{window}"] = s.rolling(window, min_periods=window).std().to_numpy()

    month_num = idx.month.to_numpy()
    columns["month_sin"] = np.sin(2 * np.pi * month_num / 12.0)
    columns["month_cos"] = np.cos(2 * np.pi * month_num / 12.0)
    columns["time_index_years"] = np.arange(len(idx), dtype=float) / 12.0
    columns["covid_period"] = ((idx >= "2020-03-01") & (idx <= "2021-12-01")).astype(int)
    columns["daily_pricing_regime_post_2017_06"] = (idx >= "2017-06-01").astype(int)

    out = pd.DataFrame(columns, index=idx)
    out = out.loc[:, out.notna().any(axis=0)]
    return out.replace([np.inf, -np.inf], np.nan)


def make_supervised(features: pd.DataFrame, target: pd.Series, horizon: int) -> pd.DataFrame:
    """Pair information available at t with target observed at t+h."""
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    target = pd.Series(target.to_numpy(), index=features.index, name="target")
    result = features.copy()
    result["target"] = target.shift(-horizon)
    result["target_month"] = pd.Series(features.index, index=features.index).shift(-horizon)
    return result.dropna(subset=["target", "target_month"])


def training_rows_available_by(
    supervised: pd.DataFrame,
    origin_month: pd.Timestamp,
    target_release_lag_months: int = 0,
) -> pd.DataFrame:
    """Keep training labels that would have been published by the forecast origin.

    The target month is represented by month-start timestamps. A lag of one
    month means a target observed in January is not assumed available until
    February. Replace this conservative rule with row-level publication dates
    when source vintages are available.
    """
    if not isinstance(target_release_lag_months, int) or target_release_lag_months < 0:
        raise ValueError("target_release_lag_months must be a non-negative integer")
    cutoff = pd.Timestamp(origin_month) - pd.DateOffset(months=target_release_lag_months)
    return supervised.loc[supervised["target_month"] <= cutoff]
