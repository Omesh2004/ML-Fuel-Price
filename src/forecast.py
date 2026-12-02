"""Future forecasts (report Table 12) and driver scenarios from the selected models."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .demand import DemandForecaster
from .price_stage import PriceForecaster, _ridge

LAG0_COLUMNS = ("retail_price_inr_litre", "central_excise_inr_litre", "delhi_vat_rate_pct")


def nowcast_frame(df: pd.DataFrame, origin_month: pd.Timestamp) -> pd.DataFrame:
    """Add the demand-forecast origin month if it is past the data.

    Same-month (lag-0) administered series such as the Delhi price and tax
    rates are carried forward one month (persistence nowcast); everything else
    is left missing and is handled by the release-lag shifts.
    """
    out = df.copy()
    last = pd.Timestamp(pd.to_datetime(out["month"]).max())
    if origin_month > last:
        row = {"month": origin_month}
        for col in LAG0_COLUMNS:
            if col in out:
                row[col] = pd.to_numeric(out[col], errors="coerce").ffill().iloc[-1]
        out = pd.concat([out, pd.DataFrame([row])], ignore_index=True)
    return out


def empirical_interval(forecasts: pd.DataFrame, model: str, horizon: int, coverage: float = 0.8) -> tuple[float, float, int]:
    """Quantiles of log(actual / prediction) for one model and horizon (multiplicative band)."""
    part = forecasts[(forecasts["model"] == model) & (forecasts["horizon"] == horizon)]
    ratio = np.log(part["actual"] / part["prediction"]).replace([np.inf, -np.inf], np.nan).dropna()
    if len(ratio) < 8:
        return np.nan, np.nan, int(len(ratio))
    a = (1 - coverage) / 2
    return float(ratio.quantile(a)), float(ratio.quantile(1 - a)), int(len(ratio))


def future_forecasts(fc_kwargs: dict, df: pd.DataFrame, horizons, demand_selected: dict[int, str],
                     price_selected: dict[int, str], demand_forecasts: pd.DataFrame,
                     price_forecasts: pd.DataFrame, price_kwargs: dict,
                     demand_oof: dict[int, pd.Series]) -> tuple[pd.DataFrame, DemandForecaster, PriceForecaster]:
    """Forecast from the latest origin with the development-selected models.

    ``demand_oof`` holds the historical out-of-fold demand forecasts used to
    train B3/B4; the value at the live price origin is (re)computed here.
    """
    lag = int(fc_kwargs.get("target_release_lag_months", 1))
    months = pd.DatetimeIndex(pd.to_datetime(df["month"]))
    last_demand = int(np.flatnonzero(pd.to_numeric(df["demand_tmt"], errors="coerce").notna())[-1])
    last_price = int(np.flatnonzero(pd.to_numeric(df["retail_price_inr_litre"], errors="coerce").notna())[-1])
    demand_origin_month = months[last_demand] + pd.DateOffset(months=lag)
    data = nowcast_frame(df, demand_origin_month)
    fc = DemandForecaster(data, extra_months=max(horizons) + lag + 1, **fc_kwargs)
    d_origin = int(np.flatnonzero(fc.months == demand_origin_month)[0])
    rows = []
    for h in horizons:
        model = demand_selected[h]
        pred = fc.predict(model, h, d_origin)
        lo, hi, n = empirical_interval(demand_forecasts, model, h)
        rows.append({"stage": "demand", "horizon": h, "origin_month": fc.months[d_origin].strftime("%Y-%m"),
                     "target_month": fc.months[d_origin + h].strftime("%Y-%m"), "model": model,
                     "unit": "thousand tonnes", "forecast": pred,
                     "lower_80": pred * np.exp(lo), "upper_80": pred * np.exp(hi), "interval_basis_n": n,
                     "latest_observed_value": float(fc.demand.iloc[last_demand])})
    # Price origin: last complete price month; demand known through origin - lag.
    p_origin = last_price
    live_demand = {}
    for h in horizons:
        series = demand_oof[h].reindex(fc.months).copy()
        series.iloc[p_origin] = fc.predict(demand_selected[h], h, p_origin)
        live_demand[h] = series
    # The price stage must not see the nowcast row, so it uses the original data
    # extended with empty future months.
    from .features import extend_months
    pf = PriceForecaster(extend_months(df, max(horizons) + 1), demand_forecasts=live_demand, **price_kwargs)
    for h in horizons:
        model = price_selected.get(h, "B0_no_change")
        out = pf.predict(model, h, p_origin)
        pred = out.get("prediction", np.nan)
        lo, hi, n = empirical_interval(price_forecasts, model, h)
        rows.append({"stage": "price", "horizon": h, "origin_month": pf.months[p_origin].strftime("%Y-%m"),
                     "target_month": pf.months[p_origin + h].strftime("%Y-%m"), "model": model,
                     "unit": "INR per litre (Delhi)", "forecast": pred,
                     "lower_80": pred * np.exp(lo) if np.isfinite(lo) else np.nan,
                     "upper_80": pred * np.exp(hi) if np.isfinite(hi) else np.nan, "interval_basis_n": n,
                     "latest_observed_value": float(pf.price.iloc[last_price])})
    return pd.DataFrame(rows), fc, pf


def price_scenarios(pf: PriceForecaster, origin_pos: int, horizons, shocks=(-0.2, 0.0, 0.2)) -> pd.DataFrame:
    """B2 market model under crude/FOB price shocks at the origin (scenario-conditional)."""
    rows = []
    for h in horizons:
        X = pf.design(h, False)
        pos = pf.train_positions(h, origin_pos)
        if len(pos) < pf.min_train_rows:
            continue
        est = _ridge(pf.alpha.get(h, 30.0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(X.iloc[pos], pf.target(h).iloc[pos])
        _, gamma, _ = pf._calibrated(h, origin_pos, False)
        current = float(pf.price.iloc[origin_pos])
        for shock in shocks:
            row = X.iloc[[origin_pos]].copy()
            for col in row.columns:
                if col.startswith(("log_crude_inr", "log_fob_inr")) or col.startswith(("crude_inr_bbl_log_change", "fob_inr_bbl_log_change")):
                    row[col] = row[col] + np.log1p(shock)
            raw = float(est.predict(row)[0])
            rows.append({"stage": "price", "scenario": f"crude and FOB {shock:+.0%} at origin", "horizon": h,
                         "model": "B2_market_ridge", "forecast": current * float(np.exp(np.clip(gamma * raw, -0.5, 0.5))),
                         "raw_forecast_without_shrinkage": current * float(np.exp(np.clip(raw, -0.5, 0.5))),
                         "shrinkage_gamma": gamma})
    return pd.DataFrame(rows)


def demand_scenarios(fc: DemandForecaster, origin_pos: int, horizons, growth_shifts=(-0.02, 0.0, 0.02)) -> pd.DataFrame:
    """Hybrid demand under alternative annual petrol-fleet growth (scenario-conditional)."""
    rows = []
    for h in horizons:
        base = fc.predict("hybrid_forecast_fleet", h, origin_pos)
        for shift in growth_shifts:
            rows.append({"stage": "demand", "scenario": f"petrol-fleet growth {shift:+.0%} per year vs trend",
                         "horizon": h, "model": "hybrid_forecast_fleet",
                         "forecast": base * (1 + shift) ** (h / 12.0) if np.isfinite(base) else np.nan})
    return pd.DataFrame(rows)
