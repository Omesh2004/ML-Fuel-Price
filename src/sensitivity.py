"""Sensitivity analyses (report Section 7.2), evaluated on the test window.

These are robustness checks, not model selection: the selected models are
already fixed on the development window before any of these run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .demand import DemandForecaster, evaluate_demand
from .drivers import synthetic_petrol_fleet, synthetic_registrations
from .evaluation import metric_row
from .features import COVID_END, COVID_START, SYNTHETIC_DRIVER_SERIES
from .price_stage import PriceForecaster, evaluate_price


def _score(forecasts: pd.DataFrame, analysis: str, setting: str) -> list[dict]:
    rows = []
    for (h, model), part in forecasts.groupby(["horizon", "model"]):
        m = metric_row(part["actual"], part["prediction"], np.nan)
        rows.append({"analysis": analysis, "setting": setting, "horizon": h, "model": model,
                     "n": m["n"], "mae": m["mae"], "mape_pct": m["mape_pct"], "bias_pct": m["bias_pct"]})
    return rows


def run_sensitivity(df: pd.DataFrame, fc_kwargs: dict, test_window: tuple[int, int],
                    price_kwargs: dict, demand_oof: dict, progress=None) -> pd.DataFrame:
    rows: list[dict] = []
    windows = {"test": test_window}
    say = progress or (lambda *_: None)

    # 1. Sample start, COVID treatment and synthetic drivers for the linear direct model.
    say("sensitivity: demand training sample")
    settings = {
        "baseline (all history, all drivers)": {},
        "COVID-19 months excluded from training": {
            "training_filter": lambda t: ~((t >= COVID_START) & (t <= COVID_END))},
        "training starts 2013-04": {"training_filter": lambda t: t >= pd.Timestamp("2013-04-01")},
        "synthetic drivers excluded from features": {"drop_series": set(SYNTHETIC_DRIVER_SERIES)},
    }
    for label, extra in settings.items():
        fc = DemandForecaster(df, **{**fc_kwargs, **extra})
        rows += _score(evaluate_demand(fc, windows, ["mlr_ridge", "hybrid_forecast_fleet"]), "demand sample / drivers", label)

    # 2. Fleet deregistration assumption (hybrid model).
    say("sensitivity: fleet deregistration")
    months = pd.DatetimeIndex(pd.to_datetime(df["month"]))
    vahan = pd.to_numeric(df.get("vehicle_count_user_supplied_unverified"), errors="coerce") if "vehicle_count_user_supplied_unverified" in df else None
    if vahan is not None:
        vahan = pd.Series(vahan.to_numpy(float), index=months)
    reg = synthetic_registrations(months, vahan)
    for rate in (0.004, 0.006, 0.008):
        alt = df.copy()
        alt["petrol_fleet_vehicles"] = synthetic_petrol_fleet(reg["petrol_registrations"], monthly_deregistration=rate).to_numpy()
        fc = DemandForecaster(alt, **fc_kwargs)
        rows += _score(evaluate_demand(fc, windows, ["hybrid_forecast_fleet"]), "fleet deregistration",
                       f"{rate * 100:.1f}% of stock per month")

    # 3. Density used for TMT <-> litres (hybrid): forecast is invariant by construction.
    say("sensitivity: density")
    from .hybrid import hybrid_predict
    fc = DemandForecaster(df, **fc_kwargs)
    for density in (0.720, 0.745, 0.775):
        preds = []
        for h in fc.horizons:
            for target in range(*test_window):
                origin = target - h
                p = hybrid_predict(fc, "hybrid_forecast_fleet", h, origin, origin, density=density)
                if np.isfinite(p):
                    preds.append({"horizon": h, "model": "hybrid_forecast_fleet",
                                  "actual": fc.demand.iloc[target], "prediction": p})
        rows += _score(pd.DataFrame(preds), "density (kg/litre)", f"{density:.3f}")

    # 4. beta_D in the demand-index price baseline (Eq. 8).
    say("sensitivity: beta_D")
    for beta in (0.0, 0.25, 0.5, 1.0):
        pf = PriceForecaster(df, demand_forecasts=demand_oof, beta_d_override=beta, **price_kwargs)
        rows += _score(evaluate_price(pf, windows, ["B3_demand_index"]), "beta_D (price Eq. 8)", f"beta_D = {beta}")
    return pd.DataFrame(rows)
