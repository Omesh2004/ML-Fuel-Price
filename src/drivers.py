"""Explanatory-variable (driver) construction for the demand and price stages.

Two kinds of driver data are produced, and every value carries a
``<column>_source_status`` label so the two can never be confused:

* External / derived (status does NOT start with ``SYNTHETIC``):
  FRED USD/INR (fills the RBI archive gap), OECD MEI India IIP rebased to
  2011-12 = 100, the all-India IMD monthly rainfall table, and calendar
  variables computed from the Gregorian calendar and gazetted holidays.
* Synthetic best estimates (status starts with ``SYNTHETIC``): values that are
  not available from an official machine-readable source in this repository.
  They are deterministic, anchored on published annual/approximate figures or
  fitted to the observed overlap, and are designed to be approximately right in
  level, trend and seasonality.  They must be disclosed as estimates in any
  report, and ``use_synthetic_drivers: false`` in the config removes them.
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

SYNTHETIC_PREFIX = "SYNTHETIC"

# --------------------------------------------------------------------------
# Calendar (derived, known in advance)
# --------------------------------------------------------------------------
DIWALI = ["2011-10-26", "2012-11-13", "2013-11-03", "2014-10-23", "2015-11-11",
          "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14",
          "2021-11-04", "2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20",
          "2026-11-08", "2027-10-29", "2028-10-17"]
HOLI = ["2011-03-20", "2012-03-08", "2013-03-27", "2014-03-17", "2015-03-06",
        "2016-03-24", "2017-03-13", "2018-03-02", "2019-03-21", "2020-03-10",
        "2021-03-29", "2022-03-18", "2023-03-08", "2024-03-25", "2025-03-14",
        "2026-03-04", "2027-03-22", "2028-03-11"]
FIXED_HOLIDAYS = [(1, 26), (8, 15), (10, 2), (12, 25)]  # Republic, Independence, Gandhi Jayanti, Christmas


def holiday_dates(start_year: int, end_year: int) -> pd.DatetimeIndex:
    dates = [pd.Timestamp(year, m, d) for year in range(start_year, end_year + 1) for m, d in FIXED_HOLIDAYS]
    dates += [pd.Timestamp(x) for x in DIWALI + HOLI if start_year <= int(x[:4]) <= end_year]
    return pd.DatetimeIndex(sorted(set(dates)))


def calendar_features(months: pd.DatetimeIndex) -> pd.DataFrame:
    """Working days, weekend days, gazetted holidays and Diwali month."""
    months = pd.DatetimeIndex(months).to_period("M").to_timestamp()
    hol = holiday_dates(months.min().year, months.max().year)
    diwali_months = {pd.Timestamp(x).to_period("M") for x in DIWALI}
    rows = []
    for m in months:
        days = pd.date_range(m, m + pd.offsets.MonthEnd(0), freq="D")
        weekday = days.dayofweek < 5
        is_hol = days.isin(hol)
        rows.append({
            "month": m,
            "working_days": int((weekday & ~is_hol).sum()),
            "weekend_days": int((~weekday).sum()),
            "holidays": int(is_hol.sum()),
            "diwali_month": int(m.to_period("M") in diwali_months),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Step schedules (tax policy) -> calendar-day weighted monthly means
# --------------------------------------------------------------------------
# Total central excise duty on petrol (INR/litre), effective dates.  Approximate
# reconstruction from public notifications and press coverage; not an official
# machine-readable series, hence labelled synthetic.
EXCISE_SCHEDULE = [
    ("2010-02-27", 14.35), ("2012-03-17", 9.48), ("2014-11-12", 10.98),
    ("2014-12-02", 13.23), ("2015-01-16", 17.46), ("2015-11-07", 19.06),
    ("2015-12-16", 19.36), ("2016-01-02", 19.73), ("2016-01-16", 20.48),
    ("2016-01-31", 21.48), ("2017-10-04", 19.48), ("2018-10-05", 17.98),
    ("2019-07-06", 19.98), ("2020-03-14", 22.98), ("2020-05-06", 32.98),
    ("2021-11-04", 27.90), ("2022-05-22", 19.90), ("2025-04-08", 21.90),
]
# Delhi VAT on petrol (%).  The 19.40% end value matches the PPAC 12.08.2026
# snapshot in data/raw/delhi_tax_rate_snapshot.csv.
VAT_SCHEDULE = [
    ("2010-01-01", 20.0), ("2015-07-01", 25.0), ("2016-02-04", 27.0),
    ("2020-05-05", 30.0), ("2021-12-02", 19.40),
]


def schedule_monthly_mean(schedule: list[tuple[str, float]], months: pd.DatetimeIndex) -> pd.Series:
    events = pd.Series([v for _, v in schedule], index=pd.DatetimeIndex([d for d, _ in schedule]))
    start, end = pd.DatetimeIndex(months).min(), pd.DatetimeIndex(months).max() + pd.offsets.MonthEnd(0)
    days = pd.date_range(start, end, freq="D")
    daily = events.reindex(events.index.union(days)).ffill().reindex(days)
    return daily.groupby(daily.index.to_period("M")).mean().reindex(pd.DatetimeIndex(months).to_period("M")).set_axis(months)


def schedule_change_months(schedule: list[tuple[str, float]], months: pd.DatetimeIndex) -> pd.Series:
    changed = {pd.Timestamp(d).to_period("M") for d, _ in schedule}
    return pd.Series([int(m.to_period("M") in changed) for m in months], index=months)


# --------------------------------------------------------------------------
# External observed sources
# --------------------------------------------------------------------------
def read_fred_monthly(path: str | Path) -> pd.Series:
    frame = pd.read_csv(path)
    frame.columns = ["month", "value"]
    frame["month"] = pd.to_datetime(frame["month"]).dt.to_period("M").dt.to_timestamp()
    return pd.to_numeric(frame.set_index("month")["value"], errors="coerce").dropna()


def rebase_to_fiscal_year(series: pd.Series, fy_start: str = "2011-04-01") -> pd.Series:
    base = series.loc[pd.Timestamp(fy_start):pd.Timestamp(fy_start) + pd.DateOffset(months=11)]
    if len(base) != 12:
        raise ValueError("Base fiscal year is not fully covered; cannot rebase.")
    return series * 100.0 / float(base.mean())


MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def parse_imd_rainfall_table(path: str | Path) -> pd.Series:
    """Parse the pasted all-India IMD monthly rainfall markdown table (mm)."""
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not cells or not re.fullmatch(r"\d{4}", cells[0]):
            continue
        year = int(cells[0])
        for i, _ in enumerate(MONTH_NAMES):
            if i + 1 < len(cells) and cells[i + 1] not in ("", "-"):
                values[pd.Timestamp(year, i + 1, 1)] = float(cells[i + 1])
    if not values:
        raise ValueError(f"No rainfall rows parsed from {path}")
    return pd.Series(values).sort_index()


# --------------------------------------------------------------------------
# Synthetic best-estimate drivers
# --------------------------------------------------------------------------
# Real GDP at constant 2011-12 prices, INR lakh crore, by fiscal year (FY ends March).
# FY12-FY25 follow published MoSPI aggregates (rounded); FY26-FY27 are projections.
REAL_GDP_FY = {2012: 87.36, 2013: 92.13, 2014: 98.01, 2015: 105.27, 2016: 113.69,
               2017: 123.08, 2018: 131.44, 2019: 139.93, 2020: 145.35, 2021: 136.87,
               2022: 150.22, 2023: 160.71, 2024: 173.82, 2025: 184.88, 2026: 198.56,
               2027: 212.46}
GDP_QUARTER_SHARE = np.array([0.2405, 0.2435, 0.2520, 0.2640])
# Year-on-year quarterly growth overrides for the COVID shock and rebound.
GDP_QUARTER_YOY = {2021: [-0.239, -0.066, 0.007, 0.025], 2022: [0.201, 0.084, 0.054, 0.041]}

# Domestic sales, millions per fiscal year (SIAM-style aggregates, rounded; FY26-27 projected).
TWO_WHEELER_FY = {2012: 13.41, 2013: 13.80, 2014: 14.81, 2015: 15.98, 2016: 16.46, 2017: 17.59,
                  2018: 20.19, 2019: 21.18, 2020: 17.42, 2021: 15.12, 2022: 13.47, 2023: 15.86,
                  2024: 17.97, 2025: 19.61, 2026: 20.50, 2027: 21.00}
PASSENGER_VEHICLE_FY = {2012: 2.63, 2013: 2.69, 2014: 2.50, 2015: 2.60, 2016: 2.79, 2017: 3.05,
                        2018: 3.29, 2019: 3.38, 2020: 2.77, 2021: 2.71, 2022: 3.07, 2023: 3.89,
                        2024: 4.22, 2025: 4.30, 2026: 4.45, 2027: 4.60}
# Share of petrol among new passenger vehicles (rest diesel/CNG/EV), anchor years.
PV_PETROL_SHARE = {2012: 0.50, 2016: 0.55, 2020: 0.72, 2023: 0.70, 2027: 0.66}
# EV share of all new registrations (%), by fiscal year (Vahan-style, approximate).
EV_SHARE_FY = {2012: 0.10, 2013: 0.10, 2014: 0.10, 2015: 0.15, 2016: 0.20, 2017: 0.25,
               2018: 0.30, 2019: 0.60, 2020: 0.80, 2021: 1.30, 2022: 2.00, 2023: 4.70,
               2024: 6.40, 2025: 7.50, 2026: 8.00, 2027: 8.60}
# All-India mean monthly surface air temperature climatology (deg C).
TEMPERATURE_CLIMATOLOGY = [17.9, 20.3, 24.4, 28.1, 30.4, 29.8, 28.0, 27.4, 27.0, 25.3, 21.8, 18.7]
FLEET_START_VEHICLES = 92_000_000  # effective active petrol fleet, April 2011
FLEET_MONTHLY_DEREGISTRATION = 0.006  # ~7% a year of the stock leaves active use


def fiscal_year(month: pd.Timestamp) -> int:
    return month.year + 1 if month.month >= 4 else month.year


def _interpolate_fy_anchor(anchors: dict[int, float], months: pd.DatetimeIndex) -> pd.Series:
    """Linear interpolation between fiscal-year mid-points (October), flat outside."""
    x = np.array([pd.Timestamp(fy - 1, 10, 1).value for fy in anchors], dtype=float)
    y = np.array(list(anchors.values()), dtype=float)
    return pd.Series(np.interp(months.asi8.astype(float), x, y), index=months)


def synthetic_real_gdp(months: pd.DatetimeIndex) -> pd.Series:
    """Quarterly real GDP (INR crore) held constant within each quarter."""
    quarters: dict[tuple[int, int], float] = {}
    for fy in sorted(REAL_GDP_FY):
        if fy in GDP_QUARTER_YOY:
            for q, g in enumerate(GDP_QUARTER_YOY[fy]):
                quarters[(fy, q)] = quarters[(fy - 1, q)] * (1 + g)
        else:
            for q in range(4):
                quarters[(fy, q)] = REAL_GDP_FY[fy] * GDP_QUARTER_SHARE[q] / GDP_QUARTER_SHARE.sum()
    values = []
    for m in months:
        fy = fiscal_year(m)
        q = ((m.month - 4) % 12) // 3
        values.append(quarters.get((fy, q), np.nan) * 1e5)
    return pd.Series(values, index=months)


def seasonal_profile(registrations: pd.Series, start: str, end: str) -> pd.Series:
    """Calendar-month share of fiscal-year registrations from a reliable window."""
    window = registrations.loc[start:end]
    fy = window.index.map(fiscal_year)
    ratio = window / window.groupby(fy).transform("mean")
    return ratio.groupby(ratio.index.month).mean()


def synthetic_registrations(months: pd.DatetimeIndex, vahan: pd.Series | None) -> pd.DataFrame:
    """Monthly petrol-relevant new registrations (2W + PV), in vehicles."""
    months = pd.DatetimeIndex(months)
    if vahan is not None and vahan.loc["2022-04":"2025-03"].notna().sum() == 36:
        profile = seasonal_profile(vahan, "2022-04-01", "2025-03-01")
    else:
        profile = pd.Series(1.0, index=range(1, 13))
    ev = _interpolate_fy_anchor(EV_SHARE_FY, months) / 100.0
    pv_share = _interpolate_fy_anchor({fy: v for fy, v in PV_PETROL_SHARE.items()}, months)
    rows = []
    for m in months:
        fy = fiscal_year(m)
        two_w = TWO_WHEELER_FY.get(fy, np.nan) * 1e6 / 12
        pv = PASSENGER_VEHICLE_FY.get(fy, np.nan) * 1e6 / 12
        factor = float(profile.loc[m.month])
        # Covid fiscal years: use that year's own Vahan shape (lockdown months).
        if vahan is not None and fy in (2021, 2022) and np.isfinite(vahan.get(m, np.nan)):
            fy_months = [x for x in vahan.index if fiscal_year(x) == fy]
            factor = float(vahan.loc[m] / vahan.loc[fy_months].mean())
        rows.append({"month": m, "two_wheeler": two_w * factor, "passenger_vehicle": pv * factor})
    out = pd.DataFrame(rows).set_index("month")
    out["vehicle_registrations"] = out.sum(axis=1)
    out["petrol_registrations"] = (out["two_wheeler"] * (1 - ev)
                                   + out["passenger_vehicle"] * pv_share * (1 - 0.3 * ev))
    out["ev_share"] = ev * 100
    return out


def synthetic_petrol_fleet(petrol_registrations: pd.Series,
                           start_stock: float = FLEET_START_VEHICLES,
                           monthly_deregistration: float = FLEET_MONTHLY_DEREGISTRATION) -> pd.Series:
    """Perpetual-inventory petrol fleet: N(t) = N(t-1)(1 - delta) + new petrol vehicles."""
    if not 0 <= monthly_deregistration < 1:
        raise ValueError("monthly_deregistration must be in [0, 1)")
    stock, values = float(start_stock), []
    for new in petrol_registrations.to_numpy(float):
        stock = stock * (1 - monthly_deregistration) + (new if np.isfinite(new) else 0.0)
        values.append(stock)
    return pd.Series(values, index=petrol_registrations.index)


def fob_from_crude(crude_usd: pd.Series, fob_usd: pd.Series) -> tuple[pd.Series, dict]:
    """Log-log regression of refined petrol FOB on Indian-basket crude (observed overlap)."""
    both = pd.concat([crude_usd, fob_usd], axis=1, keys=["crude", "fob"]).dropna()
    if len(both) < 24:
        raise ValueError("Need at least 24 overlapping crude/FOB months.")
    slope, intercept = np.polyfit(np.log(both.crude), np.log(both.fob), 1)
    fitted = np.exp(intercept + slope * np.log(both.crude))
    mape = float(np.mean(np.abs(fitted - both.fob) / both.fob) * 100)
    prediction = np.exp(intercept + slope * np.log(crude_usd))
    return prediction, {"slope": float(slope), "intercept": float(intercept),
                        "overlap_months": int(len(both)), "in_sample_mape_pct": mape}


def extend_seasonal_growth(series: pd.Series, months: pd.DatetimeIndex, lookback: int = 24) -> pd.Series:
    """Extend a monthly index past its last observation: same month last year x median YoY growth."""
    out = series.reindex(months.union(series.index)).copy()
    observed = series.dropna()
    yoy = (observed / observed.shift(12, freq="MS")).dropna().tail(lookback)
    growth = float(yoy.median()) if len(yoy) else 1.0
    for m in out.index:
        if m > observed.index.max() and not np.isfinite(out.get(m, np.nan)):
            out.loc[m] = out.loc[m - pd.DateOffset(years=1)] * growth
    return out.reindex(months)


def build_driver_patches(master: pd.DataFrame, *, fred_fx_path: str | Path,
                         oecd_iip_path: str | Path, rainfall_table_path: str | Path,
                         ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (external_observed_patch, synthetic_patch, notes).

    Patches only contain values for months where the master is missing that
    column, so they never conflict with already-observed source values.
    """
    months = pd.DatetimeIndex(pd.to_datetime(master["month"]))
    m = master.set_index(months)
    notes: dict = {}

    def missing(col: str) -> pd.Series:
        if col not in m:
            return pd.Series(True, index=months)
        return pd.to_numeric(m[col], errors="coerce").isna()

    ext = pd.DataFrame({"month": months}).set_index("month")
    syn = pd.DataFrame({"month": months}).set_index("month")

    def put(frame, col, values, mask, status):
        values = pd.Series(values, index=months).where(mask)
        frame[col] = values
        frame[f"{col}_source_status"] = pd.Series(status, index=months).where(values.notna())

    # --- External observed / derived ------------------------------------
    fx = read_fred_monthly(fred_fx_path).reindex(months)
    put(ext, "usd_inr", fx, missing("usd_inr"),
        "OBSERVED_FRED_EXINUS_MONTHLY_MEAN_FILLS_RBI_ARCHIVE_GAP")
    notes["usd_inr_fred_months_filled"] = int(ext["usd_inr"].notna().sum())

    iip_obs = rebase_to_fiscal_year(read_fred_monthly(oecd_iip_path))
    put(ext, "iip_index", iip_obs.reindex(months), missing("iip_index"),
        "OBSERVED_OECD_MEI_INDIA_IIP_REBASED_FY2011_12_EQ_100")
    notes["iip_observed_last_month"] = iip_obs.index.max().strftime("%Y-%m")

    rain = parse_imd_rainfall_table(rainfall_table_path)
    put(ext, "rainfall_mm", rain.reindex(months), missing("rainfall_mm"),
        "USER_SUPPLIED_IMD_ALL_INDIA_TABLE_UNVERIFIED")

    cal = calendar_features(months).set_index("month")
    for col in cal.columns:
        put(ext, col, cal[col], missing(col), "DERIVED_CALENDAR")
    put(ext, "tax_change_month",
        (schedule_change_months(EXCISE_SCHEDULE, months) | schedule_change_months(VAT_SCHEDULE, months)),
        missing("tax_change_month"), "DERIVED_FROM_APPROX_TAX_SCHEDULE")

    # --- Synthetic best estimates ---------------------------------------
    crude = pd.to_numeric(m.get("crude_usd_bbl"), errors="coerce")
    fob_obs = pd.to_numeric(m.get("petrol_fob_usd_bbl"), errors="coerce") if "petrol_fob_usd_bbl" in m else pd.Series(np.nan, index=months)
    fob_hat, fob_fit = fob_from_crude(crude, fob_obs)
    put(syn, "petrol_fob_usd_bbl", fob_hat, missing("petrol_fob_usd_bbl"),
        "SYNTHETIC_FOB_FROM_LOGLOG_CRUDE_REGRESSION")
    notes["fob_regression"] = fob_fit

    put(syn, "central_excise_inr_litre", schedule_monthly_mean(EXCISE_SCHEDULE, months),
        missing("central_excise_inr_litre"), "SYNTHETIC_APPROX_EXCISE_EFFECTIVE_DATE_SCHEDULE")
    put(syn, "delhi_vat_rate_pct", schedule_monthly_mean(VAT_SCHEDULE, months),
        missing("delhi_vat_rate_pct"), "SYNTHETIC_APPROX_DELHI_VAT_EFFECTIVE_DATE_SCHEDULE")

    iip_full = extend_seasonal_growth(iip_obs, months)
    iip_gap = missing("iip_index") & ext["iip_index"].isna()
    put(syn, "iip_index", iip_full, iip_gap, "SYNTHETIC_IIP_SEASONAL_MEDIAN_YOY_EXTENSION")

    put(syn, "gdp_real", synthetic_real_gdp(months), missing("gdp_real"),
        "SYNTHETIC_QUARTERLY_GDP_FROM_ANNUAL_CONSTANT_PRICE_AGGREGATES")

    rain_clim = rain.loc["1996":"2025"]
    clim = rain_clim.groupby(rain_clim.index.month).mean()
    rain_gap = missing("rainfall_mm") & ext["rainfall_mm"].isna()
    put(syn, "rainfall_mm", pd.Series([clim[x.month] for x in months], index=months), rain_gap,
        "SYNTHETIC_IMD_1996_2025_MONTHLY_CLIMATOLOGY")

    years = (months.year + (months.month - 1) / 12.0) - 2011
    temperature = np.array([TEMPERATURE_CLIMATOLOGY[x.month - 1] for x in months]) + 0.015 * years
    put(syn, "temperature_c", temperature, missing("temperature_c"),
        "SYNTHETIC_ALL_INDIA_TEMPERATURE_CLIMATOLOGY_PLUS_TREND")

    vahan = None
    if "vehicle_count_user_supplied_unverified" in m:
        vahan = pd.to_numeric(m["vehicle_count_user_supplied_unverified"], errors="coerce")
    reg = synthetic_registrations(months, vahan)
    put(syn, "ev_share", reg["ev_share"], missing("ev_share"), "SYNTHETIC_EV_SHARE_FY_ANCHOR_INTERPOLATION")
    put(syn, "vehicle_registrations", reg["vehicle_registrations"], missing("vehicle_registrations"),
        "SYNTHETIC_2W_PV_REGISTRATIONS_FY_TOTALS_X_VAHAN_SEASONALITY")
    fleet = synthetic_petrol_fleet(reg["petrol_registrations"])
    put(syn, "petrol_fleet_vehicles", fleet, missing("petrol_fleet_vehicles"),
        "SYNTHETIC_PERPETUAL_INVENTORY_PETROL_FLEET")

    if "demand_tmt" in m:
        litres = pd.to_numeric(m["demand_tmt"], errors="coerce") * 1e6 / 0.745
        intensity = (litres / fleet).dropna()
        notes["implied_intensity_litres_per_vehicle_month"] = {
            "first": round(float(intensity.iloc[0]), 2), "last": round(float(intensity.iloc[-1]), 2),
            "min": round(float(intensity.min()), 2), "max": round(float(intensity.max()), 2)}

    def finish(frame):
        frame = frame.loc[frame.drop(columns=[c for c in frame if c.endswith("_source_status")]).notna().any(axis=1)]
        frame = frame.loc[:, frame.notna().any(axis=0)]
        return frame.reset_index().assign(month=lambda d: d["month"].dt.strftime("%Y-%m-%d"))

    return finish(ext), finish(syn), notes


def is_synthetic_status(status) -> bool:
    return isinstance(status, str) and status.startswith(SYNTHETIC_PREFIX)
