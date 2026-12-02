from __future__ import annotations

import numpy as np
import pandas as pd


DEMAND_ESTIMATION_METHOD = "Monthly demand total distributed uniformly by calendar day"
PRICE_SOURCE_METHOD = (
    "Mean of daily Delhi IOC petrol prices; pre-2017 values expanded from official "
    "effective-date revisions"
)


def build_weekly_dataset(
    monthly: pd.DataFrame,
    daily_prices: pd.Series,
) -> pd.DataFrame:
    """Create Monday-Sunday weekly targets from monthly demand and daily prices."""
    required = {"month", "demand_tmt"}
    missing = required.difference(monthly.columns)
    if missing:
        raise ValueError(f"Monthly source is missing required columns: {sorted(missing)}")
    if monthly.empty:
        raise ValueError("Monthly source contains no rows.")

    demand_monthly = monthly.copy()
    demand_monthly["month"] = (
        pd.to_datetime(demand_monthly["month"], errors="raise")
        .dt.to_period("M").dt.to_timestamp()
    )
    if demand_monthly["month"].isna().any():
        raise ValueError("Monthly source contains a missing month key.")
    demand_monthly["demand_tmt"] = pd.to_numeric(
        demand_monthly["demand_tmt"], errors="coerce"
    )
    if demand_monthly["month"].duplicated().any():
        raise ValueError("Monthly source contains duplicate months.")
    demand_monthly = demand_monthly.sort_values("month").reset_index(drop=True)
    expected_months = pd.date_range(
        demand_monthly["month"].min(),
        demand_monthly["month"].max(),
        freq="MS",
    )
    if not pd.DatetimeIndex(demand_monthly["month"]).equals(expected_months):
        raise ValueError("Monthly source must have complete, consecutive calendar-month coverage.")
    if demand_monthly["demand_tmt"].isna().any() or (
        demand_monthly["demand_tmt"] <= 0
    ).any():
        raise ValueError("Monthly demand must be complete and positive to estimate weekly demand.")
    if not np.isfinite(demand_monthly["demand_tmt"].to_numpy(dtype=float)).all():
        raise ValueError("Monthly demand contains non-finite values.")

    prices = pd.to_numeric(daily_prices, errors="coerce").copy()
    prices.index = pd.DatetimeIndex(pd.to_datetime(prices.index, errors="raise")).normalize()
    prices = prices.sort_index()
    if prices.empty:
        raise ValueError("Daily price source contains no observations.")
    if prices.index.has_duplicates:
        raise ValueError("Daily price source contains duplicate dates.")
    if prices.isna().any() or (prices <= 0).any() or not np.isfinite(
        prices.to_numpy(dtype=float)
    ).all():
        raise ValueError("Daily prices must be complete, finite and positive.")
    expected_dates = pd.date_range(prices.index.min(), prices.index.max(), freq="D")
    if not prices.index.equals(expected_dates):
        raise ValueError("Daily price source must have complete, consecutive calendar-day coverage.")

    demand_records = []
    for row in demand_monthly.itertuples(index=False):
        month = row.month
        dates = pd.date_range(month, month + pd.offsets.MonthEnd(0), freq="D")
        per_day_demand = float(row.demand_tmt) / len(dates)
        status = getattr(row, "demand_source_status", None)
        for date in dates:
            demand_records.append((date, per_day_demand, status))
    demand_daily = pd.DataFrame(
        demand_records, columns=["date", "demand_tmt", "demand_source_status"]
    )
    demand_daily["week_start"] = (
        demand_daily["date"] - pd.to_timedelta(demand_daily["date"].dt.day_of_week, unit="D")
    )
    demand_weekly = demand_daily.groupby("week_start", sort=True).agg(
        demand_tmt=("demand_tmt", "sum"),
        demand_days_covered=("date", "nunique"),
        demand_source_statuses=(
            "demand_source_status",
            lambda values: ";".join(sorted({str(v) for v in values.dropna()})),
        ),
    )

    price_daily = prices.rename("retail_price_inr_litre").rename_axis("date").reset_index()
    price_daily["week_start"] = (
        price_daily["date"] - pd.to_timedelta(price_daily["date"].dt.day_of_week, unit="D")
    )
    price_weekly = price_daily.groupby("week_start", sort=True).agg(
        delhi_petrol_retail_price_inr_litre=("retail_price_inr_litre", "mean"),
        price_days_covered=("date", "nunique"),
    )

    weekly = demand_weekly.join(price_weekly, how="outer").reset_index()
    weekly["week_end"] = weekly["week_start"] + pd.Timedelta(days=6)
    weekly["demand_days_covered"] = weekly["demand_days_covered"].fillna(0).astype(int)
    weekly["price_days_covered"] = weekly["price_days_covered"].fillna(0).astype(int)
    weekly["demand_is_full_week"] = weekly["demand_days_covered"].eq(7)
    weekly["price_is_full_week"] = weekly["price_days_covered"].eq(7)
    weekly["demand_data_status"] = np.where(
        weekly["demand_days_covered"].gt(0),
        "ESTIMATED_FROM_MONTHLY_TOTALS",
        "NOT_AVAILABLE",
    )
    weekly["price_data_status"] = np.where(
        weekly["price_days_covered"].gt(0),
        "PPAC_DAILY_OR_EFFECTIVE_DATE_RECONSTRUCTED",
        "NOT_AVAILABLE",
    )
    weekly["demand_estimation_method"] = DEMAND_ESTIMATION_METHOD
    weekly["price_source_method"] = PRICE_SOURCE_METHOD
    return weekly[
        [
            "week_start",
            "week_end",
            "demand_tmt",
            "demand_days_covered",
            "demand_is_full_week",
            "demand_data_status",
            "demand_source_statuses",
            "demand_estimation_method",
            "delhi_petrol_retail_price_inr_litre",
            "price_days_covered",
            "price_is_full_week",
            "price_data_status",
            "price_source_method",
        ]
    ]
