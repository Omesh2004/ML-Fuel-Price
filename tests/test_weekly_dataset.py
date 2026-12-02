import numpy as np
import pandas as pd

from src.weekly_dataset import build_weekly_dataset


def test_weekly_dataset_conserves_monthly_demand_and_averages_daily_prices():
    monthly = pd.DataFrame(
        {
            "month": ["2024-01-01", "2024-02-01"],
            "demand_tmt": [310.0, 290.0],
            "demand_source_status": ["OBSERVED", "PROVISIONAL"],
        }
    )
    prices = pd.Series(
        [100.0, 102.0, 104.0, 106.0],
        index=pd.date_range("2024-01-26", periods=4, freq="D"),
    )

    weekly = build_weekly_dataset(monthly, prices)

    assert np.isclose(weekly["demand_tmt"].sum(), monthly["demand_tmt"].sum())
    assert weekly["week_start"].is_monotonic_increasing
    assert weekly["week_start"].dt.day_of_week.eq(0).all()
    assert weekly.loc[weekly["week_start"] == "2024-01-22", "demand_days_covered"].iloc[0] == 7
    assert weekly.loc[weekly["week_start"] == "2024-01-22", "price_days_covered"].iloc[0] == 3
    assert weekly.loc[
        weekly["week_start"] == "2024-01-22",
        "delhi_petrol_retail_price_inr_litre",
    ].iloc[0] == 102.0
    assert weekly["demand_data_status"].eq("ESTIMATED_FROM_MONTHLY_TOTALS").all()


def test_weekly_dataset_leaves_demand_missing_after_last_month():
    monthly = pd.DataFrame({"month": ["2024-01-01"], "demand_tmt": [310.0]})
    prices = pd.Series(
        [100.0, 101.0],
        index=pd.date_range("2024-02-05", periods=2, freq="D"),
    )

    weekly = build_weekly_dataset(monthly, prices)
    february = weekly.loc[weekly["week_start"] == "2024-02-05"].iloc[0]

    assert pd.isna(february["demand_tmt"])
    assert february["demand_days_covered"] == 0
    assert february["price_days_covered"] == 2
    assert february["demand_data_status"] == "NOT_AVAILABLE"
