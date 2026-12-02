import numpy as np
import pandas as pd
import pytest

from src.drivers import (EXCISE_SCHEDULE, calendar_features, fob_from_crude, rebase_to_fiscal_year,
                         schedule_monthly_mean, synthetic_petrol_fleet, synthetic_real_gdp)


def test_calendar_counts_weekdays_weekends_and_gazetted_holidays():
    cal = calendar_features(pd.DatetimeIndex(["2024-01-01", "2024-10-01", "2024-11-01"])).set_index("month")
    jan = cal.loc["2024-01-01"]
    assert jan["weekend_days"] == 8 and jan["holidays"] == 1  # 26 Jan 2024 is a Friday
    assert jan["working_days"] == 23 - 1
    assert cal.loc["2024-10-01", "diwali_month"] == 1 and cal.loc["2024-11-01", "diwali_month"] == 0


def test_step_schedule_is_calendar_day_weighted():
    months = pd.DatetimeIndex(["2020-05-01", "2020-06-01"])
    excise = schedule_monthly_mean(EXCISE_SCHEDULE, months)
    # 22.98 for 1-5 May, 32.98 from 6 May.
    assert excise.iloc[0] == pytest.approx((5 * 22.98 + 26 * 32.98) / 31)
    assert excise.iloc[1] == pytest.approx(32.98)


def test_fob_regression_reproduces_observed_overlap_closely():
    crude = pd.Series(np.linspace(40, 120, 80))
    fob = crude * 1.1 + 3
    pred, fit = fob_from_crude(crude, fob.where(crude.index >= 20))
    assert fit["overlap_months"] == 60
    assert fit["in_sample_mape_pct"] < 3
    assert np.all(np.isfinite(pred))


def test_fleet_perpetual_inventory():
    fleet = synthetic_petrol_fleet(pd.Series([10.0, 10.0]), start_stock=100, monthly_deregistration=0.1)
    assert fleet.tolist() == pytest.approx([100.0, 100.0])


def test_rebase_and_gdp_are_positive_and_consistent():
    s = pd.Series(np.arange(1.0, 25.0), index=pd.date_range("2011-04-01", periods=24, freq="MS"))
    rebased = rebase_to_fiscal_year(s)
    assert rebased.iloc[:12].mean() == pytest.approx(100)
    gdp = synthetic_real_gdp(pd.date_range("2019-04-01", periods=24, freq="MS"))
    assert (gdp > 0).all()
    assert gdp.iloc[12] < gdp.iloc[0]  # COVID quarter (Apr-Jun 2020) below Apr-Jun 2019
