import numpy as np
import pandas as pd

from src.weekly_model_evaluation import evaluate_weekly_dataset


def test_weekly_evaluation_uses_chronological_recursive_holdout():
    weeks = pd.date_range("2018-01-01", periods=260, freq="7D")
    demand = 100 + 5 * np.sin(np.arange(len(weeks)) * 2 * np.pi / 52)
    price = 90 + 0.02 * np.arange(len(weeks)) + 2 * np.sin(np.arange(len(weeks)) * 2 * np.pi / 52)
    weekly = pd.DataFrame(
        {
            "week_start": weeks,
            "demand_tmt": demand,
            "demand_is_full_week": True,
            "delhi_petrol_retail_price_inr_litre": price,
            "price_is_full_week": True,
        }
    )

    metrics, forecasts = evaluate_weekly_dataset(weekly, test_fraction=0.2, seed=7)

    assert set(metrics["target"]) == {
        "demand_tmt",
        "delhi_petrol_retail_price_inr_litre",
    }
    assert set(metrics["model"]) == {
        "ridge",
        "random_forest",
        "hist_gradient_boosting",
        "naive_last_week",
        "seasonal_naive_52_week",
    }
    assert metrics["n_test"].eq(52).all()
    assert metrics["test_start"].eq("2021-12-27").all()
    assert metrics["label_quality"].str.contains("estimated_from_monthly_totals").any()
    assert forecasts.groupby(["target", "model"]).size().eq(52).all()
    assert np.isfinite(metrics["rmse"]).all()
