import numpy as np
import pandas as pd

from src.data import load_monthly_master, normalize_schema
from src.features import build_feature_frame, make_supervised
from src.hybrid import forecast_fleet


def sample_data(n=120):
    months = pd.date_range("2015-01-01", periods=n, freq="MS")
    t = np.arange(n, dtype=float)
    return pd.DataFrame({
        "month": months,
        "demand_tmt": 2500 + 4 * t + 20 * np.sin(2 * np.pi * t / 12),
        "retail_price_inr_litre": 65 + 0.15 * t + 1.5 * np.sin(t / 7),
        "petrol_fleet_vehicles": 1_000_000 + 2_000 * t,
        "iip_index": 100 + 0.1 * t,
        "working_days": [22] * n,
    })


def test_features_are_monthly_and_have_expected_calendar_columns():
    df = sample_data()
    x = build_feature_frame(df)
    assert len(x) == len(df)
    assert "month_sin" in x.columns
    assert "demand_tmt_lag_12" in x.columns


def test_supervised_target_is_shifted_by_horizon():
    df = sample_data()
    x = build_feature_frame(df)
    y = pd.Series(df["demand_tmt"].to_numpy(), index=x.index)
    sup = make_supervised(x, y, horizon=3)
    assert sup.iloc[0]["target"] == y.iloc[3]
    assert sup.iloc[0]["target_month"] == x.index[3]


def test_fleet_forecast_is_positive():
    fleet = pd.Series(np.linspace(1000, 1500, 36))
    assert forecast_fleet(fleet, horizon=6) > 0


def test_price_coverage_metadata_is_excluded_from_outlier_diagnostics():
    from src.preprocessing import robust_outlier_diagnostics

    df = pd.DataFrame({
        "month": pd.date_range("2020-01-01", periods=12, freq="MS"),
        "retail_price_inr_litre": np.linspace(70, 80, 12),
        "price_source_days_covered": [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
        "price_source_distinct_daily_prices": [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 31],
    })

    diagnostics = robust_outlier_diagnostics(df)
    assert not diagnostics["column"].isin({
        "price_source_days_covered", "price_source_distinct_daily_prices"
    }).any()


def test_uploaded_schema_maps_to_canonical_names_without_filling_targets():
    df = pd.DataFrame({
        "month": ["2020-01-01", "2020-02-01"],
        "petrol_demand_tmt": [np.nan, np.nan],
        "delhi_petrol_retail_price_inr_litre": [np.nan, np.nan],
        "indian_basket_crude_usd_bbl": [60.0, 61.0],
        "usd_inr_monthly_avg": [np.nan, np.nan],
        "vehicle_count_user_supplied_unverified": [100, 110],
    })
    out = normalize_schema(df)
    assert "demand_tmt" in out.columns
    assert "retail_price_inr_litre" in out.columns
    assert out["demand_tmt"].isna().all()
    assert out["retail_price_inr_litre"].isna().all()
    assert "crude_inr_bbl" in out.columns and out["crude_inr_bbl"].isna().all()


def test_unverified_auxiliary_fields_are_not_used_as_model_features():
    df = sample_data(40)
    df["rainfall_mm_user_supplied_unverified"] = np.arange(40) + 100
    df["vehicle_count_user_supplied_unverified"] = np.arange(40) + 1000
    x = build_feature_frame(df)
    assert not any("unverified" in col for col in x.columns)
    assert "petrol_fleet_vehicles_t" in x.columns


def test_price_feature_builder_and_stage2_eval_smoke():
    from src.price_stage import build_price_features, evaluate_price_stage

    df = sample_data(120)
    df["crude_usd_bbl"] = np.linspace(60, 85, len(df))
    df["usd_inr"] = np.linspace(70, 83, len(df))
    df["crude_inr_bbl"] = df["crude_usd_bbl"] * df["usd_inr"]
    df["central_excise_inr_litre"] = np.linspace(20, 30, len(df))
    df["delhi_vat_rate_pct"] = np.full(len(df), 19.4)
    x = build_price_features(df)
    assert "crude_inr_bbl_lag_1" in x.columns
    assert "central_excise_inr_litre_t" in x.columns

    forecasts, metrics = evaluate_price_stage(
        df, horizons=(1,), initial_train_months=84, test_months=6, stage2_min_train_rows=20,
    )
    assert {"B0_no_change", "B2_market_only", "B4_market_plus_demand"}.issubset(set(forecasts["model"]))
    assert not metrics.empty


def test_real_uploaded_dataset_has_complete_targets_after_ppac_patches():
    from pathlib import Path
    path = Path(__file__).parents[1] / "data" / "processed" / "monthly_master.csv"
    if not path.exists():
        return
    df = load_monthly_master(path)
    assert len(df) == 187
    assert df["demand_tmt"].notna().sum() == 187
    assert df["retail_price_inr_litre"].notna().sum() == 187
    reconstructed = df.loc[df["month"] < "2017-06-01"]
    assert reconstructed["month"].min() == pd.Timestamp("2011-04-01")
    assert reconstructed["month"].max() == pd.Timestamp("2017-05-01")
    assert reconstructed["price_source_status"].eq("RECONSTRUCTED_PPAC_REVISION_TABLE").all()
    june_2017 = df.loc[df["month"] == "2017-06-01"].iloc[0]
    assert june_2017["price_source_status"] == "RECONCILED_PPAC_REVISION_AND_DAILY_RSP"
    assert june_2017["price_source_days_covered"] == 30
    assert df.loc[df["month"] >= "2017-07-01", "price_source_status"].eq(
        "OBSERVED_PPAC_DAILY_RSP"
    ).all()
    assert df["crude_usd_bbl"].notna().sum() == 187
    latest = df.loc[df["month"] >= "2026-04-01", ["month", "demand_tmt"]].dropna()
    assert latest["month"].dt.strftime("%Y-%m").tolist() == [
        "2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09", "2026-10"
    ]
    assert df.loc[df["month"] < "2026-04-01", "demand_source_status"].eq(
        "OBSERVED_PPAC_HISTORICAL_REPORT"
    ).all()
    assert df.loc[df["month"] >= "2026-04-01", "demand_source_status"].eq(
        "PROVISIONAL_PPAC_REPORT"
    ).all()


def test_price_stage_market_baseline_does_not_require_stage1_demand():
    from src.price_stage import evaluate_price_stage

    df = sample_data(120)
    df["demand_tmt"] = np.nan
    df["crude_usd_bbl"] = np.linspace(60, 85, len(df))
    df["usd_inr"] = np.linspace(70, 83, len(df))
    df["crude_inr_bbl"] = df["crude_usd_bbl"] * df["usd_inr"]
    forecasts, metrics = evaluate_price_stage(
        df, horizons=(1,), initial_train_months=84, test_months=6, stage2_min_train_rows=20,
    )
    assert {"B0_no_change", "B2_market_only"}.issubset(set(forecasts["model"]))
    assert "B4_market_plus_demand" not in set(forecasts["model"])
    assert not metrics.empty


def test_release_lag_shifts_only_late_published_features():
    from src.features import build_feature_frame

    df = sample_data(24)
    x = build_feature_frame(df)
    # PPAC consumption observed in month t is treated as available from t+1.
    assert np.isnan(x.loc[pd.Timestamp("2015-01-01"), "demand_tmt_t"])
    assert x.loc[pd.Timestamp("2015-02-01"), "demand_tmt_t"] == df.loc[0, "demand_tmt"]
    # No default lag is applied to the month-end retail-price series.
    assert x.loc[pd.Timestamp("2015-01-01"), "retail_price_inr_litre_t"] == df.loc[0, "retail_price_inr_litre"]


def test_monthly_update_refuses_to_overwrite_observed_values(tmp_path):
    from src.data import apply_monthly_updates

    base = pd.DataFrame({
        "month": pd.to_datetime(["2020-01-01", "2020-02-01"]),
        "demand_tmt": [100.0, np.nan],
    })
    patch = tmp_path / "patch.csv"
    pd.DataFrame({
        "month": ["2020-01-01", "2020-02-01"],
        "petrol_demand_tmt": [101.0, 110.0],
    }).to_csv(patch, index=False)
    import pytest
    with pytest.raises(ValueError, match="conflicts with existing"):
        apply_monthly_updates(base, patch)

    out = apply_monthly_updates(base, patch, allow_overwrite=True)
    assert out["demand_tmt"].tolist() == [101.0, 110.0]


def test_monthly_update_metadata_accepts_missing_values_after_string_values(tmp_path):
    from src.data import apply_monthly_updates

    base = pd.DataFrame({
        "month": pd.to_datetime(["2020-01-01", "2020-02-01"]),
    })
    first_patch = tmp_path / "first_patch.csv"
    second_patch = tmp_path / "second_patch.csv"
    pd.DataFrame({
        "month": ["2020-01-01"],
        "demand_source_status": ["OBSERVED_REPORT"],
    }).to_csv(first_patch, index=False)
    pd.DataFrame({
        "month": ["2020-02-01"],
        "demand_source_status": [np.nan],
    }).to_csv(second_patch, index=False)

    out = apply_monthly_updates(base, [first_patch, second_patch])
    assert out.loc[0, "demand_source_status"] == "OBSERVED_REPORT"
    assert pd.isna(out.loc[1, "demand_source_status"])


def test_supervised_training_target_cannot_cross_forecast_origin():
    from src.features import build_feature_frame, make_supervised

    df = sample_data(36)
    baseline = build_feature_frame(df)
    changed = df.copy()
    changed.loc[changed.index >= 25, "demand_tmt"] *= 10
    altered = build_feature_frame(changed)
    # Features at and before row 20 are invariant to modifications after row 24.
    pd.testing.assert_frame_equal(baseline.iloc[:21], altered.iloc[:21])
    supervised = make_supervised(baseline, pd.Series(df["demand_tmt"].to_numpy(), index=baseline.index), 3)
    origin = baseline.index[20]
    assert supervised.loc[supervised["target_month"] <= origin, "target_month"].max() <= origin


def test_training_labels_respect_publication_delay():
    from src.features import make_supervised, training_rows_available_by

    index = pd.date_range("2020-01-01", periods=6, freq="MS")
    features = pd.DataFrame({"x": np.arange(6, dtype=float)}, index=index)
    target = pd.Series(np.arange(100, 106, dtype=float), index=index)
    supervised = make_supervised(features, target, horizon=1)
    available = training_rows_available_by(supervised, pd.Timestamp("2020-05-01"), 1)
    assert available["target_month"].max() == pd.Timestamp("2020-04-01")
    assert pd.Timestamp("2020-05-01") not in set(available["target_month"])


def test_direct_model_evaluator_smoke_uses_latest_published_naive_value():
    from src.validation import evaluate_direct_models

    df = sample_data(140)
    forecasts, metrics = evaluate_direct_models(
        df,
        horizons=(1,),
        initial_train_months=84,
        test_months=6,
        target_release_lag_months=1,
    )
    naive = forecasts.loc[forecasts["model"] == "naive"].sort_values("target_month")
    assert len(naive) == 6
    for row in naive.itertuples(index=False):
        origin_pos = df.index[df["month"] == row.origin_month][0]
        expected = df.loc[origin_pos - 1, "demand_tmt"]
        assert row.prediction == expected
    assert not metrics.empty
    assert "mse" in metrics.columns
    baseline = forecasts.loc[forecasts["model"] == "naive"]
    baseline_metrics = metrics.loc[metrics["model"] == "naive"].iloc[0]
    expected_mse = np.mean(
        (baseline["prediction"].to_numpy() - baseline["actual"].to_numpy()) ** 2
    )
    assert np.isclose(baseline_metrics["mse"], expected_mse)
    assert {"smape_pct", "wape_pct", "bias", "bias_pct"}.issubset(metrics.columns)


def test_seasonal_drift_uses_only_released_seasonal_values():
    from src.validation import evaluate_direct_models

    df = sample_data(140)
    forecasts, _ = evaluate_direct_models(
        df,
        horizons=(1, 12),
        initial_train_months=84,
        test_months=6,
        target_release_lag_months=1,
    )
    drift = forecasts.loc[forecasts["model"] == "seasonal_drift_36m"]
    assert len(drift) == 12

    for row in drift.itertuples(index=False):
        target_pos = int(df.index[df["month"] == row.target_month][0])
        horizon = int(row.horizon)
        origin_pos = target_pos - horizon
        latest_known_pos = origin_pos - 1
        seasonal_source_pos = target_pos - 12
        annual_steps = 1
        while seasonal_source_pos > latest_known_pos:
            seasonal_source_pos -= 12
            annual_steps += 1
        expected = (
            df.loc[seasonal_source_pos, "demand_tmt"] + annual_steps * 48.0
        )
        assert np.isclose(row.prediction, expected)
        assert np.isclose(row.prediction, row.actual)


def test_price_foB_release_lag_is_applied_before_feature_generation():
    from src.price_stage import build_price_features

    df = sample_data(24)
    df["petrol_fob_usd_bbl"] = np.arange(24, dtype=float) + 80
    x = build_price_features(df, release_lags_months={"petrol_fob_usd_bbl": 1})
    assert np.isnan(x.iloc[0]["petrol_fob_usd_bbl_t"])
    assert x.iloc[1]["petrol_fob_usd_bbl_t"] == df.loc[0, "petrol_fob_usd_bbl"]


def test_future_price_forecast_uses_horizon_specific_models():
    from src.price_stage import forecast_future_price

    df = sample_data(120)
    df.loc[119, "retail_price_inr_litre"] = np.nan
    expected_current = df.loc[118, "retail_price_inr_litre"]
    expected_origin_month = df.loc[118, "month"]
    predictions = []

    for horizon in (1, 3, 6, 12):
        forecast = forecast_future_price(df, horizon=horizon)
        assert forecast["model"] == ("B0_no_change" if horizon == 1 else "B2_market_only")
        assert forecast["last_observed_month"] == expected_origin_month.strftime("%Y-%m")
        assert forecast["target_month"] == (
            expected_origin_month + pd.DateOffset(months=horizon)
        ).strftime("%Y-%m")
        assert forecast["predicted_price_inr_litre"] > 0
        if horizon == 1:
            assert forecast["predicted_price_inr_litre"] == expected_current
        else:
            assert forecast["training_pairs"] >= 48
        predictions.append(forecast["predicted_price_inr_litre"])
    assert len({round(value, 6) for value in predictions}) > 1


def test_one_month_no_change_price_forecast_does_not_require_training_pairs():
    from src.price_stage import forecast_future_price

    df = pd.DataFrame({
        "month": [pd.Timestamp("2026-10-01")],
        "retail_price_inr_litre": [102.12],
    })
    forecast = forecast_future_price(df, horizon=1)
    assert forecast["predicted_price_inr_litre"] == 102.12
    assert forecast["target_month"] == "2026-11"


def test_backtest_readiness_uses_horizon_specific_training_rows_and_full_holdout():
    from src.validation import assess_backtest_readiness

    dense = pd.Series(np.arange(140, dtype=float))
    ready = assess_backtest_readiness(
        dense, horizons=(1, 3, 6, 12), test_months=24,
        min_train_rows=84, target_release_lag_months=1,
    )
    assert ready["ready"]
    assert all(value >= 84 for value in ready["train_rows_by_horizon"].values())

    # 120 labels are not enough for 84 pre-test supervised rows at h=12
    # once the target horizon, the forecast origin and release delay are applied.
    short = pd.Series(np.arange(120, dtype=float))
    not_ready = assess_backtest_readiness(
        short, horizons=(12,), test_months=24,
        min_train_rows=84, target_release_lag_months=1,
    )
    assert not not_ready["ready"]
    assert not_ready["train_rows_by_horizon"][12] < 84


def test_backtest_readiness_rejects_incomplete_calendar_holdout():
    from src.validation import assess_backtest_readiness

    target = pd.Series(np.arange(140, dtype=float))
    target.iloc[-4:] = np.nan
    result = assess_backtest_readiness(
        target, horizons=(1,), test_months=24, min_train_rows=84,
        target_release_lag_months=1,
    )
    assert not result["ready"]
    assert result["test_months_observed"] == 20


def test_price_change_readiness_counts_origin_target_pairs():
    from src.validation import assess_backtest_readiness

    target = pd.Series(np.arange(140, dtype=float))
    result = assess_backtest_readiness(
        target, horizons=(1, 12), test_months=24, min_train_rows=48,
        require_origin_target=True,
    )
    assert result["ready"]
    target.iloc[20] = np.nan
    result_with_gap = assess_backtest_readiness(
        target, horizons=(12,), test_months=24, min_train_rows=48,
        require_origin_target=True,
    )
    assert result_with_gap["train_rows_by_horizon"][12] < result["train_rows_by_horizon"][12]


def test_price_change_readiness_requires_each_forecast_origin_and_target():
    from src.validation import assess_backtest_readiness

    target = pd.Series(np.arange(140, dtype=float))
    target.iloc[140 - 24 - 12] = np.nan  # first forecast origin in the 24-month holdout
    result = assess_backtest_readiness(
        target, horizons=(12,), test_months=24, min_train_rows=48,
        require_origin_target=True,
    )
    assert not result["ready"]
    assert result["test_origin_observed_by_horizon"][12] == 23


def test_price_stage_respects_configured_target_publication_lag():
    from src.price_stage import evaluate_price_stage

    df = sample_data(120)
    forecasts, _ = evaluate_price_stage(
        df, horizons=(1,), initial_train_months=84, test_months=6,
        stage2_min_train_rows=20, price_target_release_lag_months=1,
    )
    # A target observed in the origin month is not trainable under a one-month lag.
    row = forecasts.loc[forecasts["model"] == "B2_market_only"].iloc[0]
    assert row["target_month"] > row["origin_month"]


def test_patch_values_are_revalidated_after_merge(tmp_path):
    from src.preprocessing import prepare_dataset
    import pytest

    base = tmp_path / "base.csv"
    patch = tmp_path / "patch.csv"
    pd.DataFrame({
        "month": ["2020-01-01", "2020-02-01"],
        "petrol_demand_tmt": [np.nan, np.nan],
        "delhi_petrol_retail_price_inr_litre": [np.nan, np.nan],
    }).to_csv(base, index=False)
    pd.DataFrame({
        "month": ["2020-01-01"],
        "demand_tmt": [-12.0],
    }).to_csv(patch, index=False)
    with pytest.raises(ValueError, match="non-positive"):
        prepare_dataset(base, tmp_path / "out.csv", tmp_path / "reports", update_path=patch)


def test_dataful_ingestion_builds_fiscal_month_demand_patch(tmp_path):
    from scripts.ingest_ppac_sources import build_demand_patch

    source = tmp_path / "demand.csv"
    fiscal_months = ["April", "May", "June", "July", "August", "September", "October", "November", "December", "January", "February", "March"]
    pd.DataFrame({
        "fiscal_year": ["2020-21"] * 12,
        "month": fiscal_months,
        "state": ["All India"] * 12,
        "product_type": ["MS"] * 12,
        "value": [3000.5 + i for i in range(12)],
        "unit": ["value in Thousand Metric Tonne"] * 12,
        "note": ["" for _ in range(9)] + ["fiscal_year: data is provisional", "", ""],
    }).to_csv(source, index=False)
    patch = build_demand_patch(
        source, tmp_path / "demand_patch.csv", start_month="2020-04", end_month="2021-03",
        dataset_vintage="2026-11-10",
    )
    assert len(patch) == 12
    assert patch["month"].iloc[0] == "2020-04-01"
    assert patch["month"].iloc[9] == "2021-01-01"
    assert patch["month"].iloc[-1] == "2021-03-01"
    assert patch["demand_tmt"].iloc[[0, 9, 11]].tolist() == [3000.5, 3009.5, 3011.5]
    assert patch.loc[9, "demand_source_status"] == "PROVISIONAL_DATAFUL_CURRENT_VINTAGE"
    assert patch["demand_source_dataset_vintage"].eq("2026-11-10").all()


def test_dataful_daily_rsp_ingestion_aggregates_only_complete_months(tmp_path):
    from scripts.ingest_ppac_sources import build_daily_price_patch

    dates = pd.date_range("2020-01-01", "2020-02-28", freq="D")
    source = pd.DataFrame({
        "date": dates.strftime("%d-%m-%Y"),
        "city": "Delhi",
        "fuel_type": "Petrol",
        "value": np.arange(len(dates), dtype=float) + 70.0,
        "unit": "value in rupees per litre",
        "note": "",
    })
    other_city = pd.DataFrame({
        "date": ["01-01-2020"], "city": ["Mumbai"], "fuel_type": ["Petrol"],
        "value": [999.0], "unit": ["value in rupees per litre"], "note": [""],
    })
    source = pd.concat([source, other_city], ignore_index=True)
    source_path = tmp_path / "daily.csv"
    source.to_csv(source_path, index=False)
    patch, diagnostics = build_daily_price_patch(
        source_path, tmp_path / "price_patch.csv", start_month="2020-01", end_month="2020-02",
        dataset_vintage="2026-11-27",
    )
    assert patch["month"].tolist() == ["2020-01-01"]
    assert patch.loc[0, "price_source_days_covered"] == 31
    assert patch.loc[0, "retail_price_inr_litre"] == np.mean(np.arange(31, dtype=float) + 70.0)
    assert diagnostics["month"].dt.strftime("%Y-%m").tolist() == ["2020-02"]
