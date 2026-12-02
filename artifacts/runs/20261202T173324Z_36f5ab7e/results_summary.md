# Results summary - run 20261202T173324Z_36f5ab7e

Data: 2011-04 to 2026-10 (187 months). Test window (untouched): 2024-11 to 2026-10. Development window (selection): 2018-01 to 2024-10.
Synthetic driver estimates used: True.

## Selected models (lowest development-window MAE; oracle models excluded)

| stage | horizon | selected_model | selection_mae | selection_mape_pct |
|---|---|---|---|---|
| demand | 1 | lstm | 151.038 | 7.541 |
| demand | 3 | seasonal_drift | 184.596 | 8.869 |
| demand | 6 | seasonal_drift | 197.633 | 9.526 |
| demand | 12 | lstm | 208.108 | 7.633 |
| price | 1 | B1_arima | 0.073 | 0.076 |
| price | 3 | B0_no_change | 3.112 | 3.683 |
| price | 6 | B0_no_change | 4.297 | 5.051 |
| price | 12 | B0_no_change | 7.528 | 7.948 |

## Table 10 - demand models, test window

| horizon | model | n | mae | rmse | mape_pct | mase | r2 | skill_vs_seasonal_naive |
|---|---|---|---|---|---|---|---|---|
| 1 | xgboost | 24 | 53.387 | 74.798 | 1.492 | 0.253 | 0.846 | 0.680 |
| 1 | seasonal_drift | 24 | 55.865 | 66.212 | 1.557 | 0.265 | 0.880 | 0.717 |
| 1 | random_forest | 24 | 72.600 | 83.501 | 2.032 | 0.344 | 0.808 | 0.643 |
| 1 | hybrid_oracle_fleet | 24 | 79.530 | 101.416 | 2.211 | 0.377 | 0.717 | 0.566 |
| 1 | gradient_boosting | 24 | 80.909 | 103.723 | 2.266 | 0.383 | 0.704 | 0.556 |
| 1 | hybrid_forecast_fleet | 24 | 84.041 | 106.803 | 2.335 | 0.398 | 0.687 | 0.543 |
| 1 | ets | 24 | 90.435 | 122.959 | 2.515 | 0.429 | 0.585 | 0.474 |
| 1 | lstm | 24 | 91.271 | 113.239 | 2.565 | 0.433 | 0.648 | 0.516 |
| 1 | lasso | 24 | 93.409 | 108.565 | 2.634 | 0.443 | 0.676 | 0.536 |
| 1 | mlr_ridge | 24 | 94.141 | 111.806 | 2.632 | 0.446 | 0.657 | 0.522 |
| 1 | decision_tree | 24 | 97.956 | 120.518 | 2.724 | 0.464 | 0.601 | 0.484 |
| 1 | arimax_forecast_drivers | 24 | 100.882 | 121.384 | 2.828 | 0.478 | 0.595 | 0.481 |
| 1 | arimax_oracle_drivers | 24 | 106.748 | 127.001 | 2.980 | 0.506 | 0.557 | 0.457 |
| 1 | sarima | 24 | 113.598 | 139.283 | 3.184 | 0.538 | 0.467 | 0.404 |
| 1 | naive | 24 | 148.185 | 173.224 | 4.161 | 0.702 | 0.176 | 0.259 |
| 1 | seasonal_naive | 24 | 224.886 | 233.776 | 6.290 | 1.066 | -0.501 | 0.000 |
| 3 | seasonal_drift | 24 | 55.198 | 66.517 | 1.535 | 0.261 | 0.878 | 0.715 |
| 3 | gradient_boosting | 24 | 75.539 | 90.442 | 2.097 | 0.357 | 0.775 | 0.613 |
| 3 | mlr_ridge | 24 | 81.681 | 109.498 | 2.248 | 0.386 | 0.671 | 0.532 |
| 3 | lasso | 24 | 84.920 | 106.385 | 2.368 | 0.402 | 0.689 | 0.545 |
| 3 | hybrid_forecast_fleet | 24 | 85.474 | 101.834 | 2.406 | 0.404 | 0.715 | 0.564 |
| 3 | random_forest | 24 | 85.619 | 120.239 | 2.397 | 0.405 | 0.603 | 0.486 |
| 3 | hybrid_oracle_fleet | 24 | 87.050 | 105.152 | 2.464 | 0.412 | 0.696 | 0.550 |
| 3 | xgboost | 24 | 88.648 | 109.457 | 2.496 | 0.419 | 0.671 | 0.532 |
| 3 | arimax_forecast_drivers | 24 | 96.606 | 115.568 | 2.692 | 0.457 | 0.633 | 0.506 |
| 3 | lstm | 24 | 100.358 | 122.815 | 2.800 | 0.475 | 0.586 | 0.475 |
| 3 | decision_tree | 24 | 102.401 | 126.177 | 2.904 | 0.484 | 0.563 | 0.460 |
| 3 | ets | 24 | 106.460 | 131.268 | 2.964 | 0.504 | 0.527 | 0.438 |
| 3 | arimax_oracle_drivers | 24 | 113.414 | 142.184 | 3.131 | 0.536 | 0.445 | 0.392 |
| 3 | sarima | 24 | 131.087 | 166.336 | 3.629 | 0.620 | 0.240 | 0.288 |
| 3 | naive | 24 | 180.545 | 228.041 | 5.028 | 0.854 | -0.428 | 0.025 |
| 3 | seasonal_naive | 24 | 224.886 | 233.776 | 6.290 | 1.064 | -0.501 | 0.000 |
| 6 | seasonal_drift | 24 | 53.438 | 65.128 | 1.484 | 0.252 | 0.883 | 0.721 |
| 6 | random_forest | 24 | 53.879 | 67.465 | 1.527 | 0.254 | 0.875 | 0.711 |
| 6 | lstm | 24 | 76.198 | 90.955 | 2.136 | 0.360 | 0.773 | 0.611 |
| 6 | gradient_boosting | 24 | 80.950 | 97.725 | 2.300 | 0.382 | 0.738 | 0.582 |
| 6 | lasso | 24 | 85.768 | 101.722 | 2.420 | 0.405 | 0.716 | 0.565 |
| 6 | hybrid_forecast_fleet | 24 | 87.763 | 106.164 | 2.494 | 0.414 | 0.690 | 0.546 |
| 6 | mlr_ridge | 24 | 91.666 | 110.443 | 2.560 | 0.433 | 0.665 | 0.528 |
| 6 | arimax_forecast_drivers | 24 | 94.328 | 110.673 | 2.644 | 0.445 | 0.664 | 0.527 |
| 6 | xgboost | 24 | 95.235 | 121.286 | 2.738 | 0.450 | 0.596 | 0.481 |
| 6 | hybrid_oracle_fleet | 24 | 96.488 | 117.812 | 2.759 | 0.455 | 0.619 | 0.496 |
| 6 | decision_tree | 24 | 97.337 | 116.956 | 2.744 | 0.459 | 0.624 | 0.500 |
| 6 | ets | 24 | 107.989 | 139.968 | 3.009 | 0.510 | 0.462 | 0.401 |
| 6 | arimax_oracle_drivers | 24 | 125.116 | 150.144 | 3.457 | 0.591 | 0.381 | 0.358 |
| 6 | sarima | 24 | 148.663 | 171.289 | 4.090 | 0.702 | 0.194 | 0.267 |
| 6 | naive | 24 | 186.958 | 211.952 | 5.170 | 0.882 | -0.234 | 0.093 |
| 6 | seasonal_naive | 24 | 224.886 | 233.776 | 6.290 | 1.061 | -0.501 | 0.000 |
| 12 | seasonal_drift | 24 | 66.091 | 80.141 | 1.879 | 0.314 | 0.824 | 0.824 |
| 12 | mlr_ridge | 24 | 83.100 | 104.453 | 2.306 | 0.394 | 0.700 | 0.770 |
| 12 | random_forest | 24 | 83.368 | 103.546 | 2.329 | 0.395 | 0.705 | 0.772 |
| 12 | xgboost | 24 | 92.913 | 109.440 | 2.591 | 0.441 | 0.671 | 0.759 |
| 12 | lasso | 24 | 102.136 | 125.578 | 2.853 | 0.484 | 0.567 | 0.724 |
| 12 | arimax_forecast_drivers | 24 | 104.626 | 126.079 | 2.910 | 0.496 | 0.563 | 0.723 |
| 12 | gradient_boosting | 24 | 106.880 | 132.420 | 2.956 | 0.507 | 0.518 | 0.709 |
| 12 | ets | 24 | 108.362 | 149.605 | 3.044 | 0.514 | 0.385 | 0.671 |
| 12 | hybrid_forecast_fleet | 24 | 110.666 | 129.217 | 3.144 | 0.525 | 0.541 | 0.716 |
| 12 | lstm | 24 | 116.151 | 128.118 | 3.239 | 0.551 | 0.549 | 0.718 |
| 12 | decision_tree | 24 | 123.907 | 145.699 | 3.459 | 0.588 | 0.417 | 0.680 |
| 12 | arimax_oracle_drivers | 24 | 126.558 | 149.677 | 3.474 | 0.600 | 0.385 | 0.671 |
| 12 | hybrid_oracle_fleet | 24 | 139.811 | 161.459 | 4.001 | 0.663 | 0.284 | 0.645 |
| 12 | sarima | 24 | 203.316 | 249.911 | 5.596 | 0.964 | -0.716 | 0.451 |
| 12 | naive | 24 | 246.754 | 299.465 | 6.797 | 1.170 | -1.463 | 0.342 |
| 12 | seasonal_naive | 24 | 449.357 | 455.039 | 12.576 | 2.132 | -4.687 | 0.000 |

## Table 11 - price models, test window

| horizon | model | n | mae | rmse | mape_pct | mase | r2 |
|---|---|---|---|---|---|---|---|
| 1 | B0_no_change | 24 | 0.308 | 1.087 | 0.307 | 0.052 | 0.867 |
| 1 | B4_market_plus_demand | 24 | 0.316 | 1.087 | 0.315 | 0.054 | 0.867 |
| 1 | B1_arima | 24 | 0.327 | 0.999 | 0.326 | 0.056 | 0.888 |
| 1 | B3_demand_index | 24 | 0.429 | 1.048 | 0.435 | 0.073 | 0.876 |
| 1 | B2_market_ridge | 24 | 0.431 | 1.099 | 0.434 | 0.073 | 0.864 |
| 1 | B3_proportional_reference | 24 | 1.966 | 2.722 | 2.063 | 0.335 | 0.165 |
| 1 | seasonal_naive | 24 | 2.025 | 3.501 | 2.017 | 0.345 | -0.382 |
| 3 | B0_no_change | 24 | 0.925 | 2.384 | 0.911 | 0.156 | 0.359 |
| 3 | B1_arima | 24 | 0.950 | 2.340 | 0.936 | 0.160 | 0.383 |
| 3 | B3_demand_index | 24 | 1.080 | 2.308 | 1.075 | 0.182 | 0.400 |
| 3 | B2_market_ridge | 24 | 1.113 | 2.583 | 1.103 | 0.188 | 0.248 |
| 3 | B4_market_plus_demand | 24 | 1.498 | 3.016 | 1.496 | 0.253 | -0.025 |
| 3 | seasonal_naive | 24 | 2.025 | 3.501 | 2.017 | 0.342 | -0.382 |
| 3 | B3_proportional_reference | 24 | 5.062 | 5.985 | 5.249 | 0.854 | -3.037 |
| 6 | B0_no_change | 24 | 1.662 | 3.405 | 1.634 | 0.277 | -0.307 |
| 6 | B1_arima | 24 | 1.663 | 3.405 | 1.635 | 0.277 | -0.307 |
| 6 | B3_demand_index | 24 | 1.797 | 3.246 | 1.782 | 0.299 | -0.188 |
| 6 | seasonal_naive | 24 | 2.025 | 3.501 | 2.017 | 0.337 | -0.382 |
| 6 | B2_market_ridge | 24 | 2.184 | 3.924 | 2.168 | 0.364 | -0.736 |
| 6 | B4_market_plus_demand | 24 | 2.517 | 4.287 | 2.507 | 0.419 | -1.072 |
| 6 | B3_proportional_reference | 24 | 4.293 | 5.083 | 4.488 | 0.715 | -1.913 |
| 12 | B0_no_change | 17 | 2.344 | 4.046 | 2.304 | 0.392 | -0.496 |
| 12 | B4_market_plus_demand | 17 | 2.344 | 4.046 | 2.304 | 0.392 | -0.496 |
| 12 | seasonal_naive | 17 | 2.344 | 4.046 | 2.304 | 0.392 | -0.496 |
| 12 | B1_arima | 17 | 2.345 | 4.046 | 2.305 | 0.392 | -0.496 |
| 12 | B2_market_ridge | 17 | 3.076 | 4.437 | 3.069 | 0.514 | -0.799 |
| 12 | B3_demand_index | 17 | 3.953 | 4.180 | 4.089 | 0.661 | -0.597 |
| 12 | B3_proportional_reference | 17 | 5.842 | 6.852 | 6.118 | 0.977 | -3.291 |

## Hypotheses (test window)

| hypothesis | horizon | model | mae | comparison | dm_p_values | supported |
|---|---|---|---|---|---|---|
| H1 exogenous drivers beat seasonal-naive and ARIMA | 1 | lstm | 91.271 | seasonal_naive MAE 224.9; sarima MAE 113.6 | vs seasonal_naive: p=0.000; vs sarima: p=0.165 | True |
| H2 hybrid comparable to best direct ML (within 10% MAE) | 1 | hybrid_forecast_fleet | 84.041 | dev-selected Spec-A lstm MAE 91.3 | vs lstm: p=0.748 | True |
| H1 exogenous drivers beat seasonal-naive and ARIMA | 3 | lstm | 100.358 | seasonal_naive MAE 224.9; sarima MAE 131.1 | vs seasonal_naive: p=0.000; vs sarima: p=0.072 | True |
| H2 hybrid comparable to best direct ML (within 10% MAE) | 3 | hybrid_forecast_fleet | 85.474 | dev-selected Spec-A lstm MAE 100.4 | vs lstm: p=0.172 | True |
| H1 exogenous drivers beat seasonal-naive and ARIMA | 6 | lstm | 76.198 | seasonal_naive MAE 224.9; sarima MAE 148.7 | vs seasonal_naive: p=0.000; vs sarima: p=0.014 | True |
| H2 hybrid comparable to best direct ML (within 10% MAE) | 6 | hybrid_forecast_fleet | 87.763 | dev-selected Spec-A lstm MAE 76.2 | vs lstm: p=0.361 | False |
| H1 exogenous drivers beat seasonal-naive and ARIMA | 12 | lstm | 116.151 | seasonal_naive MAE 449.4; sarima MAE 203.3 | vs seasonal_naive: p=0.000; vs sarima: p=0.123 | True |
| H2 hybrid comparable to best direct ML (within 10% MAE) | 12 | hybrid_forecast_fleet | 110.666 | dev-selected Spec-A lstm MAE 116.2 | vs lstm: p=0.932 | True |
| H3 forecast demand lowers price error (B4 vs B2) | 1 | B4_market_plus_demand | 0.316 | B2 MAE 0.431 | p=0.646 | False |
| H3 forecast demand lowers price error (B4 vs B2) | 3 | B4_market_plus_demand | 1.498 | B2 MAE 1.113 | p=0.269 | False |
| H3 forecast demand lowers price error (B4 vs B2) | 6 | B4_market_plus_demand | 2.517 | B2 MAE 2.184 | p=0.354 | False |
| H3 forecast demand lowers price error (B4 vs B2) | 12 | B4_market_plus_demand | 2.344 | B2 MAE 3.076 | p=0.512 | False |

## Table 12 - future forecasts (80% empirical intervals)

| stage | horizon | origin_month | target_month | model | forecast | lower_80 | upper_80 |
|---|---|---|---|---|---|---|---|
| demand | 1 | 2026-11 | 2026-12 | lstm | 3841.05 | 3661.22 | 4106.86 |
| demand | 3 | 2026-11 | 2027-02 | seasonal_drift | 3603.82 | 3417.92 | 3784.55 |
| demand | 6 | 2026-11 | 2027-05 | seasonal_drift | 4144.86 | 3935.15 | 4359.39 |
| demand | 12 | 2026-11 | 2027-11 | lstm | 4130.31 | 3774.27 | 4489.69 |
| price | 1 | 2026-10 | 2026-11 | B1_arima | 102.12 | 100.72 | 105.15 |
| price | 3 | 2026-10 | 2027-01 | B0_no_change | 102.12 | 99.57 | 109.73 |
| price | 6 | 2026-10 | 2027-04 | B0_no_change | 102.12 | 97.05 | 114.24 |
| price | 12 | 2026-10 | 2027-10 | B0_no_change | 102.12 | 97.38 | 121.71 |

Forecasts are conditional on the stated data and assumptions. Explanatory variables with status prefix SYNTHETIC_ are estimates, not official observations; see artifacts/preprocessing/data_quality_report.md.
