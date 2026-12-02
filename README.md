# Petrol demand and retail-price forecasting (BTP, IIT Patna)

Implementation of the B.Tech project *Machine Learning-Based Forecasting of Petrol Demand and Retail Price Using Socio-Economic, Mobility and Market Variables* (mid-semester report: `docs/btp_mid_semester_report.pdf`).

**Two-stage, demand-driven design (report Fig. 1)**

```
drivers (fleet, activity, weather, calendar, market, tax)
   -> Stage 1: all-India monthly petrol demand D(t+h)       (Spec A direct, Spec B hybrid)
   -> Stage 2: Delhi monthly petrol price P(t+h) using D_hat (B0-B4, ablation B4 vs B2)
```

Horizons h = 1, 3, 6, 12 months. Monthly data 2011-04 to 2026-10 (187 months).

## Quick start

```powershell
python -m pip install -r requirements.txt
python scripts/build_driver_data.py   # only needed if raw driver sources change
python prepare_data.py                # merge audited patches, write QC report
python run.py                         # full pipeline (~20 min; add --no-lstm --skip-sensitivity for ~10 min)
python -m pytest -q                   # tests
python start_app.py                   # local forecast page from the latest run
```

Each run writes to `artifacts/runs/<run_id>/`. `results_summary.md` there holds Tables 10-12 and the hypothesis verdicts, and `figures/` holds report figures 3-10.

## What maps to the report

| Report item | Where |
|---|---|
| Monthly dataset with documented sources, units and status (O1, 6.4) | `data/`, `data/metadata/data_dictionary.csv`, `artifacts/preprocessing/data_quality_report.md` |
| Publication lags and leakage control (6.2, 6.10) | `src/features.py` (release-lag shifts), `training_rows_available_by`; leakage test in `tests/test_models.py` |
| Stage 1 benchmarks: naive, seasonal naive (+ seasonal drift) | `src/demand.py` |
| ARIMA/SARIMA, ETS; ARIMAX with oracle vs forecast drivers (6.7) | `src/models.py`, `DemandForecaster._arimax` |
| Spec A direct models: MLR (ridge), lasso, decision tree, random forest, gradient boosting, XGBoost, LSTM (Table 6) | `src/demand.py`, `src/models.py`, `src/lstm.py` |
| Tree models on a differenced target (6.8) | Spec A predicts ln D(t+h) - ln D(latest released) |
| Spec B hybrid D = N_p x u, oracle vs forecast fleet, elasticities (O2, 6.6) | `src/hybrid.py` -> `hybrid_intensity_elasticities.csv` |
| LSTM averaged over seeds, train-fold min-max scaling (6.5, 6.8) | `src/lstm.py` (NumPy; PyTorch DLLs are blocked on the project PC) |
| Stage 2: B0 no change, B1 ARIMA, B2 market, B3 demand index (+ beta=1 reference), B4 market + OOF demand (6.9) | `src/price_stage.py` |
| Stage 2 trained on out-of-fold demand forecasts | `demand_oof_series` in `src/demand.py` |
| Errors in months when the price changed | `price_metrics_by_change_month.csv` |
| Expanding window, >= 84 training months, last 24 months untouched (6.10) | `run.py`; selection uses the development window only |
| Forward-chaining hyperparameter tuning with 12-month gap (6.10, Table 9) | `DemandForecaster.tune`, `PriceForecaster.tune_alpha` -> `hyperparameters.csv` |
| MAE, RMSE, MAPE, MASE (m = 12), R2, skill vs seasonal naive (6.11) | `src/evaluation.py` |
| Diebold-Mariano tests (H1, H2, H3) | `demand_dm_tests.csv`, `price_dm_tests.csv`, `hypotheses.csv` |
| ADF/KPSS, Ljung-Box, ARCH-LM, Jarque-Bera (6.5, 7.2) | `stationarity_tests.csv`, `residual_diagnostics.csv` |
| Correlations on log differences and lagged cross-correlations (7.2) | `correlation_matrix.csv`, `lagged_cross_correlation.csv` |
| Permutation importance on held-out folds (7.2) | `permutation_importance.csv` |
| COVID-19 handling (indicators, ex-COVID metrics, excluded-training sensitivity) | `features.py`, `development_ex_covid` window, `sensitivity_analysis.csv` |
| Sensitivity: sample start, COVID, fleet deregistration, density, beta_D, synthetic drivers (7.2) | `src/sensitivity.py` |
| Forecasts with intervals and driver scenarios (O7, Table 12) | `future_forecasts.csv`, `scenario_forecasts.csv` |

## Data: observed versus synthetic

Targets (demand, Delhi price) are **fully observed** and never imputed. Explanatory variables are filled in this order:

1. Official or external observed sources: PPAC, RBI, FRED USD/INR (fills the RBI archive gap), OECD IIP, the IMD rainfall table, and calendar variables.
2. **Synthetic best estimates** for anything still missing: FOB gaps, excise/VAT history, IIP after 2024-03, GDP, fleet stock, registrations, EV share, temperature, 2026 rainfall.

Every value has a `<column>_source_status`; synthetic ones start with `SYNTHETIC_`. They are deterministic and calibrated to public aggregates or observed overlaps, but they are **estimates and must be disclosed as such** in the report. `use_synthetic_drivers: false` in `configs/config.yaml` turns them off. Details are in `docs/DATA_READINESS.md`.

## Repository layout

```
configs/config.yaml          pipeline settings
data/raw/                    archived source files (PPAC, RBI/FRED/OECD in raw/market, IMD table)
data/updates/                audited monthly patches (targets, market, drivers)
data/processed/              monthly master built by prepare_data.py
scripts/                     source ingestion and driver construction
src/                         pipeline modules (data, drivers, features, models, lstm, demand, hybrid,
                             price_stage, evaluation, diagnostics, sensitivity, forecast, figures)
tests/                       pytest suite
app.py, frontend/            local forecast page
```

## Limitations

- Retrospective backtest: PPAC's historical workbook has no row-level publication vintages.
- Synthetic drivers, especially the fleet stock used by the hybrid model, are approximations.
- Delhi retail prices are administered and change rarely, so persistence is hard to beat. A rejection of H3 is a finding, not a failure (report 5.1).
