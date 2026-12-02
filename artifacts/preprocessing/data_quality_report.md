# Preprocessing and model-readiness report

- Monthly rows: 187
- Period: 2011-04 to 2026-10
- Monthly key: unique and gap-checked
- Schema aliases: applied where source columns existed
- Update patch applied: `data\updates\ppac_motor_spirit_full_history.csv, data\updates\ppac_delhi_petrol_monthly_pre2017.csv, data\updates\ppac_delhi_petrol_monthly_2017_06_2026_10.csv, data\updates\rbi_usd_inr_monthly.csv, data\updates\ppac_petrol_fob_monthly.csv, data\updates\external_observed_drivers_monthly.csv, data\updates\synthetic_drivers_monthly.csv`
- Missing values imputed in saved master: 0
- Target values invented or interpolated: 0
- Outliers: flagged for review only; no rows removed or winsorised

## Target availability
| Target | Observed | Missing |
|---|---:|---:|
| `demand_tmt` | 187 | 0 |
| `retail_price_inr_litre` | 187 | 0 |

- Demand source-status counts: {'OBSERVED_PPAC_HISTORICAL_REPORT': 180, 'PROVISIONAL_PPAC_REPORT': 7}
- Price source-status counts: {'OBSERVED_PPAC_DAILY_RSP': 112, 'RECONSTRUCTED_PPAC_REVISION_TABLE': 74, 'RECONCILED_PPAC_REVISION_AND_DAILY_RSP': 1}

## Variable classification (observed / derived / synthetic estimate)
| Variable | Filled | Observed or derived | Synthetic estimate | Class |
|---|---:|---:|---:|---|
| `central_excise_inr_litre` | 187/187 | 0 | 187 | SYNTHETIC_ESTIMATE |
| `crude_inr_bbl` | 187/187 | 187 | 0 | OBSERVED_OR_DERIVED |
| `crude_usd_bbl` | 187/187 | 187 | 0 | OBSERVED_OR_DERIVED |
| `delhi_vat_rate_pct` | 187/187 | 0 | 187 | SYNTHETIC_ESTIMATE |
| `demand_tmt` | 187/187 | 187 | 0 | OBSERVED_OR_DERIVED |
| `diwali_month` | 187/187 | 187 | 0 | OBSERVED_OR_DERIVED |
| `ev_share` | 187/187 | 0 | 187 | SYNTHETIC_ESTIMATE |
| `gdp_real` | 187/187 | 0 | 187 | SYNTHETIC_ESTIMATE |
| `holidays` | 187/187 | 187 | 0 | OBSERVED_OR_DERIVED |
| `iip_index` | 187/187 | 156 | 31 | OBSERVED_PLUS_SYNTHETIC_GAP_FILL |
| `petrol_fleet_vehicles` | 187/187 | 0 | 187 | SYNTHETIC_ESTIMATE |
| `petrol_fob_usd_bbl` | 187/187 | 60 | 127 | OBSERVED_PLUS_SYNTHETIC_GAP_FILL |
| `rainfall_mm` | 187/187 | 177 | 10 | OBSERVED_PLUS_SYNTHETIC_GAP_FILL |
| `retail_price_inr_litre` | 187/187 | 187 | 0 | OBSERVED_OR_DERIVED |
| `tax_change_month` | 187/187 | 187 | 0 | OBSERVED_OR_DERIVED |
| `temperature_c` | 187/187 | 0 | 187 | SYNTHETIC_ESTIMATE |
| `usd_inr` | 187/187 | 187 | 0 | OBSERVED_OR_DERIVED |
| `vehicle_registrations` | 187/187 | 0 | 187 | SYNTHETIC_ESTIMATE |
| `weekend_days` | 187/187 | 187 | 0 | OBSERVED_OR_DERIVED |
| `working_days` | 187/187 | 187 | 0 | OBSERVED_OR_DERIVED |

Synthetic values are deterministic best estimates (status prefix `SYNTHETIC_`) used only for
explanatory variables. They must be disclosed as estimates; targets are never synthetic.

## Preprocessing policy
1. Source names are mapped to canonical model names; original source columns remain for traceability.
2. Targets (demand, Delhi price) are never zero-filled, interpolated, forward-filled or synthesised.
3. Explanatory-variable gaps are filled first from external observed sources (FRED USD/INR, OECD IIP, IMD rainfall, calendar), then from labelled synthetic estimates when `use_synthetic_drivers` is true. Each value's `<column>_source_status` records which.
4. Any remaining feature gaps are handled by median imputation with missingness indicators fitted inside each training fold only.
5. Extreme values are flagged, not removed. COVID-19, policy and market shocks are kept, with indicator variables.
6. The raw pasted vehicle-count column is all-vehicle Vahan registrations with incomplete early coverage; it is used only for the seasonal shape of the synthetic registration series, never as fleet stock.
7. Crude INR/bbl is derived only from same-month crude USD/bbl and USD/INR.
8. Publication lags are applied before feature construction; row-level release vintages are still unavailable, so backtests are retrospective.

## Model readiness
Both target columns have observed values. Verify release-date/vintage availability before treating backtests as operational real-time forecasts.

## Outputs
- Standardised master: `data\processed\monthly_master.csv`
- Missingness report: `artifacts\preprocessing\missingness_report.csv`
- Outlier diagnostics: `artifacts\preprocessing\outlier_diagnostics.csv`

The cleaned master is a schema-standardised source table, not an imputed modelling matrix. Feature imputation is performed only within chronological training folds.
