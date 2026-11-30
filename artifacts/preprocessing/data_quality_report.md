# Preprocessing and model-readiness report

- Monthly rows: 187
- Period: 2011-04 to 2026-10
- Monthly key: unique and gap-checked
- Schema aliases: applied where source columns existed
- Update patch applied: `data\updates\ppac_motor_spirit_full_history.csv, data\updates\ppac_delhi_petrol_monthly_pre2017.csv, data\updates\ppac_delhi_petrol_monthly_2017_06_2026_10.csv`
- Missing values imputed in saved master: 0
- Target values invented or interpolated: 0
- Outliers: flagged for review only; no rows removed or winsorised

## Target availability
| Target | Observed | Missing |
|---|---:|---:|
| `demand_tmt` | 187 | 0 |
| `retail_price_inr_litre` | 187 | 0 |

## Verified source coverage in this upload
- Indian Basket crude USD/bbl: 187/187
- USD/INR: 0/187
- International petrol FOB: 0/187
- Demand source-status counts: {'OBSERVED_PPAC_HISTORICAL_REPORT': 180, 'PROVISIONAL_PPAC_REPORT': 7}
- Price source-status counts: {'OBSERVED_PPAC_DAILY_RSP': 112, 'RECONSTRUCTED_PPAC_REVISION_TABLE': 74, 'RECONCILED_PPAC_REVISION_AND_DAILY_RSP': 1}
- Other verified auxiliary model series detected: none

## Preprocessing policy
1. Source names are mapped to canonical model names; original source columns remain for traceability.
2. Missing targets are not zero-filled, interpolated, or forward-filled.
3. Missing explanatory variables remain missing in the master. Median imputation and missingness indicators are fitted inside each training fold only.
4. Extreme values are flagged, not automatically removed. COVID-19, policy and real market shocks must remain unless a source error is proven.
5. The user-pasted rainfall and vehicle-count columns are explicitly unverified and excluded from model features by default.
6. VAT percentage, excise INR/litre and total tax must remain separate until historical effective-date and price-base information is verified.
7. Crude INR/bbl is derived only when both crude USD/bbl and USD/INR are available for the same month.
8. Known-late monthly explanatory series use conservative publication lags in feature engineering; release-date vintages are still required for a certified point-in-time backtest.

## Model readiness
Both target columns have observed values. Verify release-date/vintage availability before treating backtests as operational real-time forecasts.

## Outputs
- Standardised master: `data\processed\monthly_master.csv`
- Missingness report: `artifacts\preprocessing\missingness_report.csv`
- Outlier diagnostics: `artifacts\preprocessing\outlier_diagnostics.csv`

The cleaned master is a schema-standardised source table, not an imputed modelling matrix. Feature imputation is performed only within chronological training folds.
