# V2 change log and interpretation

## Why the previous iteration was not good enough

1. Absolute-level ML continued to underforecast demand. The strongest existing demand method was a same-season anchor plus median recent year-over-year drift. Learning the full target level with a small sample was the wrong residual structure.
2. Price Ridge extrapolated historical positive price changes into a period where Delhi pump prices were administratively unchanged for long stretches. The model's raw 12-month forecast was not reliable.
3. The prior B1 monthly-median drift returned zero in a long freeze and therefore duplicated no-change. The new pairwise-median slope benchmark can also legitimately be zero during a freeze; equality with persistence is not a failure if that is what the observed regime implies.
4. The prior price feature grid was too wide for 187 monthly rows and available market coverage. V2 uses fewer features and calibrates the learned log-change forecast on past rolling-origin predictions.

## What to inspect after running

- Demand: `seasonal_drift_36m` vs `seasonal_drift_ridge_residual` by horizon.
- Price: `B0_no_change`, `B1_robust_pairwise_drift`, `B2_ridge_raw_diagnostic`, `B2_ridge_oof_calibrated`, and B4.
- `shrinkage_gamma`: a low value means historical out-of-fold evidence says the raw learned change should be strongly reduced. A value of zero makes the calibrated price forecast equal persistence.
- `calibration_n`: number of historical rolling-origin pairs used for calibrating the coefficient. Do not overinterpret very small counts.

The 24-month final period must not be used to choose feature sets, alpha, gamma rules, or model family. Use the pre-final development backtest for iteration, then collect a fresh prospective evaluation period.
