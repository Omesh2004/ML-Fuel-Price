# Code review and industrial-readiness assessment

**Review date:** 30-Nov-2026  
**Repository:** uploaded `petrol_forecasting_btp_v2` archive  
**Verdict:** code is materially safer and more reproducible after this pass, but the project is **not yet industrial-grade**. The blocker is first and foremost data completeness and point-in-time lineage, not a lack of model complexity.

## 1. What was inspected

- Repository structure, configuration, requirements and run entry points.
- Schema canonicalisation, monthly-index checks, numeric coercion, patch merge, missingness and outlier diagnostics.
- Demand feature engineering, target alignment, direct rolling-origin validation and model pipelines.
- Hybrid fleet × intensity forecast logic.
- Retail-price feature construction, cross-fitted demand input and Stage-2 rolling validation.
- Uploaded BTP mid-semester PDF, data dictionaries, source manifest and synthetic unit tests.
- Latest reachable official PPAC / RBI pages and PPAC-derived dataset metadata.

## 2. Changes made

1. **Added a sourced, versioned demand patch.** Seven PPAC provisional Motor Spirit observations (Apr–Oct 2026) are stored with source URL, publication date and status. The uploaded raw master remains unchanged.
2. **Reconstructed 74 historical monthly pump-price targets.** PPAC's official revision table lists dated Delhi IOC RSP changes through 15-Jun-2017. The effective price was expanded across daily calendar dates and averaged for complete months Apr-2011–May-2017; June 2017 was excluded as partial. Both the revision events and monthly patch are preserved.
3. **Added a separate current-market snapshot.** The Nov-2026 month-to-date crude average and 27-Nov Delhi daily RSP are explicitly kept out of the monthly training table.
4. **Made patch merges non-destructive.** Existing non-null observations are not silently overwritten; out-of-index dates and unsupported columns raise errors.
5. **Improved schema/numeric handling.** Blank canonical aliases can be filled from populated source aliases; comma-separated numeric strings and common missing markers are handled.
6. **Added publication-lag handling to feature construction.** Demand, IIP, GDP, petrol FOB and active fleet can be shifted before lag/rolling feature generation through config.
7. **Fixed a target-availability leakage path.** Rolling-origin training previously accepted demand labels through the forecast-origin month and naïve used the origin-month demand. Under a one-month release-lag assumption, it now trains only on labels available by origin and naïve uses the latest known label. Seasonal naïve is omitted when its required observation would not yet have been released.
8. **Applied the configured release lags in the runner.** Previously the config values were not passed to each evaluator; they are now passed through Stage 1, hybrid and Stage 2 cross-fitting.
9. **Improved metric reporting.** Added sMAPE, WAPE, bias and bias percentage alongside MAE, RMSE, MAPE, MASE and R².
10. **Fixed fleet trend time spacing.** The fleet extrapolator preserves elapsed calendar months when fleet observations contain gaps instead of compressing missing months.
11. **Expanded automated tests.** The suite now checks update conflicts, release-lag alignment, target-availability cutoff, direct- and price-evaluator smoke behaviour, price-origin/target availability, post-patch range validation and real-dataset coverage assertions (7 demand + 74 price rows).
12. **Made the runner fail closed on missing configured inputs.** A missing raw master or configured patch now stops the run rather than silently omitting a data update.
13. **Added per-run provenance manifests.** Each run writes to a unique `artifacts/runs/<run_id>/` folder and records source/config SHA-256 hashes, environment versions, target coverage and explicit stage statuses. A skipped run can no longer be confused with stale forecast CSVs from an earlier run.
14. **Revalidated patch values.** Positive-target, tax, VAT and reconstructed-price coverage constraints are checked after patches as well as on the initial master.
15. **Made the retail-price target publication lag explicit.** The price stage has a separately configurable release lag (default zero for month-end forecasts built from complete daily RSP observations).
16. **Pinned runtime dependencies.** `requirements.txt` now captures the exact dependency versions used in the verified Python 3.13 environment.

## 3. Findings that remain blocking

### A. Target source vintage limits interpretation

- Demand and retail-price targets now cover all 187 model months (2011-04–2026-10) from PPAC sources.
- The final seven demand values are provisional. The historical workbook and daily price PDF do not provide month-level point-in-time vintages or release timestamps.
- Direct demand and price backtests run, but their scores are retrospective diagnostics rather than certified real-time performance.

### B. Market/explanatory data gaps

No local USD/INR, refined-petrol FOB, historical excise/VAT, IIP, GDP or verified active petrol fleet series. The price reconstruction uses a public historical effective-date table, and that page does not supply historical data-vintage snapshots. Crude is observed, but crude alone is not enough to reconstruct pump prices. The pasted all-vehicle count cannot replace petrol-only active stock.

### C. Point-in-time data is still approximate

The code applies conservative month lags, and the demand label has a one-month default release lag. This is safer than same-month access but is **not a certified historical-vintage backtest**. PPAC, RBI, MoSPI and source files may publish late or revise historical values. Store at minimum `observation_month`, `published_at`, `vintage_id`, `status` and `source_url` for every source observation, then train each fold using only the version available on that origin date.

### D. Model matrix is incomplete versus the BTP plan

Current code implements:

- Demand: naïve, seasonal naïve, Ridge, Random Forest and HistGradientBoosting.
- Hybrid: log-linear fleet extrapolation × Ridge-predicted per-vehicle intensity (conditional on real fleet data).
- Price: B0 no-change, B2 market-only Ridge and B4 market plus cross-fitted demand.

Not implemented or not production-validated:

- ARIMA/SARIMA/SARIMAX and XGBoost comparison.
- LSTM sequence model.
- B1 ARIMA and B3 demand-index variants from the BTP design.
- Diebold–Mariano significance tests for forecast loss comparisons.
- Calibrated prediction intervals / conformal intervals.
- Residual autocorrelation, heteroskedasticity and stability diagnostics.
- Nested forward-chaining hyperparameter tuning and a separately locked final holdout.
- Robustness by pre/post-2017 pricing regime, COVID, tax changes and other structural breaks.

The repository should not add complexity until baseline performance can be evaluated on complete real data. A simple model that beats a seasonal-naïve baseline out-of-sample is more useful than a sophisticated model with leakage or unverifiable labels.

### E. Additional operational hardening needed

- Add automated source download jobs with checksums, source timestamps, versioned raw files and idempotent incremental updates. The current manifest hashes local inputs, but there is not yet a production ingestion scheduler.
- Add a schema contract and fail-fast data checks for impossible values, out-of-range dates, duplicates, missing-day coverage and revisions.
- Persist fold-level forecasts, model/config versions, training cutoffs, source vintages and run metadata.
- Add monitoring for upstream data freshness, drift, forecast bias, missingness and failed pipeline runs.
- Pin exact dependency versions and add CI across supported Python versions.
- Document units and conversions carefully; validate the density assumption against an approved OMC/BIS product specification before activating hybrid litres calculations.

## 4. Test and execution result

After the changes:

```text
python -c "import pathlib,py_compile; ..."           -> 12 files compiled
python -m pytest -q                                   -> 25 passed
python prepare_data.py                                -> passed; demand and price 187/187
python run.py                                         -> demand and price metrics generated; hybrid blocked
```

The runner records successful direct-demand and retail-price backtests and blocks the hybrid stage because no verified active petrol-fleet history is available. The scored results are exploratory and current-vintage historical data limits point-in-time interpretation; see `docs/RUN_VERIFICATION.md`.

## 5. Release recommendation

**Suitable now:** academic prototype, data-ingestion/QC scaffold, exploratory retrospective backtests.

**Not suitable now:** production forecasting, business decisions, public accuracy claims, or the claim “industrial standard.”

The highest-value next steps are to obtain point-in-time source vintages, fill the verified explanatory-variable gaps, and compare the implemented models against simple baselines across regimes. Do not treat target coverage alone as proof of operational forecast quality.


## Full-history ingestion utility

`scripts/ingest_ppac_public_sources.py` rebuilds the included PPAC monthly target patches from the archived historical workbook, provisional report, pre-2017 revision events and daily metro RSP PDF. It rejects missing months/days, duplicate keys and invalid values. The separate `scripts/ingest_ppac_sources.py` remains available for Dataful-format CSVs. See `docs/DATA_INGESTION_GUIDE.md`.
