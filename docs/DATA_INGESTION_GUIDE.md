# PPAC target-history ingestion guide

The project uses PPAC reports for its monthly All-India Motor Spirit (MS) demand target and Delhi IOC petrol retail-price target. Source values are not interpolated, extrapolated, or filled from search-result snippets.

## Archived source files

- `data/raw/ppac/1789369843_PT_Consumption_English.xls`: PPAC historical consumption workbook. Its year sheets include complete monthly MS rows through FY2025–26. PPAC's download may require a user account; obtain it through the official site and do not share account credentials.
- `data/updates/ppac_motor_spirit_2026_27.csv`: PPAC FY2026–27 Y2 report values for April–October 2026. PPAC labels these values provisional.
- `data/raw/ppac/ppac_daily_metro_rsp_through_2026-11-27.pdf`: PPAC daily metro RSP table, posted 27-Nov-2026. Delhi Petrol is the first petrol-price column.
- `data/updates/ppac_delhi_petrol_revision_events_pre2017.csv`: PPAC Delhi IOC petrol revisions effective through 15-Jun-2017.

The historical workbook's publisher revision vintage and month-specific publication dates are not stated. Its historical values are therefore current-vintage observations, not point-in-time archived releases. The 2026–27 values are rounded provisional report values in thousand metric tonnes.

## Rebuild the monthly patches

Install the pinned dependencies if needed, then run from the project root:

```powershell
python -m pip install -r requirements.txt
python scripts/ingest_ppac_public_sources.py
```

The script validates every requested month and writes:

- `data/updates/ppac_motor_spirit_full_history.csv`: 187 monthly values, 2011-04 through 2026-10.
- `data/updates/ppac_delhi_petrol_monthly_2017_06_2026_10.csv`: 113 complete monthly means, June 2017 through October 2026.

It reconciles June 2017 using the official effective-date revision table for 1–15 June and the daily metro PDF for 16–30 June. For later months, it averages the Delhi IOC Petrol daily value across every calendar day. Any missing day, duplicate date, non-positive value, duplicate month, or missing demand month causes ingestion to fail rather than producing a partial patch.

The pre-June-2017 price patch remains separate and supplies 74 complete monthly means from April 2011 through May 2017. Together, the two price patches cover every month through October 2026. November 2026 is excluded because its daily source is partial.

## Prepare and run the models

`configs/config.yaml` and `prepare_data.py` already point to the generated patches. Rebuild the data and run the backtest with:

```powershell
python prepare_data.py
python run.py
python -m pytest -q
```

The run manifest records coverage and stage readiness. Direct demand and price metrics can be generated with the complete targets; hybrid demand remains unavailable until a verified active petrol-fleet history is supplied.

## Build the weekly dataset

The canonical model master remains monthly. To produce a separate Monday-Sunday weekly table, run:

```powershell
python scripts/build_weekly_dataset.py
```

This writes `data/processed/weekly_master.csv` without changing the monthly master or existing model frequency. Weekly Delhi prices are means of the daily PPAC values; pre-June-2017 values are reconstructed from official effective-date revision events. Weekly demand is **estimated**, not observed weekly demand: each PPAC monthly total is distributed uniformly over its calendar days, then summed into weeks. Weeks crossing month boundaries combine the proportional daily allocations from each month. The CSV includes coverage-day counts and status/method columns; partial edge weeks are identifiable, and demand is blank beyond the latest month with reported demand. The 2026-04 through 2026-10 demand inputs remain provisional.

To train and evaluate weekly models on a chronological fixed-origin holdout (last 20% by default), run:

```powershell
python scripts/train_test_weekly.py
```

Metrics and test forecasts are saved to `results/weekly/weekly_model_metrics.csv` and `results/weekly/weekly_test_forecasts.csv`. The evaluation compares ridge, random forest and histogram gradient boosting with last-week and 52-week seasonal-naive baselines. Forecasts are recursive across the holdout, so test-period targets are not fed back into later predictions. Demand metrics are only agreement scores against the monthly-to-weekly allocation estimates; they are not validation of true weekly fuel demand. Price metrics use complete weeks of daily-price averages.

## Interpretation limits

1. The target is PPAC-reported All-India MS consumption in TMT. PPAC notes that MS sales include ethanol blending; it is not a pure petrol-litre series.
2. The historical workbook is a current revision. Without historical vintages and observation-specific publication dates, rolling-origin scores are retrospective diagnostics, not a fully point-in-time backtest.
3. April–October 2026 demand values are provisional. Keep their source status visible and avoid presenting them as finalized data.
4. The retail-price target is Delhi IOC Petrol, not a national or metro-weighted price. Daily arithmetic means give every calendar day equal weight.
5. Existing explanatory-variable gaps remain. Crude is not a substitute for refined petrol FOB; current tax snapshots are not tax histories; total vehicle registrations are not an active petrol fleet.
6. The optional `scripts/ingest_ppac_sources.py` still supports Dataful-format CSVs, but the canonical patches in this project are built from the archived PPAC sources above.
