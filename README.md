# India Petrol Demand & Retail Price Forecasting — audited BTP adaptation

**Audit date: 30 November 2026**  
**Current decision: PPAC demand and Delhi petrol-price targets now cover all 187 model months. Backtests can run, but results use current-vintage historical data and are not point-in-time validated.**

This repository is a reproducible data-preparation and rolling-origin forecasting scaffold. It is not an operationally validated forecast service yet. Historical targets are now populated from PPAC sources, but the available PPAC history is revised/current-vintage data, several explanatory variables remain absent, and the hybrid model still lacks a verified active petrol-fleet series.

## 1. What is in this repository

- `data/raw/petrol_btp_monthly_master_uploaded.csv`: original uploaded monthly master; retained unchanged.
- `data/raw/ppac/`: archived PPAC historical consumption workbook and daily metro RSP PDF used to generate target patches.
- `data/processed/monthly_master.csv`: canonicalised and patched working master.
- `data/updates/ppac_motor_spirit_full_history.csv`: 187 monthly MS-demand observations, 2011-04–2026-10; the final seven are provisional.
- `data/updates/ppac_delhi_petrol_monthly_pre2017.csv` and `data/updates/ppac_delhi_petrol_monthly_2017_06_2026_10.csv`: 187 complete monthly Delhi IOC petrol means, including the June-2017 source bridge.
- `data/updates/current_market_snapshot_2026-11-27.csv`: separate November month-to-date crude snapshot and 27-Nov-2026 Delhi daily petrol price. These are **not** model-month observations.
- `data/metadata/`: source manifest and data dictionary.
- `artifacts/preprocessing/`: missingness, outlier and readiness diagnostics.
- `docs/CODE_REVIEW.md`: code review, changes and remaining production gaps.
- `docs/DATA_READINESS.md`: current target/source coverage and collection requirements.
- `docs/RUN_VERIFICATION.md`: commands and observed verification results.
- `docs/DATA_INGESTION_GUIDE.md`: reproducible ingestion from the archived PPAC historical workbook, provisional report and daily RSP PDF.
- `docs/UPLOADED_DATASET_QUALITY_REPORT.md`: audit of the uploaded inputs.
- `src/`: schema checks, features, direct models, hybrid model, price stage and rolling-origin validation.

## 2. Run it

The audited environment used Python 3.13. Use Python 3.11–3.13 with the pinned dependencies in `requirements.txt`.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
python prepare_data.py
python run.py
python -m pytest -q
```

To run the pipeline and open the local forecast page in one step:

```bash
python start_app.py
```

The script runs `run.py`, starts the forecast server, checks the page and prediction endpoint, then opens the browser. Keep the terminal open while using the app; press Ctrl+C to stop the server.

Start the local HTML forecast page:

```powershell
python prepare_data.py
python app.py
```

Open `http://127.0.0.1:8000`. The page calls the local `/api/predict` endpoint; it supports Delhi petrol only. One-month forecasts use the no-change baseline; 3-, 6- and 12-month forecasts use horizon-specific market-only Ridge predictions. Diesel is intentionally unavailable because no diesel-price target is in the training data.

Schema/QC only:

```bash
python run.py --prepare-only
```

Use a different monthly source file:

```bash
python run.py --data path/to/monthly_master.csv
```

The runner always rebuilds the canonical CSV from `raw_data_path` (or `--data`) and applies every configured versioned patch; it does not treat a previously prepared output as source data. Missing configured inputs fail closed. Patch application fills missing values only and errors on conflicting observed values unless overwrite is explicitly enabled in code.

Each execution receives its own `artifacts/runs/<run_id>/` folder and a `run_manifest.json` with SHA-256 input/config hashes, environment versions, target coverage and stage statuses. Forecast outputs are written only when the corresponding data-readiness gate passes, preventing stale score files from earlier runs being mistaken for current results.

## 3. Rebuild the PPAC target patches

The source reports used for the current patches are archived under `data/raw/ppac/`. To reproduce the monthly patch files:

```bash
python scripts/ingest_ppac_public_sources.py
```

The historical consumption download is a PPAC current-vintage report; PPAC does not provide row-level historical publication dates in that workbook. The final seven demand values are explicitly marked provisional. The November 2026 daily price and crude snapshots remain outside the complete-month master.

## 4. Verified data status (30-Nov-2026)

The modelling master contains **187 consecutive monthly rows, April 2011–October 2026**.

| Series | Local coverage | Treatment |
|---|---:|---|
| Indian Basket crude (USD/bbl) | 187/187 | Observed; usable historical driver |
| All-India Motor Spirit demand (TMT) | 187/187 | PPAC historical workbook through Mar-2026; provisional Y2 report values Apr–Oct 2026 |
| Delhi retail petrol price (INR/litre) | 187/187 | 74 pre-Jun-2017 monthly means from PPAC revisions; June-2017 reconciled; daily PPAC means Jul-2017–Oct-2026 |
| USD/INR | 0/187 | Official RBI source located; not merged |
| Refined petrol FOB | 0/187 | Official PPAC source located; not merged |
| Historical central excise / Delhi VAT | 0/187 | Historical effective-date series incomplete locally |
| Verified active petrol fleet | 0/187 | Not available; pasted total-vehicle count is not a substitute |
| IIP / GDP | 0/187 | Not merged |
| Rainfall / total vehicle count pasted tables | varies | Unverified; excluded from features |

The official PPAC consumption page's Y2 report for FY2026-27 was published **6-Nov-2026**. It reports MS consumption (thousand metric tonnes) of April 3,684; May 3,910; June 3,784; July 3,815; August 3,836; September 3,669; and October 3,795. PPAC labels the figures provisional and notes MS sales include ethanol blending. The historical workbook supplies 180 monthly rows from April 2011 through March 2026; its current revision vintage and per-month publication dates are not stated.

The pre-2017 Delhi IOC petrol target was reconstructed from PPAC's official dated revision table. Each effective price was applied to its calendar days and averaged for complete months. The public daily metro PDF contains 3,452 consecutive Delhi petrol observations from 16-Jun-2017 through 27-Nov-2026. June 2017 is bridged using the revision table for 1–15 June and the PDF for 16–30 June; only complete months through October 2026 are model targets. The PDF's 27-Nov-2026 value of **₹102.12/litre** is a daily snapshot, not a November monthly average.

The November 2026 Indian Basket crude value of **USD 93.4118/bbl** is the partial-month average shown in the PPAC workbook posted 25-Nov-2026. It is kept in the separate snapshot file, not added to a dataset ending October.

### Source links

- [PPAC monthly consumption of petroleum products](https://ppac.gov.in/consumption/products-wise)
- [Open Government Data monthly petroleum-consumption resource](https://data.gov.in/resource/monthly-consumption-petroleum-products)
- [PPAC Delhi IOC RSP revision table through 15-Jun-2017](https://ppac.gov.in/retail-selling-price-rsp-of-petrol-diesel-and-domestic-lpg/rsp-of-petrol-and-diesel-at-delhi-up-to-15-6-2017)
- [PPAC metro-city RSP history since 16-Jun-2017](https://ppac.gov.in/retail-selling-price-rsp-of-petrol-diesel-and-domestic-lpg/rsp-of-petrol-and-diesel-in-metro-cities-since-16-6-2017)
- [PPAC RSP for metro cities since 16-Jun-2017](https://ppac.gov.in/retail-selling-price-rsp-of-petrol-diesel-and-domestic-lpg/rsp-of-petrol-and-diesel-in-metro-cities-since-16-6-2017)
- [PPAC international refined petrol FOB](https://ppac.gov.in/prices/international-prices-of-petrol)
- [RBI reference-rate archive](https://www.rbi.org.in/Scripts/ReferenceRateArchive.aspx)
- [PPAC central excise and customs tariff table](https://ppac.gov.in/prices/central-excise-and-customs-tariff-table-on-major-petroleum-products)
- [PPAC VAT/sales-tax/GST rates](https://ppac.gov.in/prices/vat-sales-tax-gst-rates)
- [MoSPI IIP](https://esankhyiki.mospi.gov.in/macroindicators?product=iip)
- [MoSPI National Accounts](https://mospi.gov.in/product/more/6-Data)
- [VAHAN public dashboard](https://analytics.parivahan.gov.in/analytics/publicdashboard/vahan?lang=en)

The source reports are archived and the generated patches are reproducible with `scripts/ingest_ppac_public_sources.py`. No values were interpolated or taken from search snippets. The daily November 2026 partial month is excluded. Historical workbook and PDF vintages do not provide point-in-time release histories, so rolling-origin metrics are retrospective diagnostics, not a certified real-time backtest.

## 5. Data and preprocessing rules

1. **Schema normalisation:** source aliases are mapped to canonical model fields while original columns remain for lineage.
2. **Monthly integrity:** parse month-start keys, sort, reject duplicates and reject calendar gaps.
3. **Numeric coercion:** remove common thousands separators; invalid numeric strings become missing and are reported.
4. **Derived crude INR:** compute only when same-month crude USD and USD/INR observations both exist. Crude is not a substitute for refined petrol FOB.
5. **Target protection:** do not zero-fill, forward-fill, interpolate or globally impute the supervised targets.
6. **Auxiliary verification:** unverified rainfall and total vehicle counts are excluded. A registration count is not an estimate of active petrol-fleet stock.
7. **Tax history:** VAT, excise and total tax remain separate until dated revisions and the tax base are verified. A current tax snapshot is not backfilled historically.
8. **Outliers:** flag for review; do not automatically trim COVID, policy, supply or other real-world shocks.
9. **Fold-local transforms:** medians, missingness indicators and scaling are fitted inside the chronological training fold.
10. **Publication timing:** default source lags are configured in `configs/config.yaml`. Demand labels also use a one-month conservative publication lag in rolling validation. These are assumptions, not a substitute for point-in-time release timestamps.
11. **Incomplete month:** November-2026 MTD values stay outside the monthly modelling table.

## 6. Current model scope

- **Stage 1 direct demand:** naïve, seasonal-naïve and 36-month median seasonal-drift baselines, Ridge, Random Forest and HistGradientBoosting. The seasonal-drift model adds a trailing median year-over-year change to the last available same-season value; it is reported as a challenger, not automatically selected.
- **Hybrid demand:** fleet × fuel-intensity design; disabled unless demand and verified active petrol-fleet history are sufficient.
- **Stage 2 price:** B0 no-change, B2 market-only Ridge and B4 market plus cross-fitted demand where Stage 1 history is sufficient.
- **Local HTML forecast UI:** select petrol and a 1/3/6/12-month horizon; the local Python server returns the model prediction as JSON. It does not expose a diesel option or serve forecasts beyond Delhi.
- **Validation:** expanding-window rolling origin for horizons 1, 3, 6 and 12 months; the standard report scores the last 24 target months; minimum 84-month initial history; no random shuffle. A separate development check used 48 rolling target months ending 2024-10, with later months excluded.
- **Metrics:** MAE, MSE, RMSE, MAPE, sMAPE, WAPE, bias, bias percentage, MASE and R² where defined.

In the pre-holdout development check (2020-11–2024-10), seasonal drift improved demand RMSE consistently at six months (259.7 TMT versus 381.0 for naïve); naïve remained marginally better at three months and better at one and twelve months. Keep the per-horizon baseline comparison rather than assuming one model wins everywhere. The standard 2024-11–2026-10 holdout was already inspected before this candidate was added, so its updated scores are exploratory and not independent confirmation.

The retail-price stage requires a complete final 24-month holdout, including both the forecast-origin and target price. Historical training pairs alone do not unlock scoring.

This is not yet the full model matrix in the BTP proposal. ARIMA/SARIMAX, XGBoost, LSTM, Diebold–Mariano comparison, forecast intervals, residual diagnostics, nested hyperparameter tuning and a locked final holdout still need to be implemented and validated. See `docs/CODE_REVIEW.md`.

## 7. Readiness gate

With the included PPAC patches, `python run.py` runs direct demand and retail-price backtests and reports MSE, RMSE, R² and related metrics. Hybrid demand remains blocked because verified active petrol-fleet history is absent. Treat the direct-model metrics as exploratory: the target series is complete, but PPAC current-vintage revisions and missing auxiliary covariates limit claims about historical real-time performance. See [docs/RUN_VERIFICATION.md](docs/RUN_VERIFICATION.md) for the latest scores.

Do not claim the system is industrial-grade until point-in-time target and feature vintages are available, the planned model matrix has been implemented, the rolling backtest has been inspected, and metrics beat simple baselines consistently across horizons and relevant regimes.
