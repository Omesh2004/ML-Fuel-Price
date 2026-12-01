# Run verification

**Verification date:** 30-Nov-2026

Environment: Python 3.13.14; pandas 2.2.3; NumPy 2.3.5; scikit-learn 1.8.0; PyYAML 6.0.3; pytest 9.0.2; xlrd 2.0.2; pypdf 7.2.0.

Commands run from the project root:

```powershell
python scripts/ingest_ppac_public_sources.py
python prepare_data.py
python run.py
python -m pytest -q
```

Results:

- PPAC ingestion: 187 complete monthly MS demand values and 113 complete monthly Delhi price means were built. Together with the existing pre-June-2017 price patch, both targets cover all 187 months from 2011-04 through 2026-10.
- Preparation: passed; demand 187/187, Delhi petrol price 187/187, Indian Basket crude 187/187. USD/INR, refined petrol FOB and verified active petrol fleet remain absent.
- Python compilation: the changed modules loaded and ran through the full test suite.
- Automated tests: **26 passed** (`python -m pytest -q`).
- Latest pipeline run: `artifacts/runs/20261129T211715Z_f46c947f/`; direct demand and retail-price stages succeeded, hybrid demand was blocked because no verified active petrol-fleet history exists.
- Scored holdout: 24 months, 2024-11 through 2026-10. MSE is now included in the exported metrics.

## Pre-holdout development check

To avoid choosing a demand method based on the already-inspected 2024-11–2026-10 period, the dataset was truncated at 2024-10 and evaluated over 48 expanding-origin target months (2020-11–2024-10). This is still a retrospective check on current-vintage PPAC data, not a point-in-time backtest.

Demand RMSE (TMT) across the 48 target months:

| Horizon | Naive | Seasonal drift, trailing 36m median | Better development candidate |
|---|---:|---:|---|
| 1 month | 217.3 | 262.9 | Naive |
| 3 months | 262.2 | 262.4 | Naive (near tie) |
| 6 months | 381.0 | 259.7 | Seasonal drift |
| 12 months | 360.9 | 398.8 | Naive |

The six-month improvement also appeared in both consecutive 24-month blocks: seasonal-drift RMSE was 351.6 vs 497.8 TMT in 2020-11–2022-10 and 105.9 vs 206.0 TMT in 2022-11–2024-10. The new method is retained as a challenger for all horizons, but evidence supports preferring it only at six months so far.

## Latest pipeline holdout diagnostic

The 2024-11–2026-10 holdout had already been inspected before the seasonal-drift candidate was added. These updated demand metrics are therefore post-hoc diagnostics, not independent evidence for generalization. Demand errors are in TMT; price errors are in INR/litre; R² is unitless.

| Target | Horizon | Model | MSE | RMSE | R² |
|---|---:|---|---:|---:|---:|
| Demand | 1 month | Seasonal drift 36m | 4,383.990 | 66.212 | 0.880 |
| Demand | 3 months | Seasonal drift 36m | 4,424.479 | 66.517 | 0.878 |
| Demand | 6 months | Seasonal drift 36m | 4,241.647 | 65.128 | 0.883 |
| Demand | 12 months | Seasonal drift 36m | 6,422.589 | 80.141 | 0.824 |
| Delhi price | 1 month | No-change baseline | 1.182 | 1.087 | 0.867 |
| Delhi price | 3 months | Market-only Ridge | 4.758 | 2.181 | 0.464 |
| Delhi price | 6 months | Market-only Ridge | 7.140 | 2.672 | 0.195 |
| Delhi price | 12 months | Market-only Ridge | 5.529 | 2.351 | 0.377 |

For comparison, the naive demand RMSE on the same inspected holdout was 173.224, 228.041, 211.952 and 299.465 TMT at horizons 1, 3, 6 and 12, respectively. Do not select or claim the seasonal-drift method based on this post-hoc difference; continue using the pre-holdout development comparison and collect future observations for a truly new test.

Price models were not changed: the no-change baseline remains strongest at one month, while market-only Ridge has the best RMSE among evaluated models at 3, 6 and 12 months. Additional credible price drivers (FX, refined petrol FOB and dated tax history) are still needed before more complex price models are justified.

The results are exploratory, not proof of a high-accuracy forecasting system. PPAC histories use current-vintage revisions, and the latest seven demand months are provisional. Neither source set provides point-in-time historical vintages. Scores therefore do not establish what could have been forecast using only information available at each historical origin.

Full metric rows and forecast details:

- `artifacts/runs/20261129T211715Z_f46c947f/demand_direct_metrics.csv`
- `artifacts/runs/20261129T211715Z_f46c947f/price_stage_metrics.csv`
- `artifacts/runs/20261129T211715Z_f46c947f/run_manifest.json`

## Development-based price forecast selection (1-Dec-2026)

Before the final 24-month holdout, the price candidates were compared over 48 rolling target months (2020-11–2024-10), also split into consecutive 24-month blocks. The no-change baseline had lower RMSE than market-only Ridge at 3, 6 and 12 months in the full development window and in both blocks. It produced the same displayed estimate for every horizon, however, so the local forecast UI now uses no-change for one month and horizon-specific Ridge predictions for 3, 6 and 12 months. This improves the usefulness of the displayed horizons, but the development metrics below do not establish that Ridge is more accurate. The rolling evaluation still reports all candidates.

Development RMSE, INR/litre, by block:

| Horizon | Nov-2020–Oct-2022: no-change / Ridge | Nov-2022–Oct-2024: no-change / Ridge |
|---:|---:|---:|
| 3 months | 6.191 / 8.797 | 0.646 / 2.450 |
| 6 months | 8.638 / 13.572 | 1.537 / 4.779 |
| 12 months | 15.029 / 25.316 | 2.882 / 6.049 |

Across the full 48-month development window, no-change also had higher R² than Ridge at each horizon: 0.081 vs -0.978 (3 months), -0.826 vs -3.911 (6 months), and -4.554 vs -15.070 (12 months). R² is still negative at 6 and 12 months, so the relative improvement does not mean those longer-horizon forecasts are strong.

The multi-month model is an exploratory forecast, not a validated accuracy improvement; the available historical predictors remain incomplete. Verified FX, refined-petrol and dated tax history remain important data gaps. Avoid changing model selection based on the already-inspected final holdout; use new future observations for independent confirmation.

“Completed” in the manifest means the pipeline ran successfully; the hybrid stage remains explicitly blocked.

## Presentation-ready tables — run 20261201T181456Z_51ba8449

These metrics use the 24-month holdout from 2024-11 through 2026-10. The first table shows the lowest-RMSE model for each target and horizon among candidates with complete 24-month coverage. At 12 months, B4 has only 20 forecasts and is excluded from that best-model comparison; its metrics remain in the full table.

### Best model by target and horizon

| Target | Horizon | Best full-coverage model | n | RMSE | R² |
|---|---:|---|---:|---:|---:|
| Demand (TMT) | 1 month | Seasonal drift (36m) | 24 | 66.212 | 0.880 |
| Demand (TMT) | 3 months | Seasonal drift (36m) | 24 | 66.517 | 0.878 |
| Demand (TMT) | 6 months | Seasonal drift (36m) | 24 | 65.128 | 0.883 |
| Demand (TMT) | 12 months | Seasonal drift (36m) | 24 | 80.141 | 0.824 |
| Delhi price (INR/litre) | 1 month | B0 no-change | 24 | 1.087 | 0.867 |
| Delhi price (INR/litre) | 3 months | B2 market-only Ridge | 24 | 2.181 | 0.464 |
| Delhi price (INR/litre) | 6 months | B2 market-only Ridge | 24 | 2.672 | 0.195 |
| Delhi price (INR/litre) | 12 months | B2 market-only Ridge | 24 | 2.351 | 0.377 |

### Full model metrics

All errors are in the target's units: TMT for demand and INR/litre for price. Percent metrics are percentages. Values are rounded to three decimals here; the linked CSVs contain full precision.

| Target | Horizon (months) | Model | n | MAE | MSE | RMSE | MAPE % | sMAPE % | WAPE % | Bias | Bias % | MASE | R² |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Delhi price (INR/litre) | 1 | B0 no-change | 24 | 0.308 | 1.182 | 1.087 | 0.307 | 0.313 | 0.320 | -0.308 | -0.320 | 0.052 | 0.867 |
| Delhi price (INR/litre) | 1 | B4 market + demand | 24 | 0.984 | 2.979 | 1.726 | 1.017 | 1.009 | 1.021 | 0.377 | 0.391 | 0.167 | 0.664 |
| Delhi price (INR/litre) | 1 | B2 market-only Ridge | 24 | 1.359 | 4.530 | 2.128 | 1.398 | 1.393 | 1.410 | -0.153 | -0.158 | 0.231 | 0.489 |
| Delhi price (INR/litre) | 3 | B0 no-change | 24 | 0.925 | 5.684 | 2.384 | 0.911 | 0.940 | 0.959 | -0.925 | -0.959 | 0.156 | 0.359 |
| Delhi price (INR/litre) | 3 | B2 market-only Ridge | 24 | 1.631 | 4.758 | 2.181 | 1.677 | 1.697 | 1.692 | -1.101 | -1.142 | 0.275 | 0.464 |
| Delhi price (INR/litre) | 3 | B4 market + demand | 24 | 1.849 | 5.589 | 2.364 | 1.922 | 1.895 | 1.918 | 1.522 | 1.579 | 0.312 | 0.370 |
| Delhi price (INR/litre) | 6 | B0 no-change | 24 | 1.662 | 11.594 | 3.405 | 1.634 | 1.692 | 1.724 | -1.662 | -1.724 | 0.277 | -0.307 |
| Delhi price (INR/litre) | 6 | B2 market-only Ridge | 24 | 2.209 | 7.140 | 2.672 | 2.264 | 2.292 | 2.291 | -1.174 | -1.218 | 0.368 | 0.195 |
| Delhi price (INR/litre) | 6 | B4 market + demand | 24 | 2.386 | 7.721 | 2.779 | 2.461 | 2.439 | 2.474 | 1.067 | 1.107 | 0.397 | 0.130 |
| Delhi price (INR/litre) | 12 | B2 market-only Ridge | 24 | 1.695 | 5.529 | 2.351 | 1.716 | 1.734 | 1.758 | -0.575 | -0.597 | 0.272 | 0.377 |
| Delhi price (INR/litre) | 12 | B4 market + demand | 20 | 1.871 | 5.758 | 2.399 | 1.894 | 1.918 | 1.933 | -1.120 | -1.157 | 0.308 | 0.424 |
| Delhi price (INR/litre) | 12 | B0 no-change | 24 | 2.025 | 12.258 | 3.501 | 2.017 | 2.071 | 2.100 | -1.304 | -1.352 | 0.325 | -0.382 |
| Demand (TMT) | 1 | Seasonal drift (36m) | 24 | 55.865 | 4383.990 | 66.212 | 1.557 | 1.558 | 1.562 | -5.575 | -0.156 | 0.265 | 0.880 |
| Demand (TMT) | 1 | Naive | 24 | 148.185 | 30006.625 | 173.224 | 4.161 | 4.208 | 4.144 | -37.636 | -1.052 | 0.702 | 0.176 |
| Demand (TMT) | 1 | Ridge | 24 | 186.965 | 53741.330 | 231.822 | 5.109 | 5.288 | 5.228 | -141.856 | -3.967 | 0.886 | -0.476 |
| Demand (TMT) | 1 | Random forest | 24 | 198.915 | 50031.307 | 223.677 | 5.474 | 5.656 | 5.563 | -182.388 | -5.100 | 0.943 | -0.374 |
| Demand (TMT) | 1 | Seasonal naive | 24 | 224.886 | 54651.078 | 233.776 | 6.290 | 6.511 | 6.289 | -224.886 | -6.289 | 1.066 | -0.501 |
| Demand (TMT) | 1 | HistGradientBoosting | 24 | 265.690 | 85684.989 | 292.720 | 7.310 | 7.640 | 7.430 | -256.665 | -7.178 | 1.259 | -1.354 |
| Demand (TMT) | 3 | Seasonal drift (36m) | 24 | 55.198 | 4424.479 | 66.517 | 1.535 | 1.538 | 1.544 | -7.496 | -0.210 | 0.261 | 0.878 |
| Demand (TMT) | 3 | Naive | 24 | 180.545 | 52002.591 | 228.041 | 5.028 | 5.108 | 5.049 | -79.032 | -2.210 | 0.854 | -0.428 |
| Demand (TMT) | 3 | Ridge | 24 | 223.279 | 67047.233 | 258.935 | 6.118 | 6.374 | 6.244 | -215.324 | -6.022 | 1.056 | -0.842 |
| Demand (TMT) | 3 | Seasonal naive | 24 | 224.886 | 54651.078 | 233.776 | 6.290 | 6.511 | 6.289 | -224.886 | -6.289 | 1.064 | -0.501 |
| Demand (TMT) | 3 | Random forest | 24 | 242.829 | 74384.115 | 272.735 | 6.684 | 6.969 | 6.791 | -230.420 | -6.444 | 1.149 | -1.043 |
| Demand (TMT) | 3 | HistGradientBoosting | 24 | 286.809 | 98560.051 | 313.943 | 7.881 | 8.265 | 8.021 | -286.120 | -8.001 | 1.357 | -1.707 |
| Demand (TMT) | 6 | Seasonal drift (36m) | 24 | 53.438 | 4241.647 | 65.128 | 1.484 | 1.487 | 1.494 | -8.431 | -0.236 | 0.252 | 0.883 |
| Demand (TMT) | 6 | Naive | 24 | 186.958 | 44923.858 | 211.952 | 5.170 | 5.308 | 5.228 | -134.631 | -3.765 | 0.882 | -0.234 |
| Demand (TMT) | 6 | Ridge | 24 | 203.944 | 54997.314 | 234.515 | 5.659 | 5.873 | 5.703 | -192.981 | -5.397 | 0.963 | -0.511 |
| Demand (TMT) | 6 | Seasonal naive | 24 | 224.886 | 54651.078 | 233.776 | 6.290 | 6.511 | 6.289 | -224.886 | -6.289 | 1.061 | -0.501 |
| Demand (TMT) | 6 | Random forest | 24 | 259.372 | 81957.262 | 286.282 | 7.175 | 7.499 | 7.253 | -253.513 | -7.089 | 1.224 | -1.251 |
| Demand (TMT) | 6 | HistGradientBoosting | 24 | 336.303 | 129028.517 | 359.205 | 9.308 | 9.824 | 9.405 | -336.303 | -9.405 | 1.587 | -2.544 |
| Demand (TMT) | 12 | Seasonal drift (36m) | 24 | 66.091 | 6422.589 | 80.141 | 1.879 | 1.893 | 1.848 | -20.226 | -0.566 | 0.314 | 0.824 |
| Demand (TMT) | 12 | Naive | 24 | 246.754 | 89679.443 | 299.465 | 6.797 | 7.150 | 6.900 | -246.754 | -6.900 | 1.170 | -1.463 |
| Demand (TMT) | 12 | Ridge | 24 | 247.147 | 78134.359 | 279.525 | 6.797 | 7.102 | 6.911 | -247.019 | -6.908 | 1.172 | -1.146 |
| Demand (TMT) | 12 | Random forest | 24 | 366.188 | 152316.291 | 390.277 | 10.101 | 10.704 | 10.240 | -366.188 | -10.240 | 1.737 | -3.184 |
| Demand (TMT) | 12 | HistGradientBoosting | 24 | 483.240 | 251843.591 | 501.840 | 13.409 | 14.442 | 13.514 | -483.240 | -13.514 | 2.292 | -5.918 |

Exact full-precision metric exports: [demand_direct_metrics.csv](../artifacts/runs/20261201T181456Z_51ba8449/demand_direct_metrics.csv) and [price_stage_metrics.csv](../artifacts/runs/20261201T181456Z_51ba8449/price_stage_metrics.csv). These are retrospective diagnostics on the already-inspected holdout, not independent evidence of future accuracy.
