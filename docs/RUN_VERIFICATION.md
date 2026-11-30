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

“Completed” in the manifest means the pipeline ran successfully; the hybrid stage remains explicitly blocked.
