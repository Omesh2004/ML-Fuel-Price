# Uploaded dataset quality report

## Scope

The original uploaded master remains unchanged. The processed master combines it with verified PPAC target patches and contains 187 continuous monthly rows from 2011-04 through 2026-10.

## Main findings

- Monthly index: 187 unique continuous months; duplicate/gap checks pass.
- All-India Motor Spirit demand: 187/187. The historical workbook supplies 180 months through 2026-03; seven 2026-04–2026-10 values from PPAC's Y2 FY2026-27 report are marked provisional.
- Delhi IOC petrol monthly mean: 187/187. The source consists of 74 pre-June-2017 revision-based means, the June-2017 bridge, and full daily-derived means through 2026-10.
- Indian Basket crude USD/bbl: 187/187 observed.
- USD/INR, refined petrol FOB, historical excise, historical Delhi VAT, IIP, GDP and verified active petrol fleet: not locally populated.
- User-pasted rainfall and vehicle-count source columns remain unverified and excluded from the model feature list.
- November 2026 crude and Delhi RSP remain separate snapshots; neither is a full-month observation.

## Quality policy

No target values are synthetically created, imputed, interpolated or forward-filled. PPAC source status is retained, including the provisional demand tail. The June-2017 price mean is reconciled from the PPAC revision table for 1–15 June and the daily metro report for 16–30 June. Daily prices are averaged only when every calendar day is covered. COVID-era demand shocks and other real observations are retained; outlier diagnostics flag rather than delete observations.

## Model-readiness conclusion

Direct demand and retail-price rolling-origin metrics are now produced. They are exploratory: the PPAC historical workbook does not supply point-in-time revision vintages or month-specific publication timestamps, and several market/explanatory series remain missing. Hybrid demand remains blocked because no verified active petrol-fleet history is available. See `DATA_READINESS.md` and `RUN_VERIFICATION.md` for current coverage and results.
