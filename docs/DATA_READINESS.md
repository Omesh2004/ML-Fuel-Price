# Data readiness

**Status (02-Dec-2026):** both targets and all explanatory variables cover the 187 modelling months (2011-04 to 2026-10). Targets are fully observed. Several explanatory variables are partly or wholly **synthetic estimates**, labelled value-by-value in `<column>_source_status`.

## Targets (never imputed or synthesised)

| Target | Coverage | Source |
|---|---:|---|
| All-India Motor Spirit demand | 187/187 | PPAC historical workbook 2011-04 to 2026-03; PPAC FY2026-27 Y2 report 2026-04 to 2026-10 (provisional) |
| Delhi IOC petrol price (monthly mean) | 187/187 | PPAC revision table (to 2017-05), June-2017 bridge, PPAC daily metro RSP (2017-06 onward) |

## Explanatory variables

| Variable | Observed / derived | Synthetic estimate | Notes |
|---|---:|---:|---|
| Indian Basket crude (USD/bbl) | 187 | 0 | PPAC |
| USD/INR | 187 | 0 | RBI 143 months + FRED EXINUS for the 44-month RBI archive gap |
| Refined petrol FOB | 60 | 127 | log-log crude regression outside 2018-04 to 2023-03 |
| IIP | 156 | 31 | OECD MEI via FRED to 2024-03; seasonal-growth extension after |
| Rainfall | 177 | 10 | IMD all-India table; 2026 climatology |
| Calendar (working days, holidays, Diwali) | 187 | 0 | derived |
| Real GDP (quarterly step) | 0 | 187 | from annual constant-price aggregates |
| Petrol fleet, registrations, EV share | 0 | 187 | perpetual inventory from fiscal-year sales; EV anchors |
| Central excise, Delhi VAT | 0 | 187 | approximate effective-date schedules |
| Temperature | 0 | 187 | climatology + trend |

Rebuild the driver patches with `python scripts/build_driver_data.py`. Construction parameters are recorded in `data/metadata/driver_construction_notes.json`.

## How to read results that use synthetic drivers

- Synthetic values are deterministic best estimates designed to match the level, trend and seasonality of the real series. They are not official statistics.
- The hybrid model (Specification B) depends on the synthetic fleet stock. Its results test the *method*, not the true fleet. The sensitivity analysis varies the deregistration assumption.
- `run.py` reports a sensitivity run of the direct ridge and hybrid models with the synthetic driver series removed. Setting `use_synthetic_drivers: false` in `configs/config.yaml` runs the whole pipeline without the synthetic patch.
- Any report or paper must state which variables are estimates. Replace them with official series (Vahan, MoSPI, PPAC tax build-up, IMD) when available, then re-run.

## Point-in-time limits

The PPAC historical workbook is a current revision without month-level publication dates. Publication lags are applied conservatively, but the backtest is retrospective, not a certified real-time vintage backtest.
