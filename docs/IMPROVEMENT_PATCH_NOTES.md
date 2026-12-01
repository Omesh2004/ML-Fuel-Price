# Forecasting improvement patch notes

## What changed

1. Demand baselines are now scored independently of the learned-model training gate. A missing/insufficient ML training matrix no longer silently removes naïve, seasonal-naïve, or seasonal-drift forecasts.
2. Price-stage B0 no-change is scored at every valid forecast origin, even when there are not yet enough supervised price-change pairs to fit Ridge.
3. Price features include rolling price level/volatility and market variables with explicit availability lags. A robust-drift benchmark is added beside persistence and Ridge.
4. Price log-change predictions are clipped more conservatively to avoid implausible extrapolation on a small sample.
5. The validation functions accept explicit [start_position, end_position) windows, allowing walk-forward development on pre-holdout history without using the inspected final 24-month period for model selection.

## Important caveat

The current dataset has 187 monthly observations. Model rankings based on a 24-month period are noisy, and the period ending October 2026 has already been inspected. The new development window is not an independent final test; it is for model iteration only. To report an unbiased final score, obtain a new untouched period after October 2026 (complete months plus publication-timestamped data), or create a truly prospective paper-trading/forecast log from now onward.

## Data bottlenecks

The current local data has 0/187 months for USD/INR, refined petrol FOB, and verified active petrol fleet, and no historical effective-date tax series. Crude-only inputs omit refining margin, currency conversion, and tax/policy mechanics. Do not use unverified total vehicle counts or rainfall pasted tables as replacements. Add official sources only with units, date coverage, publication/effective dates, source URL and a vintage/hash record.

For demand, 187 months are still a small sample for high-capacity ML. The seasonal-drift benchmark is genuinely strong. A good production strategy may be horizon-specific forecast combination of seasonal drift and simple regression, but its weights must be learned using rolling development folds only, not this inspected holdout.

## Commands

```bash
python prepare_data.py
python -m pytest -q
python run.py
```

Compare the new baseline results against previous reports only on matching origins and target months. The output metrics remain retrospective diagnostics until point-in-time feature/target vintages and a fresh final test exist.
