# ML Fuel Price improvement patch

This patch contains selective file replacements for the existing `ML-Fuel-Price` local checkout.

## Files

- `src/validation.py`: separates benchmark evaluation from learned-model training eligibility; allows explicit chronological evaluation windows.
- `src/price_stage.py`: adds a rolling robust-drift benchmark and richer price-history features; scores no-change at all valid origins.
- `configs/config.yaml`: documents market-source lags and the inspected final-window boundary.
- `docs/IMPROVEMENT_PATCH_NOTES.md`: interpretation and limitations.
- `tests/test_validation_benchmarks.py`: regression tests for independent benchmark scoring and explicit evaluation windows.

## Apply

From this folder, run:

```bash
python apply_patch.py /absolute/path/to/your/ML-Fuel-Price
```

Or manually copy those four paths into the repository. Existing files are backed up with `.pre_improvement.bak` suffixes.

Then, from the project root:

```bash
python -m pytest -q
python prepare_data.py
python run.py
```

The existing `run.py` default full run remains the old 24-month retrospective evaluation for compatibility. Do not use it to tune candidates: that window was previously inspected. Use the explicit-window functions from a notebook/script for pre-holdout development, for example:

```python
import pandas as pd
from src.data import load_monthly_master
from src.validation import evaluate_direct_models
from src.price_stage import evaluate_price_stage

cfg = __import__('yaml').safe_load(open('configs/config.yaml', encoding='utf-8'))
df = load_monthly_master(cfg['data_path'], require_targets=False)
months = pd.DatetimeIndex(df['month'])
end = int(months.searchsorted(pd.Timestamp('2024-11-01')))
start = int(months.searchsorted(pd.Timestamp('2018-01-01')))

# Development only; target months are 2018-01 through 2024-10.
demand_fc, demand_metrics = evaluate_direct_models(
    df, horizons=(1, 3, 6, 12), initial_train_months=84,
    release_lags_months=cfg['release_lags_months'],
    target_release_lag_months=cfg['target_release_lag_months'],
    start_position=start, end_position=end)
price_fc, price_metrics = evaluate_price_stage(
    df, horizons=(1, 3, 6, 12), initial_train_months=84,
    stage2_min_train_rows=48, release_lags_months=cfg['release_lags_months'],
    demand_target_release_lag_months=cfg['target_release_lag_months'],
    price_target_release_lag_months=cfg['retail_price_target_release_lag_months'],
    start_position=start, end_position=end)

demand_fc.to_csv('artifacts/development_demand_forecasts.csv', index=False)
demand_metrics.to_csv('artifacts/development_demand_metrics.csv', index=False)
price_fc.to_csv('artifacts/development_price_forecasts.csv', index=False)
price_metrics.to_csv('artifacts/development_price_metrics.csv', index=False)
print(demand_metrics.to_string(index=False))
print(price_metrics.to_string(index=False))
```

The pre-holdout development period is not a final unbiased test; it has already been partly explored in prior work. A new untouched prospective period is needed for that claim.
