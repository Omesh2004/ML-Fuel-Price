from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import yaml

from src.data import load_monthly_master
from src.validation import evaluate_direct_models
from src.price_stage import evaluate_price_stage


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run walk-forward model development on data strictly before the configured final diagnostic window."
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--start-position", type=int, default=None)
    parser.add_argument("--end-position", type=int, default=None)
    args = parser.parse_args()

    config_path = ROOT / args.config
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    data_path = ROOT / config.get("data_path", "data/processed/monthly_master.csv")
    df = load_monthly_master(data_path, require_targets=False)

    initial = int(config.get("initial_train_months", 84))
    test_months = int(config.get("test_months", 24))
    start = initial if args.start_position is None else args.start_position
    end = len(df) - test_months if args.end_position is None else args.end_position
    if not (0 <= start < end <= len(df)):
        raise SystemExit(f"Invalid development window [{start}, {end}) for {len(df)} rows")

    horizons = tuple(config.get("horizons", [1, 3, 6, 12]))
    release_lags = {k: int(v) for k, v in config.get("release_lags_months", {}).items()}
    demand_lag = int(config.get("target_release_lag_months", 1))
    price_lag = int(config.get("retail_price_target_release_lag_months", 0))
    run_dir = ROOT / config.get("output_dir", "artifacts") / "development"
    run_dir.mkdir(parents=True, exist_ok=True)

    demand_fc, demand_metrics = evaluate_direct_models(
        df, horizons=horizons, initial_train_months=initial,
        release_lags_months=release_lags, target_release_lag_months=demand_lag,
        start_position=start, end_position=end,
    )
    price_fc, price_metrics = evaluate_price_stage(
        df, horizons=horizons, initial_train_months=initial,
        stage2_min_train_rows=int(config.get("stage2_min_train_rows", 48)),
        release_lags_months=release_lags,
        demand_target_release_lag_months=demand_lag,
        price_target_release_lag_months=price_lag,
        start_position=start, end_position=end,
    )

    demand_fc.to_csv(run_dir / "demand_development_forecasts.csv", index=False)
    demand_metrics.to_csv(run_dir / "demand_development_metrics.csv", index=False)
    price_fc.to_csv(run_dir / "price_development_forecasts.csv", index=False)
    price_metrics.to_csv(run_dir / "price_development_metrics.csv", index=False)

    first = pd.to_datetime(df.month.iloc[start]).strftime("%Y-%m")
    last = pd.to_datetime(df.month.iloc[end - 1]).strftime("%Y-%m")
    metadata = pd.DataFrame([{
        "window_start": first,
        "window_end": last,
        "start_position_inclusive": start,
        "end_position_exclusive": end,
        "rows_in_development_window": end - start,
        "final_diagnostic_window_months_excluded": test_months,
        "interpretation": "Pre-holdout walk-forward development only; not independent final validation. The previously inspected final window must not be used for model selection.",
    }])
    metadata.to_csv(run_dir / "development_window_metadata.csv", index=False)

    print(f"Development target window: {first} through {last} (end exclusive: position {end})")
    print("Final diagnostic window excluded from this run.")
    print("\nDEMAND DEVELOPMENT METRICS")
    print(demand_metrics.to_string(index=False))
    print("\nPRICE DEVELOPMENT METRICS")
    print(price_metrics.to_string(index=False))
    print(f"\nSaved development artifacts to: {run_dir}")


if __name__ == "__main__":
    main()
