from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.weekly_model_evaluation import evaluate_weekly_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and chronologically test models on the weekly dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/weekly_master.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/weekly"),
    )
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Weekly dataset not found: {args.input}")
    weekly = pd.read_csv(args.input)
    metrics, forecasts = evaluate_weekly_dataset(
        weekly,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "weekly_model_metrics.csv"
    forecasts_path = args.output_dir / "weekly_test_forecasts.csv"
    metrics.to_csv(metrics_path, index=False)
    forecasts.to_csv(forecasts_path, index=False)

    print("Chronological fixed-origin test results (lower MAE/RMSE is better):")
    print(
        metrics[
            [
                "target",
                "model",
                "n_train",
                "n_test",
                "test_start",
                "test_end",
                "mae",
                "rmse",
                "mape_pct",
                "wape_pct",
                "r2",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    print("\nWeekly demand label limitation:")
    print(
        "Demand values are evenly allocated from monthly PPAC totals, not observed "
        "weekly demand. Demand metrics measure agreement with those estimates only."
    )
    print(f"\nMetrics saved to: {metrics_path}")
    print(f"Test forecasts saved to: {forecasts_path}")


if __name__ == "__main__":
    main()
