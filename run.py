from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
import uuid

import numpy as np
import pandas as pd
import sklearn
import yaml

from src.data import load_monthly_master
from src.preprocessing import prepare_dataset
from src.validation import assess_backtest_readiness, evaluate_direct_models, evaluate_hybrid
from src.price_stage import evaluate_price_stage


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("Configuration file must contain a YAML mapping.")
    horizons = config.get("horizons", [1, 3, 6, 12])
    if not isinstance(horizons, list) or not horizons:
        raise ValueError("horizons must be a non-empty list of positive integers.")
    if any(type(h) is not int or h < 1 for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError("horizons must contain unique positive integers.")
    for key, default in (("initial_train_months", 84), ("test_months", 24), ("stage2_min_train_rows", 48)):
        value = config.get(key, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("target_release_lag_months", "retail_price_target_release_lag_months"):
        value = config.get(key, 1 if key == "target_release_lag_months" else 0)
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a non-negative integer.")
    seed = config.get("random_seed", 42)
    if type(seed) is not int or seed < 0:
        raise ValueError("random_seed must be a non-negative integer.")
    lags = config.get("release_lags_months", {})
    if not isinstance(lags, dict) or any(type(v) is not int or v < 0 for v in lags.values()):
        raise ValueError("release_lags_months must map source names to non-negative integer lags.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the audited petrol forecasting data and backtest pipeline.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data", default=None, help="Override raw monthly master CSV path")
    parser.add_argument("--prepare-only", action="store_true", help="Run schema standardisation/QC only")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_config(config)

    output_root = Path(config.get("output_dir", "artifacts"))
    source_path = Path(args.data) if args.data else Path(config.get("raw_data_path", "data/raw/petrol_btp_monthly_master_uploaded.csv"))
    prepared_path = Path(config.get("data_path", "data/processed/monthly_master.csv"))
    preprocessing_dir = output_root / "preprocessing"

    updates_value = config.get("updates_paths")
    if updates_value is None:
        legacy = config.get("updates_path", "data/updates/ppac_motor_spirit_2026_27.csv")
        updates_value = [legacy] if legacy else []
    if isinstance(updates_value, (str, Path)):
        updates_value = [updates_value]
    if not isinstance(updates_value, list):
        raise ValueError("updates_paths must be a list of file paths.")
    update_paths = [Path(value) for value in updates_value]

    for candidate in [source_path, config_path, *update_paths]:
        if not candidate.exists():
            raise FileNotFoundError(f"Required configured input does not exist: {candidate}")
        if not candidate.is_file():
            raise ValueError(f"Configured input is not a file: {candidate}")

    output_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = output_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = run_dir / "run_manifest.json"

    manifest = {
        "run_id": run_id,
        "status": "RUNNING",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path.resolve()),
        "config_sha256": sha256_file(config_path),
        "config": config,
        "source_data": {"path": str(source_path.resolve()), "sha256": sha256_file(source_path)},
        "update_files": [
            {"path": str(path.resolve()), "sha256": sha256_file(path)} for path in update_paths
        ],
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "pyyaml": package_version("PyYAML"),
        },
        "stages": {},
    }
    write_json_atomic(manifest_path, manifest)

    try:
        prepare_dataset(source_path, prepared_path, preprocessing_dir, update_path=update_paths or None)
        df = load_monthly_master(prepared_path, require_targets=False)
        coverage = {
            col: int(df[col].notna().sum()) if col in df.columns else 0
            for col in ("demand_tmt", "retail_price_inr_litre", "crude_usd_bbl", "usd_inr", "petrol_fob_usd_bbl", "petrol_fleet_vehicles")
        }
        manifest["prepared_data"] = {
            "path": str(prepared_path.resolve()),
            "sha256": sha256_file(prepared_path),
            "rows": len(df),
            "first_month": df["month"].min().strftime("%Y-%m"),
            "last_month": df["month"].max().strftime("%Y-%m"),
            "coverage": coverage,
        }
        print(f"Loaded {len(df)} monthly rows: {df['month'].min():%Y-%m} to {df['month'].max():%Y-%m}")
        print(f"Standardised model input: {prepared_path}")
        print("Observed target counts:")
        print(f"  demand_tmt: {coverage['demand_tmt']}/{len(df)}")
        print(f"  retail_price_inr_litre: {coverage['retail_price_inr_litre']}/{len(df)}")
        print("Unverified auxiliary columns are excluded from model features by default.")

        stage_names = ("direct_demand", "hybrid_demand", "retail_price")
        if args.prepare_only:
            manifest["stages"] = {name: {"status": "NOT_RUN_PREPARE_ONLY"} for name in stage_names}
            print("Prepare-only requested; model fitting skipped.")
        else:
            horizons = tuple(config.get("horizons", [1, 3, 6, 12]))
            initial_train_months = int(config.get("initial_train_months", 84))
            test_months = int(config.get("test_months", 24))
            release_lags_months = {k: int(v) for k, v in config.get("release_lags_months", {}).items()}
            demand_target_release_lag = int(config.get("target_release_lag_months", 1))
            price_target_release_lag = int(config.get("retail_price_target_release_lag_months", 0))
            stage2_min_train_rows = int(config.get("stage2_min_train_rows", 48))

            demand = df["demand_tmt"] if "demand_tmt" in df.columns else pd.Series(np.nan, index=df.index)
            demand_readiness = assess_backtest_readiness(
                demand, horizons=horizons, test_months=test_months,
                min_train_rows=initial_train_months,
                target_release_lag_months=demand_target_release_lag,
            )
            if demand_readiness["ready"]:
                try:
                    forecasts, metrics = evaluate_direct_models(
                        df, horizons=horizons, initial_train_months=initial_train_months, test_months=test_months,
                        seed=int(config.get("random_seed", 42)), release_lags_months=release_lags_months,
                        target_release_lag_months=demand_target_release_lag,
                    )
                    forecast_path = run_dir / "demand_direct_forecasts.csv"
                    metrics_path = run_dir / "demand_direct_metrics.csv"
                    forecasts.to_csv(forecast_path, index=False)
                    metrics.to_csv(metrics_path, index=False)
                    manifest["stages"]["direct_demand"] = {
                        "status": "SUCCEEDED", "forecast_rows": len(forecasts),
                        "metrics_rows": len(metrics), "metrics_path": str(metrics_path),
                    }
                    print("\nDirect demand model metrics:")
                    print(metrics.to_string(index=False))
                except ValueError as exc:
                    manifest["stages"]["direct_demand"] = {"status": "FAILED_VALIDATION", "reason": str(exc)}
                    print(f"\nStage 1 validation failed: {exc}")
            else:
                train_summary = {str(k): v for k, v in demand_readiness["train_rows_by_horizon"].items()}
                manifest["stages"]["direct_demand"] = {
                    "status": "BLOCKED_INSUFFICIENT_DATA", "readiness": demand_readiness,
                }
                print(
                    "\nStage 1 SKIPPED: fixed holdout coverage or horizon-specific training history is insufficient. "
                    f"Holdout demand: {demand_readiness['test_months_observed']}/{test_months} months; "
                    f"training rows by horizon: {train_summary}."
                )

            fleet = df["petrol_fleet_vehicles"] if "petrol_fleet_vehicles" in df.columns else pd.Series(np.nan, index=df.index)
            hybrid_target = df["demand_tmt"].where(fleet.notna()) if "demand_tmt" in df.columns else pd.Series(np.nan, index=df.index)
            hybrid_readiness = assess_backtest_readiness(
                hybrid_target, horizons=horizons, test_months=test_months,
                min_train_rows=initial_train_months,
                target_release_lag_months=demand_target_release_lag,
            )
            if hybrid_readiness["ready"]:
                try:
                    hybrid_forecasts, hybrid_metrics = evaluate_hybrid(
                        df, horizons=horizons, initial_train_months=initial_train_months,
                        test_months=test_months, density_kg_per_litre=float(config["density_kg_per_litre"]),
                        release_lags_months=release_lags_months, target_release_lag_months=demand_target_release_lag,
                    )
                    forecast_path = run_dir / "demand_hybrid_forecasts.csv"
                    metrics_path = run_dir / "demand_hybrid_metrics.csv"
                    hybrid_forecasts.to_csv(forecast_path, index=False)
                    hybrid_metrics.to_csv(metrics_path, index=False)
                    manifest["stages"]["hybrid_demand"] = {
                        "status": "SUCCEEDED", "forecast_rows": len(hybrid_forecasts),
                        "metrics_rows": len(hybrid_metrics), "metrics_path": str(metrics_path),
                    }
                    print("\nHybrid demand model metrics:")
                    print(hybrid_metrics.to_string(index=False))
                except (ValueError, KeyError) as exc:
                    manifest["stages"]["hybrid_demand"] = {"status": "FAILED_VALIDATION", "reason": str(exc)}
                    print(f"Hybrid demand validation failed: {exc}")
            else:
                manifest["stages"]["hybrid_demand"] = {
                    "status": "BLOCKED_INSUFFICIENT_DATA", "readiness": hybrid_readiness,
                }
                print(
                    "Hybrid demand SKIPPED: overlapping demand + verified petrol-fleet history is insufficient. "
                    f"Complete holdout months: {hybrid_readiness['test_months_observed']}/{test_months}; "
                    f"training overlap by horizon: {hybrid_readiness['train_rows_by_horizon']}."
                )

            price = df["retail_price_inr_litre"] if "retail_price_inr_litre" in df.columns else pd.Series(np.nan, index=df.index)
            price_readiness = assess_backtest_readiness(
                price, horizons=horizons, test_months=test_months,
                min_train_rows=stage2_min_train_rows,
                target_release_lag_months=price_target_release_lag,
                require_origin_target=True,
            )
            if price_readiness["ready"]:
                try:
                    price_forecasts, price_metrics = evaluate_price_stage(
                        df, horizons=horizons, initial_train_months=initial_train_months,
                        test_months=test_months, demand_model_name=config.get("demand_oof_model", "ridge"),
                        stage2_min_train_rows=stage2_min_train_rows,
                        release_lags_months=release_lags_months,
                        demand_target_release_lag_months=demand_target_release_lag,
                        price_target_release_lag_months=price_target_release_lag,
                    )
                    forecast_path = run_dir / "price_stage_forecasts.csv"
                    metrics_path = run_dir / "price_stage_metrics.csv"
                    price_forecasts.to_csv(forecast_path, index=False)
                    price_metrics.to_csv(metrics_path, index=False)
                    manifest["stages"]["retail_price"] = {
                        "status": "SUCCEEDED", "forecast_rows": len(price_forecasts),
                        "metrics_rows": len(price_metrics), "metrics_path": str(metrics_path),
                    }
                    print("\nPrice-stage metrics (B0/B2 and B4 where cross-fitted demand is available):")
                    print(price_metrics.to_string(index=False))
                except ValueError as exc:
                    manifest["stages"]["retail_price"] = {"status": "FAILED_VALIDATION", "reason": str(exc)}
                    print(f"\nStage 2 validation failed: {exc}")
            else:
                manifest["stages"]["retail_price"] = {
                    "status": "BLOCKED_INSUFFICIENT_DATA", "readiness": price_readiness,
                }
                print(
                    "\nStage 2 SKIPPED: fixed holdout coverage or horizon-specific price-change training history is insufficient. "
                    f"Holdout price: {price_readiness['test_months_observed']}/{test_months} months; "
                    f"training price-change pairs by horizon: {price_readiness['train_rows_by_horizon']}; "
                    f"observed price origins: {price_readiness['test_origin_observed_by_horizon']}."
                )

        manifest["status"] = "COMPLETED"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["run_outputs"] = {
            str(path.resolve()): sha256_file(path)
            for path in sorted(run_dir.glob("*.csv"))
        }
        manifest["preprocessing_report"] = str((preprocessing_dir / "data_quality_report.md").resolve())
        write_json_atomic(manifest_path, manifest)
        print(f"\nPreprocessing report: {(preprocessing_dir / 'data_quality_report.md').resolve()}")
        print(f"Run artifacts and manifest: {run_dir.resolve()}")
    except Exception as exc:
        manifest["status"] = "FAILED"
        manifest["failed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        write_json_atomic(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
