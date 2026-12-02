from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.preprocessing import configured_update_paths, prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge audited source patches into the monthly master and write QC reports.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--report-dir", default="artifacts/preprocessing")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    update_paths = configured_update_paths(config)
    missing = [p for p in update_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Configured update patch file(s) not found: {missing}. "
                                "Run `python scripts/build_driver_data.py` to rebuild driver patches.")
    df = prepare_dataset(config["raw_data_path"], config["data_path"], args.report_dir, update_path=update_paths)
    print(f"Prepared {len(df)} monthly rows: {df['month'].min():%Y-%m} to {df['month'].max():%Y-%m}")
    for name in ("demand_tmt", "retail_price_inr_litre", "crude_usd_bbl", "usd_inr", "petrol_fob_usd_bbl",
                 "iip_index", "gdp_real", "petrol_fleet_vehicles", "ev_share", "rainfall_mm"):
        n = int(df[name].notna().sum()) if name in df.columns else 0
        print(f"  {name}: {n}/{len(df)} filled")
    print(f"Quality report: {Path(args.report_dir) / 'data_quality_report.md'}")


if __name__ == "__main__":
    main()
