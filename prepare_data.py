from __future__ import annotations

import argparse
from pathlib import Path
from src.preprocessing import prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and audit the uploaded BTP monthly dataset.")
    parser.add_argument("--input", default="data/raw/petrol_btp_monthly_master_uploaded.csv")
    parser.add_argument("--output", default="data/processed/monthly_master.csv")
    parser.add_argument("--report-dir", default="artifacts/preprocessing")
    parser.add_argument(
        "--updates",
        nargs="+",
        default=[
            "data/updates/ppac_motor_spirit_full_history.csv",
            "data/updates/ppac_delhi_petrol_monthly_pre2017.csv",
            "data/updates/ppac_delhi_petrol_monthly_2017_06_2026_10.csv",
        ],
        help="One or more audited source patch CSVs",
    )
    args = parser.parse_args()
    update_paths = [Path(p) for p in args.updates] if args.updates else []
    missing = [path for path in update_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Configured update patch file(s) not found: {missing}")
    update_path = update_paths or None
    df = prepare_dataset(args.input, args.output, args.report_dir, update_path=update_path)
    print(f"Prepared {len(df)} monthly rows: {df['month'].min():%Y-%m} to {df['month'].max():%Y-%m}")
    for name in ("demand_tmt", "retail_price_inr_litre", "crude_usd_bbl", "usd_inr", "petrol_fob_usd_bbl"):
        n = int(df[name].notna().sum()) if name in df.columns else 0
        print(f"  {name}: {n}/{len(df)} observed")
    print(f"Quality report: {Path(args.report_dir) / 'data_quality_report.md'}")


if __name__ == "__main__":
    main()
