from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ingest_ppac_public_sources import build_daily_price_series
from src.data import load_monthly_master
from src.weekly_dataset import build_weekly_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a weekly PPAC petrol demand and Delhi price dataset."
    )
    parser.add_argument("--monthly", type=Path, default=Path("data/processed/monthly_master.csv"))
    parser.add_argument(
        "--daily-rsp-pdf",
        type=Path,
        default=Path("data/raw/ppac/ppac_daily_metro_rsp_through_2026-11-27.pdf"),
    )
    parser.add_argument(
        "--revision-events",
        type=Path,
        default=Path("data/updates/ppac_delhi_petrol_revision_events_pre2017.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/weekly_master.csv"),
    )
    args = parser.parse_args()

    for path in (args.monthly, args.daily_rsp_pdf, args.revision_events):
        if not path.is_file():
            raise FileNotFoundError(f"Required source file not found: {path}")

    monthly = load_monthly_master(args.monthly, require_targets=True)
    daily_prices = build_daily_price_series(
        args.daily_rsp_pdf,
        args.revision_events,
    )
    weekly = build_weekly_dataset(monthly, daily_prices)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(args.output, index=False, na_rep="")

    print(
        f"Weekly rows: {len(weekly)} "
        f"({weekly['week_start'].min():%Y-%m-%d} to {weekly['week_start'].max():%Y-%m-%d})"
    )
    print(
        f"Estimated demand weeks: {int(weekly['demand_days_covered'].gt(0).sum())}; "
        f"observed/reconstructed price weeks: {int(weekly['price_days_covered'].gt(0).sum())}"
    )
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
