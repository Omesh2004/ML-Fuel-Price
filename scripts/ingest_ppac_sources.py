from __future__ import annotations

import argparse
import calendar
from pathlib import Path
import re

import numpy as np
import pandas as pd

DEMAND_URL = "https://dataful.in/datasets/303/"
DAILY_RSP_URL = "https://dataful.in/datasets/329/"
MONTH_NUMBER = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
MONTH_NUMBER.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} file is missing required columns: {sorted(missing)}")


def _parse_fiscal_month(fiscal_year: str, month_name: str) -> pd.Timestamp:
    match = re.fullmatch(r"\s*(\d{4})\s*[-/–]\s*(?:\d{2}|\d{4})\s*", str(fiscal_year))
    if not match:
        raise ValueError(f"Unsupported fiscal_year value: {fiscal_year!r}")
    month_key = str(month_name).strip().lower()
    month_num = MONTH_NUMBER.get(month_key)
    if month_num is None:
        raise ValueError(f"Unsupported month value: {month_name!r}")
    start_year = int(match.group(1))
    calendar_year = start_year if month_num >= 4 else start_year + 1
    return pd.Timestamp(calendar_year, month_num, 1)


def build_demand_patch(
    source_path: Path,
    output_path: Path,
    *,
    start_month: str,
    end_month: str,
    dataset_vintage: str | None = None,
) -> pd.DataFrame:
    source = pd.read_csv(source_path)
    source.columns = source.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    required = {"fiscal_year", "month", "state", "product_type", "value", "unit", "note"}
    _require_columns(source, required, "PPAC demand")

    filtered = source.copy()
    filtered["state_key"] = filtered["state"].astype("string").str.strip().str.casefold()
    filtered["product_key"] = filtered["product_type"].astype("string").str.strip().str.casefold()
    filtered = filtered.loc[
        filtered["state_key"].eq("all india")
        & filtered["product_key"].isin({"ms", "motor spirit", "petrol"})
    ].copy()
    if filtered.empty:
        raise ValueError("No All India Motor Spirit (MS) rows found in the demand source.")

    units = filtered["unit"].astype("string").str.casefold()
    if not units.str.contains(r"thousand\s+metric\s+tonne|000\s+metric\s+tonne|tmt", regex=True, na=False).all():
        raise ValueError("Demand units are not consistently thousand metric tonnes (TMT).")

    filtered["month"] = [
        _parse_fiscal_month(year, month)
        for year, month in zip(filtered["fiscal_year"], filtered["month"])
    ]
    filtered["value"] = pd.to_numeric(filtered["value"], errors="coerce")
    if filtered["value"].isna().any() or (~np.isfinite(filtered["value"])).any() or (filtered["value"] <= 0).any():
        raise ValueError("Demand source contains missing, non-finite or non-positive MS values.")
    if filtered["month"].duplicated().any():
        duplicates = filtered.loc[filtered["month"].duplicated(keep=False), "month"].dt.strftime("%Y-%m").tolist()
        raise ValueError(f"Demand source contains duplicate All India MS months: {duplicates[:10]}")

    start = pd.Period(start_month, freq="M").to_timestamp()
    end = pd.Period(end_month, freq="M").to_timestamp()
    if end < start:
        raise ValueError("end_month must not precede start_month")
    filtered = filtered.loc[filtered["month"].between(start, end)].copy().sort_values("month")
    if filtered.empty:
        raise ValueError("No demand observations fall within the requested master date range.")
    expected_months = pd.date_range(start, end, freq="MS")
    missing_months = expected_months.difference(pd.DatetimeIndex(filtered["month"]))
    if len(missing_months):
        raise ValueError(
            "Demand source is missing requested calendar months: "
            f"{missing_months.strftime('%Y-%m').tolist()[:20]}"
        )

    note = filtered["note"].fillna("").astype(str).str.casefold()
    status = np.where(note.str.contains("provisional"), "PROVISIONAL_DATAFUL_CURRENT_VINTAGE", "DATAFUL_CURRENT_VINTAGE_RELEASE_DATE_UNKNOWN")
    patch = pd.DataFrame({
        "month": filtered["month"].dt.strftime("%Y-%m-%d"),
        "demand_tmt": filtered["value"].astype(float),
        "demand_source_status": status,
        # Dataful's downloadable table does not preserve the original publication
        # date for each historical row. Keep it blank rather than inventing one.
        "demand_source_published_at": "",
        "demand_source_url": DEMAND_URL,
        "demand_source_dataset_vintage": dataset_vintage or "UNKNOWN_NOT_SUPPLIED",
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    patch.to_csv(output_path, index=False)
    return patch


def build_daily_price_patch(
    source_path: Path,
    output_path: Path,
    *,
    start_month: str,
    end_month: str,
    dataset_vintage: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.read_csv(source_path)
    source.columns = source.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    required = {"date", "city", "fuel_type", "value", "unit", "note"}
    _require_columns(source, required, "Daily IOC RSP")

    filtered = source.copy()
    filtered["city_key"] = filtered["city"].astype("string").str.strip().str.casefold()
    filtered["fuel_key"] = filtered["fuel_type"].astype("string").str.strip().str.casefold()
    filtered = filtered.loc[filtered["city_key"].eq("delhi") & filtered["fuel_key"].eq("petrol")].copy()
    if filtered.empty:
        raise ValueError("No Delhi Petrol rows found in the daily RSP source.")

    filtered["date"] = pd.to_datetime(filtered["date"], errors="coerce", dayfirst=True)
    if filtered["date"].isna().any():
        raise ValueError("Daily RSP source contains invalid dates.")
    filtered["date"] = filtered["date"].dt.normalize()
    filtered["value"] = pd.to_numeric(filtered["value"], errors="coerce")
    if filtered["value"].isna().any() or (~np.isfinite(filtered["value"])).any() or (filtered["value"] <= 0).any():
        raise ValueError("Daily RSP source contains missing, non-finite or non-positive prices.")

    units = filtered["unit"].astype("string").str.casefold()
    if not units.str.contains(r"rupees?\s+per\s+litre|inr\s+per\s+litre|rs\.?\s*/\s*l|₹\s*/\s*l", regex=True, na=False).all():
        raise ValueError("Daily RSP units are not consistently INR/litre.")
    if filtered["date"].duplicated().any():
        duplicates = filtered.loc[filtered["date"].duplicated(keep=False), "date"].dt.strftime("%Y-%m-%d").tolist()
        raise ValueError(f"Duplicate Delhi Petrol daily records found: {duplicates[:10]}")

    start = pd.Period(start_month, freq="M").to_timestamp()
    end = pd.Period(end_month, freq="M").to_timestamp()
    if end < start:
        raise ValueError("end_month must not precede start_month")
    filtered["month"] = filtered["date"].dt.to_period("M").dt.to_timestamp()
    filtered = filtered.loc[filtered["month"].between(start, end)].copy()
    if filtered.empty:
        raise ValueError("No Delhi Petrol observations fall within the requested master date range.")

    grouped = filtered.groupby("month", sort=True).agg(
        retail_price_inr_litre=("value", "mean"),
        price_source_days_covered=("date", "nunique"),
        price_source_distinct_daily_prices=("value", "nunique"),
    )
    all_months = pd.date_range(start, end, freq="MS", name="month")
    grouped = grouped.reindex(all_months).reset_index()
    grouped["price_source_days_covered"] = grouped["price_source_days_covered"].fillna(0).astype(int)
    grouped["price_source_distinct_daily_prices"] = grouped["price_source_distinct_daily_prices"].fillna(0).astype(int)
    grouped["days_in_month"] = grouped["month"].dt.days_in_month
    grouped["complete_month"] = grouped["price_source_days_covered"].eq(grouped["days_in_month"])
    diagnostics = grouped.loc[~grouped["complete_month"]].copy()
    complete = grouped.loc[grouped["complete_month"]].copy()
    if complete.empty:
        raise ValueError("No complete calendar month of Delhi Petrol prices was found.")

    patch = pd.DataFrame({
        "month": complete["month"].dt.strftime("%Y-%m-%d"),
        "retail_price_inr_litre": complete["retail_price_inr_litre"].astype(float),
        "price_source_days_covered": complete["price_source_days_covered"].astype(int),
        "price_source_distinct_daily_prices": complete["price_source_distinct_daily_prices"].astype(int),
        "price_source_status": "OBSERVED_DATAFUL_DAILY_RSP",
        "price_source_published_at": "",
        "price_source_url": DAILY_RSP_URL,
        "price_source_method": "Arithmetic mean of daily Delhi IOC Petrol RSP; only full calendar months included",
        "price_source_dataset_vintage": dataset_vintage or "UNKNOWN_NOT_SUPPLIED",
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    patch.to_csv(output_path, index=False)
    return patch, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert downloaded PPAC/Dataful monthly demand and daily Delhi IOC RSP CSVs into validated monthly patches."
    )
    parser.add_argument("--demand-csv", type=Path, required=True, help="Downloaded Dataful dataset 303 CSV")
    parser.add_argument("--daily-rsp-csv", type=Path, required=True, help="Downloaded Dataful dataset 329 CSV")
    parser.add_argument("--start-month", default="2011-04")
    parser.add_argument("--end-month", default="2026-10", help="Use the last completed month, not the current partial month")
    parser.add_argument("--dataset-vintage", default="", help="The source dataset's displayed last-updated date, e.g. 2026-11-27")
    parser.add_argument("--output-dir", type=Path, default=Path("data/updates/dataful_import"))
    args = parser.parse_args()

    if not args.demand_csv.is_file() or not args.daily_rsp_csv.is_file():
        raise FileNotFoundError("Both downloaded source CSVs must exist before ingestion.")
    vintage = args.dataset_vintage or None
    demand = build_demand_patch(
        args.demand_csv, args.output_dir / "ppac_motor_spirit_full_history.csv",
        start_month=args.start_month, end_month=args.end_month, dataset_vintage=vintage,
    )
    prices, incomplete = build_daily_price_patch(
        args.daily_rsp_csv, args.output_dir / "delhi_petrol_monthly_from_daily.csv",
        start_month=args.start_month, end_month=args.end_month, dataset_vintage=vintage,
    )
    incomplete.to_csv(args.output_dir / "delhi_petrol_incomplete_months.csv", index=False)
    print(f"Demand patch: {len(demand)} monthly observations")
    print(f"Delhi price patch: {len(prices)} complete monthly observations")
    print(f"Incomplete Delhi price months excluded: {len(incomplete)}")
    print(f"Output directory: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
