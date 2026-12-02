from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
import re

import pandas as pd
import xlrd
from pypdf import PdfReader

DEMAND_URL = "https://ppac.gov.in/consumption/products-wise"
DAILY_RSP_URL = (
    "https://ppac.gov.in/retail-selling-price-rsp-of-petrol-diesel-and-domestic-lpg/"
    "rsp-of-petrol-and-diesel-in-metro-cities-since-16-6-2017"
)
PRE_2017_RSP_URL = (
    "https://ppac.gov.in/retail-selling-price-rsp-of-petrol-diesel-and-domestic-lpg/"
    "rsp-of-petrol-and-diesel-at-delhi-up-to-15-6-2017"
)
MONTHS = ("APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC", "JAN", "FEB", "MAR")
FISCAL_SHEET = re.compile(r"(\d{4})-\d{2}")
PRICE_ROW = re.compile(
    r"^(\d{1,2}-[A-Za-z]{3}-\d{2})\s+"
    r"([0-9]+(?:\.[0-9]+)?)\s+[0-9]+(?:\.[0-9]+)?\s+"
    r"[0-9]+(?:\.[0-9]+)?\s+[0-9]+(?:\.[0-9]+)?\s+"
    r"(\d{1,2}-[A-Za-z]{3}-\d{2})\s+"
    r"[0-9]+(?:\.[0-9]+)?\s+[0-9]+(?:\.[0-9]+)?\s+"
    r"[0-9]+(?:\.[0-9]+)?\s+[0-9]+(?:\.[0-9]+)?"
)


def _month_bounds(start_month: str, end_month: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Period(start_month, freq="M").to_timestamp()
    end = pd.Period(end_month, freq="M").to_timestamp()
    if end < start:
        raise ValueError("end_month must not precede start_month")
    return start, end


def _validate_positive_values(values: pd.Series, label: str) -> None:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or (~numeric.map(math.isfinite)).any() or (numeric <= 0).any():
        raise ValueError(f"{label} contains missing, non-finite or non-positive values.")


def build_demand_patch(
    history_xls: Path,
    provisional_csv: Path,
    output_path: Path,
    *,
    start_month: str = "2011-04",
    end_month: str = "2026-10",
    retrieved_on: str = "2026-11-29",
) -> pd.DataFrame:
    start, end = _month_bounds(start_month, end_month)
    workbook = xlrd.open_workbook(str(history_xls))
    historical_values: dict[pd.Timestamp, float] = {}

    for sheet in workbook.sheets():
        match = FISCAL_SHEET.fullmatch(sheet.name)
        if match is None:
            continue
        header_rows = []
        for row_idx in range(sheet.nrows):
            labels = [str(sheet.cell_value(row_idx, col)).strip().upper() for col in range(13)]
            if labels[0] == "PRODUCTS" and labels[1:] == list(MONTHS):
                header_rows.append(row_idx)
        if len(header_rows) != 1:
            raise ValueError(f"Expected one month header in PPAC sheet {sheet.name!r}.")

        ms_rows = [
            row_idx for row_idx in range(sheet.nrows)
            if str(sheet.cell_value(row_idx, 0)).strip().casefold() == "ms"
        ]
        if len(ms_rows) != 1:
            raise ValueError(f"Expected one MS row in PPAC sheet {sheet.name!r}.")

        fiscal_start = int(match.group(1))
        for month_idx, month_abbr in enumerate(MONTHS):
            value = sheet.cell_value(ms_rows[0], month_idx + 1)
            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid MS value in PPAC sheet {sheet.name!r}, month {month_abbr}."
                ) from exc
            month_number = (month_idx + 3) % 12 + 1
            year = fiscal_start if month_number >= 4 else fiscal_start + 1
            month = pd.Timestamp(year, month_number, 1)
            if start <= month <= end:
                if month in historical_values:
                    raise ValueError(f"Duplicate historical MS month: {month:%Y-%m}")
                historical_values[month] = numeric_value

    historical = pd.DataFrame(
        {"month": list(historical_values), "demand_tmt": list(historical_values.values())}
    ).sort_values("month")
    historical = historical.loc[historical["month"].between(start, end)].copy()
    _validate_positive_values(historical["demand_tmt"], "PPAC historical workbook")
    historical["demand_source_status"] = "OBSERVED_PPAC_HISTORICAL_REPORT"
    historical["demand_source_published_at"] = ""
    historical["demand_source_url"] = DEMAND_URL
    historical["demand_source_dataset_vintage"] = (
        f"PPAC historical workbook; retrieved {retrieved_on}; publisher revision vintage not stated"
    )

    provisional = pd.read_csv(provisional_csv)
    required = {
        "month", "petrol_demand_tmt", "demand_source_status",
        "demand_source_published_at", "demand_source_url",
    }
    missing_columns = required.difference(provisional.columns)
    if missing_columns:
        raise ValueError(f"PPAC provisional CSV is missing columns: {sorted(missing_columns)}")
    provisional["month"] = (
        pd.to_datetime(provisional["month"], errors="raise")
        .dt.to_period("M").dt.to_timestamp()
    )
    provisional = provisional.loc[provisional["month"].between(start, end)].copy()
    provisional["demand_tmt"] = pd.to_numeric(provisional["petrol_demand_tmt"], errors="coerce")
    _validate_positive_values(provisional["demand_tmt"], "PPAC provisional report")
    if provisional["month"].duplicated().any():
        raise ValueError("PPAC provisional CSV contains duplicate months.")
    provisional = provisional[[
        "month", "demand_tmt", "demand_source_status",
        "demand_source_published_at", "demand_source_url",
    ]].copy()
    provisional["demand_source_dataset_vintage"] = (
        "PPAC FY2026-27 Y2 report; published 2026-11-06; provisional"
    )

    patch = pd.concat([historical, provisional], ignore_index=True).sort_values("month")
    if patch["month"].duplicated().any():
        raise ValueError("Historical and provisional PPAC demand sources overlap.")
    expected = pd.date_range(start, end, freq="MS")
    actual = pd.DatetimeIndex(patch["month"])
    missing_months = expected.difference(actual)
    unexpected_months = actual.difference(expected)
    if len(missing_months) or len(unexpected_months):
        raise ValueError(
            "PPAC demand does not exactly cover the requested range; "
            f"missing={missing_months.strftime('%Y-%m').tolist()[:20]}, "
            f"unexpected={unexpected_months.strftime('%Y-%m').tolist()[:20]}"
        )

    patch["month"] = patch["month"].dt.strftime("%Y-%m-%d")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    patch.to_csv(output_path, index=False)
    return patch


def parse_daily_price_pdf(source_path: Path) -> pd.Series:
    reader = PdfReader(str(source_path))
    prices: dict[pd.Timestamp, float] = {}
    for page in reader.pages:
        text = page.extract_text() or ""
        for line in text.splitlines():
            match = PRICE_ROW.match(line.strip())
            if match is None:
                continue
            first_date = datetime.strptime(match.group(1), "%d-%b-%y").date()
            second_date = datetime.strptime(match.group(3), "%d-%b-%y").date()
            if first_date != second_date:
                raise ValueError(f"Petrol and diesel dates differ in PDF row: {line!r}")
            date = pd.Timestamp(first_date)
            value = float(match.group(2))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid Delhi petrol price on {date:%Y-%m-%d}.")
            if date in prices:
                raise ValueError(f"Duplicate Delhi petrol price date: {date:%Y-%m-%d}")
            prices[date] = value
    if not prices:
        raise ValueError("No daily Delhi petrol prices could be extracted from the PPAC PDF.")
    return pd.Series(prices, name="retail_price_inr_litre").sort_index()


def build_daily_price_series(
    pdf_path: Path,
    revision_events_csv: Path,
    *,
    start_date: str | pd.Timestamp = "2011-04-01",
    end_date: str | pd.Timestamp | None = None,
) -> pd.Series:
    """Reconstruct daily Delhi petrol prices from official PPAC sources."""
    start = pd.Timestamp(start_date).normalize()
    daily_pdf = parse_daily_price_pdf(pdf_path)
    end = daily_pdf.index.max() if end_date is None else pd.Timestamp(end_date).normalize()
    if end < pd.Timestamp("2017-06-01"):
        raise ValueError("end_date must be 2017-06-01 or later.")
    if start > end:
        raise ValueError("start_date must not be after end_date.")

    revision_events = pd.read_csv(revision_events_csv)
    required = {"effective_date", "petrol_rsp_inr_litre"}
    missing_columns = required.difference(revision_events.columns)
    if missing_columns:
        raise ValueError(f"PPAC revision events are missing columns: {sorted(missing_columns)}")
    revision_events["effective_date"] = pd.to_datetime(
        revision_events["effective_date"], errors="raise"
    ).dt.normalize()
    revision_events["petrol_rsp_inr_litre"] = pd.to_numeric(
        revision_events["petrol_rsp_inr_litre"], errors="coerce"
    )
    _validate_positive_values(
        revision_events["petrol_rsp_inr_litre"], "PPAC price revision events"
    )
    revision_events = revision_events.sort_values("effective_date")
    if revision_events["effective_date"].duplicated().any():
        raise ValueError("PPAC revision events contain duplicate effective dates.")

    transition_end = pd.Timestamp("2017-06-15")
    pre_daily: dict[pd.Timestamp, float] = {}
    for date in pd.date_range(start, transition_end, freq="D"):
        eligible = revision_events.loc[revision_events["effective_date"] <= date]
        if eligible.empty:
            raise ValueError(f"No effective-date petrol price is available for {date:%Y-%m-%d}.")
        pre_daily[date] = float(eligible.iloc[-1]["petrol_rsp_inr_litre"])

    pdf_start = transition_end + pd.Timedelta(days=1)
    expected_pdf_dates = pd.date_range(pdf_start, end, freq="D")
    missing_pdf_dates = expected_pdf_dates.difference(pd.DatetimeIndex(daily_pdf.index))
    if len(missing_pdf_dates):
        raise ValueError(
            "PPAC daily PDF is missing required dates: "
            f"{missing_pdf_dates.strftime('%Y-%m-%d').tolist()[:20]}"
        )

    daily_values = dict(pre_daily)
    daily_values.update({
        date: float(daily_pdf.loc[date])
        for date in expected_pdf_dates
    })
    expected_dates = pd.date_range(start, end, freq="D")
    missing_dates = expected_dates.difference(pd.DatetimeIndex(daily_values))
    if len(missing_dates):
        raise ValueError(
            "PPAC price sources do not cover every calendar day: "
            f"{missing_dates.strftime('%Y-%m-%d').tolist()[:20]}"
        )
    return pd.Series(
        [daily_values[date] for date in expected_dates],
        index=expected_dates,
        name="retail_price_inr_litre",
        dtype=float,
    )


def build_daily_price_patch(
    pdf_path: Path,
    revision_events_csv: Path,
    output_path: Path,
    *,
    end_month: str = "2026-10",
    retrieved_on: str = "2026-11-29",
) -> pd.DataFrame:
    start = pd.Timestamp("2017-06-01")
    end = pd.Period(end_month, freq="M").to_timestamp()
    if end < start:
        raise ValueError("end_month must be 2017-06 or later.")
    end_date = end + pd.offsets.MonthEnd(0)

    daily_series = build_daily_price_series(
        pdf_path, revision_events_csv, start_date=start, end_date=end_date
    ).loc[start:end_date]
    daily = daily_series.rename("value").rename_axis("date").reset_index()
    daily["month"] = daily["date"].dt.to_period("M").dt.to_timestamp()
    monthly = daily.groupby("month", sort=True).agg(
        retail_price_inr_litre=("value", "mean"),
        price_source_days_covered=("date", "nunique"),
        price_source_distinct_daily_prices=("value", "nunique"),
    ).reset_index()
    expected_months = pd.date_range(start, end, freq="MS")
    if not pd.DatetimeIndex(monthly["month"]).equals(expected_months):
        raise ValueError("Monthly PPAC price aggregation does not match the requested calendar range.")
    expected_days = monthly["month"].dt.days_in_month
    if not monthly["price_source_days_covered"].eq(expected_days).all():
        raise ValueError("At least one monthly PPAC price average is based on an incomplete month.")

    monthly["month"] = monthly["month"].dt.strftime("%Y-%m-%d")
    monthly["price_source_status"] = "OBSERVED_PPAC_DAILY_RSP"
    monthly.loc[0, "price_source_status"] = "RECONCILED_PPAC_REVISION_AND_DAILY_RSP"
    monthly["price_source_published_at"] = ""
    monthly["price_source_url"] = DAILY_RSP_URL
    monthly["price_source_method"] = (
        "Arithmetic mean of daily Delhi IOC Petrol RSP; full calendar months only"
    )
    monthly.loc[0, "price_source_method"] = (
        "June 2017 daily mean: PPAC revision events for 01-15 Jun plus PPAC daily metro PDF for 16-30 Jun"
    )
    monthly["price_source_dataset_vintage"] = (
        f"PPAC daily RSP PDF posted 2026-11-27; retrieved {retrieved_on}"
    )
    monthly.loc[0, "price_source_dataset_vintage"] = (
        f"PPAC revision table posted 2017-07-01 plus daily RSP PDF posted 2026-11-27; "
        f"retrieved {retrieved_on}"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(output_path, index=False)
    return monthly


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build complete monthly PPAC demand and Delhi petrol-price patches from archived public reports."
    )
    parser.add_argument(
        "--history-xls", type=Path,
        default=Path("data/raw/ppac/1789369843_PT_Consumption_English.xls"),
    )
    parser.add_argument(
        "--provisional-demand-csv", type=Path,
        default=Path("data/updates/ppac_motor_spirit_2026_27.csv"),
    )
    parser.add_argument(
        "--daily-rsp-pdf", type=Path,
        default=Path("data/raw/ppac/ppac_daily_metro_rsp_through_2026-11-27.pdf"),
    )
    parser.add_argument(
        "--revision-events-csv", type=Path,
        default=Path("data/updates/ppac_delhi_petrol_revision_events_pre2017.csv"),
    )
    parser.add_argument("--start-month", default="2011-04")
    parser.add_argument("--end-month", default="2026-10")
    parser.add_argument("--retrieved-on", default="2026-11-29")
    parser.add_argument("--output-dir", type=Path, default=Path("data/updates"))
    args = parser.parse_args()

    inputs = [
        args.history_xls, args.provisional_demand_csv, args.daily_rsp_pdf,
        args.revision_events_csv,
    ]
    missing = [path for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required PPAC source file(s) not found: {missing}")

    demand = build_demand_patch(
        args.history_xls,
        args.provisional_demand_csv,
        args.output_dir / "ppac_motor_spirit_full_history.csv",
        start_month=args.start_month,
        end_month=args.end_month,
        retrieved_on=args.retrieved_on,
    )
    end_label = pd.Period(args.end_month, freq="M").strftime("%Y_%m")
    price_file = args.output_dir / f"ppac_delhi_petrol_monthly_2017_06_{end_label}.csv"
    prices = build_daily_price_patch(
        args.daily_rsp_pdf,
        args.revision_events_csv,
        price_file,
        end_month=args.end_month,
        retrieved_on=args.retrieved_on,
    )
    print(f"Demand patch: {len(demand)} complete monthly observations")
    print(f"Delhi price patch: {len(prices)} complete monthly observations")
    print(f"Demand output: {args.output_dir / 'ppac_motor_spirit_full_history.csv'}")
    print(f"Price output: {price_file}")


if __name__ == "__main__":
    main()
