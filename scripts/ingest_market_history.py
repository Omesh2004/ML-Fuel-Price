from __future__ import annotations

import argparse
from datetime import date, datetime
from html.parser import HTMLParser
from http.cookiejar import CookieJar
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener

import numpy as np
import pandas as pd
from openpyxl import load_workbook


RBI_ARCHIVE_URL = (
    "https://www.rbi.org.in/scripts/ReferenceRateArchive.aspx/"
    "ReferenceRateArchive.aspx"
)
RBI_REFERENCE_URL = "https://www.rbi.org.in/scripts/ReferenceRateArchive.aspx"
PPAC_FOB_URL = "https://ppac.gov.in/uploads/pages/1680496790_petrol.xlsx"
MONTHS = (
    "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "January", "February", "March",
)


class _RbiPageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hidden_inputs: dict[str, str] = {}
        self.rows: list[list[str]] = []
        self._in_row = False
        self._in_cell = False
        self._cell_parts: list[str] = []
        self._row: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "input" and attributes.get("type", "").casefold() == "hidden":
            name = attributes.get("name")
            if name:
                self.hidden_inputs[name] = attributes.get("value") or ""
        elif tag == "tr":
            self._in_row = True
            self._row = []
        elif self._in_row and tag in {"td", "th"}:
            self._in_cell = True
            self._cell_parts = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self._in_cell:
            self._row.append(" ".join("".join(self._cell_parts).split()))
            self._cell_parts = []
            self._in_cell = False
        elif tag == "tr" and self._in_row:
            if any(self._row):
                self.rows.append(self._row)
            self._row = []
            self._in_row = False


def _request_text(opener, request: Request) -> str:
    with opener.open(request, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"RBI archive returned HTTP {response.status}.")
        return response.read().decode("utf-8", errors="replace")


def fetch_rbi_usd_reference_rates(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fetch available daily USD rates, retaining years absent from the RBI archive as gaps."""
    records: list[tuple[pd.Timestamp, float]] = []
    for year in range(start.year, end.year + 1):
        batch_start = max(start, pd.Timestamp(year=year, month=1, day=1))
        batch_end = min(end, pd.Timestamp(year=year, month=12, day=31))
        cookies = CookieJar()
        opener = build_opener(HTTPCookieProcessor(cookies))
        headers = {"User-Agent": "Mozilla/5.0 (compatible; PetrolForecastingDataIngest/1.0)"}
        page = _RbiPageParser()
        page.feed(_request_text(opener, Request(RBI_ARCHIVE_URL, headers=headers)))
        if not {"__VIEWSTATE", "__EVENTVALIDATION"}.issubset(page.hidden_inputs):
            raise ValueError("RBI archive form did not provide the required WebForms tokens.")
        payload = dict(page.hidden_inputs)
        payload.update(
            {
                "chkUSD": "on",
                "txtFromDate": batch_start.strftime("%d/%m/%Y"),
                "txtToDate": batch_end.strftime("%d/%m/%Y"),
                "btnSubmit": " GO ",
            }
        )
        post_headers = {
            **headers,
            "Content-Type": "application/x-www-form-urlencoded",
            "Referer": RBI_ARCHIVE_URL,
        }
        result_html = _request_text(
            opener,
            Request(
                RBI_ARCHIVE_URL,
                data=urlencode(payload).encode("ascii"),
                headers=post_headers,
                method="POST",
            ),
        )
        result = _RbiPageParser()
        result.feed(result_html)
        batch_records = []
        for row in result.rows:
            if len(row) < 2 or not re.fullmatch(r"\d{2}/\d{2}/\d{4}", row[0]):
                continue
            observation_date = pd.Timestamp(datetime.strptime(row[0], "%d/%m/%Y"))
            try:
                rate = float(row[1].replace(",", ""))
            except ValueError as exc:
                raise ValueError(f"RBI returned an invalid USD rate for {row[0]}.") from exc
            if not np.isfinite(rate) or rate <= 0:
                raise ValueError(f"RBI returned a non-positive USD rate for {row[0]}.")
            if batch_start <= observation_date <= batch_end:
                batch_records.append((observation_date, rate))
        records.extend(batch_records)

    if not records:
        raise ValueError(
            f"RBI archive returned no USD observations from {start:%Y-%m-%d} "
            f"through {end:%Y-%m-%d}."
        )
    daily = pd.DataFrame(records, columns=["date", "usd_inr"]).sort_values("date")
    if daily["date"].duplicated().any():
        raise ValueError("RBI archive returned duplicate observation dates.")
    if not daily["date"].between(start, end).all():
        raise ValueError("RBI archive returned dates outside the requested period.")
    return daily.reset_index(drop=True)


def make_monthly_fx_patch(daily: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    data = daily.copy()
    data["month"] = data["date"].dt.to_period("M").dt.to_timestamp()
    monthly = data.groupby("month", sort=True).agg(
        usd_inr=("usd_inr", "mean"),
        usd_inr_observation_days=("date", "nunique"),
    )
    expected_months = pd.date_range(start, end, freq="MS")
    monthly = monthly.reindex(expected_months)
    monthly = monthly.dropna(subset=["usd_inr"])
    if monthly.empty:
        raise ValueError("RBI reference-rate archive has no monthly observations in the requested period.")
    monthly.index.name = "month"
    patch = monthly.reset_index()
    patch["month"] = patch["month"].dt.strftime("%Y-%m-%d")
    patch["usd_inr_source_status"] = "OBSERVED_RBI_DAILY_REFERENCE_RATE_MEAN"
    patch["usd_inr_source_published_at"] = ""
    patch["usd_inr_source_url"] = RBI_REFERENCE_URL
    patch["usd_inr_source_method"] = "Arithmetic mean of published daily USD reference rates"
    patch["usd_inr_source_dataset_vintage"] = f"RBI archive retrieved {date.today().isoformat()}"
    return patch


def download_ppac_fob_workbook(path: Path) -> None:
    if path.exists():
        return
    request = Request(
        PPAC_FOB_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; PetrolForecastingDataIngest/1.0)"},
    )
    with build_opener().open(request, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"PPAC FOB workbook download returned HTTP {response.status}.")
        content = response.read()
    if not content.startswith(b"PK"):
        raise ValueError("PPAC FOB download is not an XLSX workbook.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def build_ppac_fob_patch(workbook_path: Path) -> pd.DataFrame:
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    if len(workbook.worksheets) != 1:
        raise ValueError("Expected one worksheet in the PPAC Petrol FOB workbook.")
    sheet = workbook.worksheets[0]
    header_row = None
    for row_number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
        values = [str(value).strip().casefold() if value is not None else "" for value in row]
        if values and values[0] == "year" and values[1:13] == [m.casefold() for m in MONTHS]:
            header_row = row_number
            break
    if header_row is None:
        raise ValueError("PPAC FOB workbook does not contain the expected fiscal-year month table.")

    records: list[tuple[pd.Timestamp, float]] = []
    for row in sheet.iter_rows(min_row=header_row + 1, values_only=True):
        label = str(row[0]).strip() if row and row[0] is not None else ""
        match = re.fullmatch(r"(\d{4})-(\d{2})", label)
        if not match:
            continue
        fiscal_start = int(match.group(1))
        for month_index, value in enumerate(row[1:13]):
            if value is None:
                raise ValueError(f"PPAC FOB workbook has a missing value in fiscal year {label}.")
            month_number = (month_index + 3) % 12 + 1
            year = fiscal_start if month_number >= 4 else fiscal_start + 1
            rate = float(value)
            if not np.isfinite(rate) or rate <= 0:
                raise ValueError(f"PPAC FOB workbook has an invalid value for {year}-{month_number:02d}.")
            records.append((pd.Timestamp(year=year, month=month_number, day=1), rate))
    if not records:
        raise ValueError("PPAC FOB workbook contains no dated monthly rows.")

    data = pd.DataFrame(records, columns=["month", "petrol_fob_usd_bbl"]).sort_values("month")
    expected = pd.date_range(data["month"].min(), data["month"].max(), freq="MS")
    if data["month"].duplicated().any() or not pd.DatetimeIndex(data["month"]).equals(expected):
        raise ValueError("PPAC FOB source months are duplicated or discontinuous.")
    data["month"] = data["month"].dt.strftime("%Y-%m-%d")
    data["petrol_fob_usd_bbl_source_status"] = "OBSERVED_PPAC_92RON_SINGAPORE_MONTHLY"
    data["petrol_fob_usd_bbl_source_published_at"] = ""
    data["petrol_fob_usd_bbl_source_url"] = PPAC_FOB_URL
    data["petrol_fob_usd_bbl_source_method"] = (
        "PPAC monthly average of daily Singapore 92 RON gasoline FOB prices; USD/barrel"
    )
    data["petrol_fob_usd_bbl_source_dataset_vintage"] = "PPAC workbook table posted 2023-04-03"
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import RBI USD reference rates and PPAC historical petrol FOB prices."
    )
    parser.add_argument("--start-month", default="2011-04")
    parser.add_argument("--end-month", default="2026-10")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/market"))
    parser.add_argument("--ppac-fob-workbook", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("data/updates"))
    args = parser.parse_args()

    start = pd.Period(args.start_month, freq="M").to_timestamp()
    end = pd.Period(args.end_month, freq="M").to_timestamp()
    if end < start:
        raise ValueError("--end-month must not precede --start-month.")
    end_date = end + pd.offsets.MonthEnd(0)

    daily_fx = fetch_rbi_usd_reference_rates(start, end_date)
    raw_daily_path = args.raw_dir / "rbi_usd_reference_rates_daily.csv"
    raw_daily_path.parent.mkdir(parents=True, exist_ok=True)
    daily_fx.to_csv(raw_daily_path, index=False)
    fx_patch = make_monthly_fx_patch(daily_fx, start, end)
    expected_months = pd.date_range(start, end, freq="MS")
    available_months = pd.DatetimeIndex(pd.to_datetime(fx_patch["month"]))
    missing_months = expected_months.difference(available_months)

    fob_path = args.ppac_fob_workbook or Path("data/raw/ppac/ppac_petrol_fob_historical.xlsx")
    download_ppac_fob_workbook(fob_path)
    fob_patch = build_ppac_fob_patch(fob_path)
    fob_patch["month"] = pd.to_datetime(fob_patch["month"])
    fob_patch = fob_patch.loc[fob_patch["month"].between(start, end)].copy()
    fob_patch["month"] = fob_patch["month"].dt.strftime("%Y-%m-%d")
    if fob_patch.empty:
        raise ValueError("PPAC FOB source contains no observations in the requested period.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fx_path = args.output_dir / "rbi_usd_inr_monthly.csv"
    fob_output_path = args.output_dir / "ppac_petrol_fob_monthly.csv"
    fx_patch.to_csv(fx_path, index=False)
    fob_patch.to_csv(fob_output_path, index=False)
    print(
        f"RBI USD/INR: {len(fx_patch)} monthly means "
        f"({fx_patch['month'].iloc[0][:7]} to {fx_patch['month'].iloc[-1][:7]}); "
        f"{len(daily_fx)} daily observations."
    )
    if len(missing_months):
        labels = missing_months.strftime("%Y-%m")
        print(
            f"RBI archive gaps left blank: {len(missing_months)} months "
            f"({labels[0]} to {labels[-1]}). No values were interpolated."
        )
    print(
        f"PPAC refined petrol FOB: {len(fob_patch)} monthly observations "
        f"({fob_patch['month'].iloc[0][:7]} to {fob_patch['month'].iloc[-1][:7]})."
    )
    print(f"Daily RBI archive: {raw_daily_path}")
    print(f"Monthly patches: {fx_path}, {fob_output_path}")


if __name__ == "__main__":
    main()
