from openpyxl import Workbook
import pandas as pd

from scripts.ingest_market_history import (
    MONTHS,
    build_ppac_fob_patch,
    make_monthly_fx_patch,
)


def test_monthly_fx_patch_preserves_archive_gaps():
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-03-02"]),
            "usd_inr": [71.0, 73.0, 75.0],
        }
    )

    patch = make_monthly_fx_patch(
        daily,
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-03-01"),
    )

    assert patch["month"].tolist() == ["2020-01-01", "2020-03-01"]
    assert patch["usd_inr"].tolist() == [72.0, 75.0]
    assert patch["usd_inr_observation_days"].tolist() == [2, 1]


def test_ppac_fob_patch_maps_fiscal_months_to_calendar_months(tmp_path):
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Year", *MONTHS])
    sheet.append(["2018-19", *range(70, 82)])
    sheet.append(["2019-20", *range(82, 94)])
    workbook_path = tmp_path / "fob.xlsx"
    workbook.save(workbook_path)

    patch = build_ppac_fob_patch(workbook_path)

    assert len(patch) == 24
    assert patch.iloc[0]["month"] == "2018-04-01"
    assert patch.iloc[0]["petrol_fob_usd_bbl"] == 70
    assert patch.iloc[9]["month"] == "2019-01-01"
    assert patch.iloc[9]["petrol_fob_usd_bbl"] == 79
    assert patch.iloc[12]["month"] == "2019-04-01"
