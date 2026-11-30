from pathlib import Path

import pandas as pd

from scripts.ingest_ppac_public_sources import build_daily_price_patch, build_demand_patch

ROOT = Path(__file__).parents[1]


def test_ppac_historical_demand_patch_is_complete_and_preserves_provisional_status(tmp_path):
    patch = build_demand_patch(
        ROOT / "data/raw/ppac/1789369843_PT_Consumption_English.xls",
        ROOT / "data/updates/ppac_motor_spirit_2026_27.csv",
        tmp_path / "demand.csv",
    )

    assert len(patch) == 187
    assert patch["month"].iloc[0] == "2011-04-01"
    assert patch["month"].iloc[-1] == "2026-10-01"
    assert patch["demand_tmt"].notna().all()
    assert patch.loc[patch["month"] == "2022-06-01", "demand_tmt"].iloc[0] == 2968.4701600772532
    assert patch.loc[patch["month"] >= "2026-04-01", "demand_source_status"].eq(
        "PROVISIONAL_PPAC_REPORT"
    ).all()
    assert patch.loc[patch["month"] < "2026-04-01", "demand_source_status"].eq(
        "OBSERVED_PPAC_HISTORICAL_REPORT"
    ).all()


def test_ppac_daily_price_patch_reconciles_june_2017_and_has_complete_months(tmp_path):
    patch = build_daily_price_patch(
        ROOT / "data/raw/ppac/ppac_daily_metro_rsp_through_2026-11-27.pdf",
        ROOT / "data/updates/ppac_delhi_petrol_revision_events_pre2017.csv",
        tmp_path / "prices.csv",
    )

    assert len(patch) == 113
    assert patch["month"].iloc[0] == "2017-06-01"
    assert patch["month"].iloc[-1] == "2026-10-01"
    assert patch["price_source_days_covered"].tolist() == (
        pd.date_range("2017-06-01", "2026-10-01", freq="MS").days_in_month.tolist()
    )
    june = patch.iloc[0]
    assert june["price_source_status"] == "RECONCILED_PPAC_REVISION_AND_DAILY_RSP"
    assert june["price_source_days_covered"] == 30
    assert 65 < june["retail_price_inr_litre"] < 67
