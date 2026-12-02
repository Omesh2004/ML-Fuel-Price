from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data import apply_monthly_updates, coverage_table, load_monthly_master, normalize_schema
from src.preprocessing import configured_update_paths, prepare_dataset

ROOT = Path(__file__).resolve().parents[1]


def _master():
    return pd.DataFrame({"month": pd.date_range("2020-01-01", periods=3, freq="MS"),
                         "demand_tmt": [1.0, np.nan, 3.0]})


def test_uploaded_schema_maps_to_canonical_names_without_filling_targets():
    raw = pd.DataFrame({"month": ["2020-01-01"], "petrol_demand_tmt": ["1,200"],
                        "indian_basket_crude_usd_bbl": [80.0], "usd_inr_monthly_avg": [70.0]})
    out = normalize_schema(raw)
    assert out.loc[0, "demand_tmt"] == 1200
    assert out.loc[0, "crude_inr_bbl"] == pytest.approx(5600)


def test_update_refuses_to_overwrite_observed_values(tmp_path):
    patch = tmp_path / "p.csv"
    pd.DataFrame({"month": ["2020-01-01"], "demand_tmt": [9.0]}).to_csv(patch, index=False)
    with pytest.raises(ValueError, match="conflicts"):
        apply_monthly_updates(_master(), patch)


def test_update_fills_gaps_and_later_blank_metadata_does_not_erase_provenance(tmp_path):
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    pd.DataFrame({"month": ["2020-02-01"], "demand_tmt": [2.0], "demand_source_status": ["OBSERVED"]}).to_csv(first, index=False)
    pd.DataFrame({"month": ["2020-02-01", "2020-03-01"], "demand_source_status": ["", "LATER"]}).to_csv(second, index=False)
    out = apply_monthly_updates(_master(), [first, second]).set_index("month")
    assert out.loc["2020-02-01", "demand_tmt"] == 2.0
    assert out.loc["2020-02-01", "demand_source_status"] == "OBSERVED"
    assert out.loc["2020-03-01", "demand_source_status"] == "LATER"


def test_update_rejects_unknown_columns_and_months(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"month": ["2020-01-01"], "mystery": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="unsupported"):
        apply_monthly_updates(_master(), bad)
    pd.DataFrame({"month": ["2030-01-01"], "demand_tmt": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="outside"):
        apply_monthly_updates(_master(), bad)


def test_coverage_table_counts_synthetic_values():
    df = pd.DataFrame({"month": pd.date_range("2020-01-01", periods=3, freq="MS"), "ev_share": [1.0, 2.0, 3.0],
                       "ev_share_source_status": ["OBSERVED", "SYNTHETIC_X", "SYNTHETIC_X"]})
    row = coverage_table(df).set_index("column").loc["ev_share"]
    assert row["synthetic_values"] == 2
    assert row["status"] == "OBSERVED_PLUS_SYNTHETIC_GAP_FILL"


def test_real_master_has_complete_targets_and_labelled_drivers(tmp_path):
    config = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    paths = [ROOT / p for p in configured_update_paths(config)]
    df = prepare_dataset(ROOT / config["raw_data_path"], tmp_path / "m.csv", tmp_path / "qc", update_path=paths)
    assert len(df) == 187
    for col in ("demand_tmt", "retail_price_inr_litre", "usd_inr", "iip_index", "petrol_fleet_vehicles",
                "petrol_fob_usd_bbl", "central_excise_inr_litre", "crude_inr_bbl"):
        assert df[col].notna().all(), col
    # Targets are never synthetic.
    for target in ("demand_source_status", "price_source_status"):
        assert not df[target].astype(str).str.startswith("SYNTHETIC").any()
    # Every synthetic driver value carries a status label.
    for col in ("petrol_fleet_vehicles", "gdp_real", "ev_share"):
        assert df[f"{col}_source_status"].astype(str).str.startswith("SYNTHETIC").all()
    # Observed FOB months keep their PPAC status.
    assert (df["petrol_fob_usd_bbl_source_status"].astype(str).str.startswith("OBSERVED")).sum() == 60
    reloaded = load_monthly_master(tmp_path / "m.csv")
    assert reloaded["month"].is_monotonic_increasing
