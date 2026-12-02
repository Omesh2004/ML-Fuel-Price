"""Build the explanatory-variable patches used by the demand and price stages.

Writes two audited update patches (consumed by prepare_data.py / run.py):

* data/updates/external_observed_drivers_monthly.csv   - FRED FX gap fill, OECD IIP,
  IMD rainfall table, calendar variables.
* data/updates/synthetic_drivers_monthly.csv           - clearly labelled synthetic
  best estimates for drivers with no machine-readable official source here.

Run from the project root:  python scripts/build_driver_data.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml

from src.data import apply_monthly_updates, load_monthly_master
from src.drivers import build_driver_patches

BASE_PATCHES = [
    "data/updates/ppac_motor_spirit_full_history.csv",
    "data/updates/ppac_delhi_petrol_monthly_pre2017.csv",
    "data/updates/ppac_delhi_petrol_monthly_2017_06_2026_10.csv",
    "data/updates/rbi_usd_inr_monthly.csv",
    "data/updates/ppac_petrol_fob_monthly.csv",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--fred-fx", type=Path, default=Path("data/raw/market/fred_exinus_monthly.csv"))
    parser.add_argument("--oecd-iip", type=Path, default=Path("data/raw/market/fred_oecd_india_iip_monthly.csv"))
    parser.add_argument("--rainfall", type=Path, default=Path("data/raw/user_supplied_rainfall_table_UNVERIFIED.md"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/updates"))
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    master = load_monthly_master(ROOT / config["raw_data_path"])
    master = apply_monthly_updates(master, [ROOT / p for p in BASE_PATCHES])

    external, synthetic, notes = build_driver_patches(
        master, fred_fx_path=ROOT / args.fred_fx, oecd_iip_path=ROOT / args.oecd_iip,
        rainfall_table_path=ROOT / args.rainfall)

    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    external.to_csv(out / "external_observed_drivers_monthly.csv", index=False)
    synthetic.to_csv(out / "synthetic_drivers_monthly.csv", index=False)
    notes_path = ROOT / "data/metadata/driver_construction_notes.json"
    notes_path.write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")

    for name, frame in (("external/derived", external), ("synthetic", synthetic)):
        values = [c for c in frame.columns if c != "month" and not c.endswith("_source_status")]
        print(f"{name}: " + ", ".join(f"{c}={int(frame[c].notna().sum())}" for c in values))
    print(json.dumps(notes, indent=2))


if __name__ == "__main__":
    main()
