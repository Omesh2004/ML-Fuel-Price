import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_toy_frame(n: int = 140, seed: int = 0) -> pd.DataFrame:
    """Small synthetic monthly table with every column the pipeline uses."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2011-04-01", periods=n, freq="MS")
    t = np.arange(n)
    season = 1 + 0.05 * np.sin(2 * np.pi * months.month / 12)
    demand = 1200 * np.exp(0.006 * t) * season * np.exp(rng.normal(0, 0.01, n))
    price = 60 + np.floor(t / 9) * 1.5
    from src.drivers import calendar_features
    cal = calendar_features(months)
    return pd.DataFrame({
        "month": months, "demand_tmt": demand, "retail_price_inr_litre": price,
        "crude_usd_bbl": 80 + 10 * np.sin(t / 7), "usd_inr": 60 + 0.1 * t,
        "petrol_fob_usd_bbl": 90 + 10 * np.sin(t / 7), "iip_index": 100 * np.exp(0.003 * t) * season,
        "gdp_real": 2e6 * np.exp(0.005 * t), "petrol_fleet_vehicles": 9e7 * np.exp(0.006 * t),
        "vehicle_registrations": 1.4e6 * season, "ev_share": np.linspace(0.1, 5, n),
        "rainfall_mm": 50 + 40 * np.sin(2 * np.pi * months.month / 12), "temperature_c": 25.0,
        "central_excise_inr_litre": 20.0, "delhi_vat_rate_pct": 25.0,
        "working_days": cal["working_days"], "holidays": cal["holidays"],
    })


@pytest.fixture
def toy():
    return make_toy_frame()
