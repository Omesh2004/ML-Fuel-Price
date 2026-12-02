from __future__ import annotations

from pathlib import Path
from collections.abc import Sequence
import numpy as np
import pandas as pd

# Uploaded BTP source names -> stable modelling names.
COLUMN_ALIASES = {
    "petrol_demand_tmt": "demand_tmt",
    "delhi_petrol_retail_price_inr_litre": "retail_price_inr_litre",
    "indian_basket_crude_usd_bbl": "crude_usd_bbl",
    "usd_inr_monthly_avg": "usd_inr",
    "indian_basket_crude_inr_bbl": "crude_inr_bbl",
    "international_petrol_fob_usd_bbl": "petrol_fob_usd_bbl",
    "central_excise_total_petrol_inr_litre": "central_excise_inr_litre",
    "delhi_vat_rate_pct_historical": "delhi_vat_rate_pct",
    "iip_index_2011_12_base": "iip_index",
    "real_gdp_constant_price": "gdp_real",
    "active_petrol_fleet_vehicles": "petrol_fleet_vehicles",
}

UNVERIFIED_COLUMNS = {
    "rainfall_mm_user_supplied_unverified",
    "vehicle_count_user_supplied_unverified",
    "vehicle_growth_pct_user_supplied_unverified",
}

NUMERIC_CANONICAL_COLUMNS = {
    "demand_tmt", "retail_price_inr_litre", "crude_usd_bbl", "usd_inr",
    "crude_inr_bbl", "petrol_fob_usd_bbl", "central_excise_inr_litre",
    "delhi_vat_rate_pct", "iip_index", "gdp_real", "petrol_fleet_vehicles",
    "rainfall_mm", "temperature_c", "ev_share", "working_days", "holidays",
    "tax_inr_litre", "price_source_days_covered", "price_source_distinct_daily_prices", *UNVERIFIED_COLUMNS,
    "usd_inr_observation_days", "weekend_days", "diwali_month", "tax_change_month",
    "vehicle_registrations",
}

# Columns an audited update patch may fill (plus *_status/_source_url/... metadata).
PATCHABLE_COLUMNS = {
    "petrol_demand_tmt", "demand_tmt", "retail_price_inr_litre",
    "delhi_petrol_retail_price_inr_litre", "crude_usd_bbl", "usd_inr",
    "petrol_fob_usd_bbl", "central_excise_inr_litre", "delhi_vat_rate_pct",
    "price_source_days_covered", "price_source_distinct_daily_prices",
    "usd_inr_observation_days", "iip_index", "gdp_real", "rainfall_mm",
    "temperature_c", "ev_share", "working_days", "weekend_days", "holidays",
    "diwali_month", "tax_change_month", "vehicle_registrations", "petrol_fleet_vehicles",
}
METADATA_SUFFIXES = ("_status", "_published_at", "_source_url", "_method", "_dataset_vintage")


def _to_numeric(series: pd.Series) -> pd.Series:
    """Coerce common published numeric formats without changing missing values."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype("string").str.strip().str.replace(",", "", regex=False)
    cleaned = cleaned.replace({"": pd.NA, "-": pd.NA, "—": pd.NA, "NA": pd.NA, "N/A": pd.NA, "NULL": pd.NA, "null": pd.NA, "None": pd.NA, "--": pd.NA, "n.a.": pd.NA})
    return pd.to_numeric(cleaned, errors="coerce")


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Create canonical aliases while retaining all original source columns."""
    out = df.copy()
    if "month" not in out.columns:
        raise ValueError("Dataset must contain a 'month' column.")

    for source, canonical in COLUMN_ALIASES.items():
        if source not in out.columns:
            continue
        source_values = _to_numeric(out[source])
        if canonical not in out.columns:
            out[canonical] = source_values
        else:
            # A canonical column may have been created earlier but left blank.
            canonical_values = _to_numeric(out[canonical])
            out[canonical] = canonical_values.where(canonical_values.notna(), source_values)

    # Derive only from same-month observed values. Never substitute crude for FOB.
    if {"crude_usd_bbl", "usd_inr"}.issubset(out.columns):
        crude = _to_numeric(out["crude_usd_bbl"])
        fx = _to_numeric(out["usd_inr"])
        derived = crude * fx
        if "crude_inr_bbl" in out.columns:
            existing = _to_numeric(out["crude_inr_bbl"])
            out["crude_inr_bbl"] = existing.where(existing.notna(), derived)
        else:
            out["crude_inr_bbl"] = derived
    return out


def validate_monthly_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if out.empty:
        raise ValueError("Dataset contains no monthly observations.")
    out["month"] = pd.to_datetime(out["month"], errors="raise").dt.to_period("M").dt.to_timestamp()
    if out["month"].isna().any():
        raise ValueError("Dataset contains a missing month key.")
    out = out.sort_values("month").reset_index(drop=True)
    if out["month"].duplicated().any():
        duplicates = out.loc[out["month"].duplicated(keep=False), "month"].dt.strftime("%Y-%m").tolist()
        raise ValueError(f"Duplicate monthly rows found: {duplicates[:10]}")
    expected = pd.date_range(out["month"].min(), out["month"].max(), freq="MS")
    missing_months = expected.difference(pd.DatetimeIndex(out["month"]))
    if len(missing_months):
        examples = [x.strftime("%Y-%m") for x in missing_months[:10]]
        raise ValueError(f"Monthly index has missing months: {examples}")
    return out


def coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in NUMERIC_CANONICAL_COLUMNS:
        if col in out.columns:
            out[col] = _to_numeric(out[col])
    # Coerce source-side aliases too, so CSV values with commas don't remain text.
    for source in COLUMN_ALIASES:
        if source in out.columns:
            out[source] = _to_numeric(out[source])
    return out


def apply_monthly_updates(
    df: pd.DataFrame,
    update_path: str | Path | Sequence[str | Path] | None,
    *,
    allow_overwrite: bool = False,
) -> pd.DataFrame:
    """Apply a documented source patch to existing months only.

    Updates fill missing values by default. Conflicting already-observed values
    raise an error unless allow_overwrite=True, preventing silent source changes.
    """
    if update_path is None:
        return df.copy()
    if isinstance(update_path, Sequence) and not isinstance(update_path, (str, bytes, Path)):
        out = df.copy()
        for patch_path in update_path:
            out = apply_monthly_updates(out, patch_path, allow_overwrite=allow_overwrite)
        return out
    update_path = Path(update_path)
    if not update_path.exists():
        raise FileNotFoundError(f"Update file not found: {update_path}")

    updates = pd.read_csv(update_path)
    if "month" not in updates.columns:
        raise ValueError("Update file must contain a 'month' column.")
    updates["month"] = pd.to_datetime(updates["month"], errors="raise").dt.to_period("M").dt.to_timestamp()
    if updates["month"].duplicated().any():
        raise ValueError("Update file contains duplicate month keys.")

    out = df.copy()
    unknown_months = sorted(set(updates["month"]) - set(out["month"]))
    if unknown_months:
        examples = [x.strftime("%Y-%m") for x in unknown_months[:10]]
        raise ValueError(f"Update file contains months outside the master index: {examples}")

    keyed = out.set_index("month")
    upd = updates.set_index("month")
    for col in upd.columns:
        if col not in PATCHABLE_COLUMNS and not col.endswith(METADATA_SUFFIXES):
            raise ValueError(f"Update file contains unsupported column: {col}")
        if col.endswith(METADATA_SUFFIXES):
            if col not in keyed.columns:
                keyed[col] = pd.Series(pd.NA, index=keyed.index, dtype="string")
            else:
                keyed[col] = keyed[col].astype("string")
            # Only write metadata the patch actually supplies; a blank cell in a
            # later patch must not erase provenance recorded by an earlier one.
            incoming = upd[col].astype("string")
            incoming = incoming[incoming.notna() & (incoming.str.len() > 0)]
            keyed.loc[incoming.index, col] = incoming
            continue
        canonical = COLUMN_ALIASES.get(col, col)
        values = _to_numeric(upd[col])
        if canonical not in keyed.columns:
            keyed[canonical] = np.nan
        current = _to_numeric(keyed[canonical])
        overlap = current.reindex(upd.index).notna() & values.notna()
        if overlap.any() and not allow_overwrite:
            conflicts = current.reindex(upd.index)[overlap].to_numpy() != values[overlap].to_numpy()
            if conflicts.any():
                months = upd.index[overlap][conflicts]
                raise ValueError(
                    f"Update conflicts with existing {canonical} values at "
                    f"{[x.strftime('%Y-%m') for x in months[:10]]}"
                )
        if allow_overwrite:
            keyed.loc[upd.index, canonical] = values
        else:
            incoming = values.reindex(upd.index)
            old = current.reindex(upd.index)
            keyed.loc[upd.index, canonical] = old.where(old.notna(), incoming)
    return keyed.reset_index()


def validate_value_constraints(df: pd.DataFrame) -> pd.DataFrame:
    """Reject non-finite and physically invalid observed values.

    This is called both before and after update patches so external patches
    cannot bypass the source-table validation contract.
    """
    out = df.copy()
    for col in NUMERIC_CANONICAL_COLUMNS:
        if col not in out.columns:
            continue
        values = _to_numeric(out[col])
        observed = values.dropna()
        if np.isinf(observed.to_numpy(dtype=float)).any():
            raise ValueError(f"{col} contains infinite values.")
        out[col] = values

    positive_columns = (
        "demand_tmt", "retail_price_inr_litre", "crude_usd_bbl",
        "usd_inr", "petrol_fob_usd_bbl",
    )
    for col in positive_columns:
        if col in out.columns:
            observed = out[col].dropna()
            if (observed <= 0).any():
                raise ValueError(f"{col} contains non-positive observed values.")

    for col in ("central_excise_inr_litre", "tax_inr_litre"):
        if col in out.columns and (out[col].dropna() < 0).any():
            raise ValueError(f"{col} contains negative observed values.")

    if "delhi_vat_rate_pct" in out.columns:
        vat = out["delhi_vat_rate_pct"].dropna()
        if ((vat < 0) | (vat > 100)).any():
            raise ValueError("delhi_vat_rate_pct must be between 0 and 100.")

    if "price_source_days_covered" in out.columns:
        covered = out["price_source_days_covered"]
        month_days = pd.to_datetime(out["month"]).dt.days_in_month
        invalid = covered.notna() & ((covered < 1) | (covered > month_days))
        if invalid.any():
            months = out.loc[invalid, "month"].dt.strftime("%Y-%m").tolist()
            raise ValueError(f"price_source_days_covered is outside calendar-month bounds: {months[:10]}")

    if "price_source_distinct_daily_prices" in out.columns:
        distinct = out["price_source_distinct_daily_prices"]
        covered = out["price_source_days_covered"] if "price_source_days_covered" in out.columns else None
        invalid = distinct.notna() & (distinct < 1)
        if covered is not None:
            invalid = invalid | (distinct.notna() & covered.notna() & (distinct > covered))
        if invalid.any():
            months = out.loc[invalid, "month"].dt.strftime("%Y-%m").tolist()
            raise ValueError(f"price_source_distinct_daily_prices is inconsistent with coverage: {months[:10]}")
    return out


def load_monthly_master(
    path: str | Path,
    *,
    require_targets: bool = False,
) -> pd.DataFrame:
    """Load, standardise and validate the monthly master without target imputation."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    df = normalize_schema(df)
    df = validate_monthly_index(df)
    df = coerce_numeric_columns(df)
    df = validate_value_constraints(df)

    if require_targets:
        missing = [c for c in ("demand_tmt", "retail_price_inr_litre") if c not in df.columns or df[c].isna().any()]
        if missing:
            raise ValueError(f"Targets are missing or incomplete: {missing}. Targets are never imputed.")
    return df


def coverage_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(df)
    for col in df.columns:
        if col == "month" or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        nonmissing = int(df[col].notna().sum())
        status_col = f"{col}_source_status"
        synthetic = 0
        if status_col in df.columns:
            synthetic = int(df.loc[df[col].notna(), status_col].astype("string")
                            .str.startswith("SYNTHETIC").fillna(False).sum())
        if col in UNVERIFIED_COLUMNS:
            status = "UNVERIFIED_USER_SUPPLIED"
        elif nonmissing == 0:
            status = "MISSING"
        elif synthetic == nonmissing:
            status = "SYNTHETIC_ESTIMATE"
        elif synthetic:
            status = "OBSERVED_PLUS_SYNTHETIC_GAP_FILL"
        else:
            status = "OBSERVED_OR_DERIVED"
        rows.append({
            "column": col,
            "non_missing": nonmissing,
            "synthetic_values": synthetic,
            "missing": n - nonmissing,
            "coverage_pct": round(100 * nonmissing / n, 2) if n else np.nan,
            "status": status,
        })
    return pd.DataFrame(rows).sort_values(["coverage_pct", "column"], ascending=[True, True]).reset_index(drop=True)
