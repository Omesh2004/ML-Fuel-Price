from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .data import UNVERIFIED_COLUMNS, apply_monthly_updates, coverage_table, load_monthly_master, validate_value_constraints


def robust_outlier_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    """Flag extreme observations for review; never delete or winsorise them."""
    rows = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if col in {"price_source_days_covered", "price_source_distinct_daily_prices"}:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        valid = values.dropna()
        if len(valid) < 8:
            continue
        median = float(valid.median())
        mad = float(np.median(np.abs(valid.to_numpy() - median)))
        if mad > 0:
            robust_z = 0.67448975 * (values - median) / mad
            flagged = robust_z.abs() > 5.0
            method = "modified_z_gt_5"
        else:
            q1, q3 = valid.quantile([0.25, 0.75])
            iqr = float(q3 - q1)
            if iqr <= 0:
                continue
            flagged = (values < q1 - 3 * iqr) | (values > q3 + 3 * iqr)
            method = "extreme_iqr_3"
        for idx in df.index[flagged.fillna(False)]:
            rows.append({
                "month": df.loc[idx, "month"],
                "column": col,
                "value": values.loc[idx],
                "method": method,
                "action": "FLAG_ONLY_RETAIN_OBSERVATION",
                "source_status": "UNVERIFIED" if col in UNVERIFIED_COLUMNS else "REVIEW_SOURCE_AND_EVENT",
            })
    return pd.DataFrame(rows, columns=["month", "column", "value", "method", "action", "source_status"])


def prepare_dataset(
    input_path: str | Path,
    output_path: str | Path,
    report_dir: str | Path,
    update_path: str | Path | list[str | Path] | tuple[str | Path, ...] | None = None,
) -> pd.DataFrame:
    """Standardise, apply audited source patches, and emit QC artifacts.

    Patches only fill missing values by default and cannot silently overwrite
    an observed source value. Target gaps are never imputed.
    """
    df = load_monthly_master(input_path, require_targets=False)
    df = apply_monthly_updates(df, update_path)
    # Re-normalise and validate after applying any patch.
    from .data import coerce_numeric_columns, validate_monthly_index
    df = validate_value_constraints(coerce_numeric_columns(validate_monthly_index(df)))
    output_path = Path(output_path)
    report_dir = Path(report_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # Explicitly materialise the aliases expected by the existing model code.
    df.to_csv(output_path, index=False, na_rep="")
    coverage = coverage_table(df)
    coverage.to_csv(report_dir / "missingness_report.csv", index=False)
    outliers = robust_outlier_diagnostics(df)
    outliers.to_csv(report_dir / "outlier_diagnostics.csv", index=False)

    n = len(df)
    target_rows = []
    for target in ("demand_tmt", "retail_price_inr_litre"):
        if target in df.columns:
            observed = int(df[target].notna().sum())
        else:
            observed = 0
        target_rows.append((target, observed, n - observed))

    crude = int(df["crude_usd_bbl"].notna().sum()) if "crude_usd_bbl" in df.columns else 0
    fx = int(df["usd_inr"].notna().sum()) if "usd_inr" in df.columns else 0
    fob = int(df["petrol_fob_usd_bbl"].notna().sum()) if "petrol_fob_usd_bbl" in df.columns else 0
    verified_aux = [c for c in ("petrol_fleet_vehicles", "iip_index", "gdp_real", "rainfall_mm", "temperature_c", "ev_share") if c in df.columns and df[c].notna().any()]
    report = [
        "# Preprocessing and model-readiness report",
        "",
        f"- Monthly rows: {n}",
        f"- Period: {df['month'].min():%Y-%m} to {df['month'].max():%Y-%m}",
        "- Monthly key: unique and gap-checked",
        "- Schema aliases: applied where source columns existed",
        f"- Update patch applied: `{', '.join(map(str, update_path)) if isinstance(update_path, (list, tuple)) else update_path}`" if update_path else "- Update patch applied: none",
        "- Missing values imputed in saved master: 0",
        "- Target values invented or interpolated: 0",
        "- Outliers: flagged for review only; no rows removed or winsorised",
        "",
        "## Target availability",
        "| Target | Observed | Missing |",
        "|---|---:|---:|",
    ]
    report.extend([f"| `{name}` | {obs} | {miss} |" for name, obs, miss in target_rows])
    if "demand_source_status" in df.columns:
        statuses = df.loc[df.get("demand_tmt", pd.Series(index=df.index, dtype=float)).notna(), "demand_source_status"].value_counts(dropna=False).to_dict()
    else:
        statuses = {}
    if "price_source_status" in df.columns:
        price_statuses = df.loc[df.get("retail_price_inr_litre", pd.Series(index=df.index, dtype=float)).notna(), "price_source_status"].value_counts(dropna=False).to_dict()
    else:
        price_statuses = {}
    report += [
        "",
        "## Verified source coverage in this upload",
        f"- Indian Basket crude USD/bbl: {crude}/{n}",
        f"- USD/INR: {fx}/{n}",
        f"- International petrol FOB: {fob}/{n}",
        f"- Demand source-status counts: {statuses if statuses else 'not recorded'}",
        f"- Price source-status counts: {price_statuses if price_statuses else 'not recorded'}",
        f"- Other verified auxiliary model series detected: {', '.join(verified_aux) if verified_aux else 'none'}",
        "",
        "## Preprocessing policy",
        "1. Source names are mapped to canonical model names; original source columns remain for traceability.",
        "2. Missing targets are not zero-filled, interpolated, or forward-filled.",
        "3. Missing explanatory variables remain missing in the master. Median imputation and missingness indicators are fitted inside each training fold only.",
        "4. Extreme values are flagged, not automatically removed. COVID-19, policy and real market shocks must remain unless a source error is proven.",
        "5. The user-pasted rainfall and vehicle-count columns are explicitly unverified and excluded from model features by default.",
        "6. VAT percentage, excise INR/litre and total tax must remain separate until historical effective-date and price-base information is verified.",
        "7. Crude INR/bbl is derived only when both crude USD/bbl and USD/INR are available for the same month.",
        "8. Known-late monthly explanatory series use conservative publication lags in feature engineering; release-date vintages are still required for a certified point-in-time backtest.",
        "",
        "## Model readiness",
    ]
    if any(miss > 0 for _, _, miss in target_rows):
        report += [
            "**NOT READY FOR REAL-DATA FORECAST TRAINING.** Both target histories are incomplete. The runner skips stages that do not meet the configured rolling-origin coverage gate; no accuracy claim should be made from this dataset yet.",
        ]
    else:
        report += [
            "Both target columns have observed values. Verify release-date/vintage availability before treating backtests as operational real-time forecasts.",
        ]
    report += [
        "",
        "## Outputs",
        f"- Standardised master: `{output_path}`",
        f"- Missingness report: `{report_dir / 'missingness_report.csv'}`",
        f"- Outlier diagnostics: `{report_dir / 'outlier_diagnostics.csv'}`",
        "",
        "The cleaned master is a schema-standardised source table, not an imputed modelling matrix. Feature imputation is performed only within chronological training folds.",
    ]
    (report_dir / "data_quality_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return df
