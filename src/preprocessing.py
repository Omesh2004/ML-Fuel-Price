from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .data import COLUMN_ALIASES, UNVERIFIED_COLUMNS, apply_monthly_updates, coverage_table, load_monthly_master, validate_value_constraints


def configured_update_paths(config: dict) -> list[Path]:
    """Audited update patches in application order (synthetic drivers last, optional)."""
    paths = [Path(p) for p in config.get("updates_paths", [])]
    if config.get("use_synthetic_drivers", True) and config.get("synthetic_updates_path"):
        paths.append(Path(config["synthetic_updates_path"]))
    return paths


def robust_outlier_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    """Flag extreme observations for review; never delete or winsorise them."""
    rows = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if col in {"price_source_days_covered", "price_source_distinct_daily_prices", "usd_inr_observation_days",
                   "working_days", "weekend_days", "holidays", "diwali_month", "tax_change_month"}:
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
    from .data import coerce_numeric_columns, normalize_schema, validate_monthly_index
    # normalize_schema again so derived columns (crude INR/bbl) use patched FX values.
    df = validate_value_constraints(coerce_numeric_columns(validate_monthly_index(normalize_schema(df))))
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
        f"- Demand source-status counts: {statuses if statuses else 'not recorded'}",
        f"- Price source-status counts: {price_statuses if price_statuses else 'not recorded'}",
        "",
        "## Variable classification (observed / derived / synthetic estimate)",
        "| Variable | Filled | Observed or derived | Synthetic estimate | Class |",
        "|---|---:|---:|---:|---|",
    ]
    for _, row in coverage.iterrows():
        if row["column"] in UNVERIFIED_COLUMNS or row["column"] in COLUMN_ALIASES or row["column"].endswith(("_days_covered", "_distinct_daily_prices", "_observation_days")):
            continue
        observed = int(row["non_missing"] - row["synthetic_values"])
        report.append(f"| `{row['column']}` | {int(row['non_missing'])}/{n} | {observed} | {int(row['synthetic_values'])} | {row['status']} |")
    report += [
        "",
        "Synthetic values are deterministic best estimates (status prefix `SYNTHETIC_`) used only for",
        "explanatory variables. They must be disclosed as estimates; targets are never synthetic.",
        "",
        "## Preprocessing policy",
        "1. Source names are mapped to canonical model names; original source columns remain for traceability.",
        "2. Targets (demand, Delhi price) are never zero-filled, interpolated, forward-filled or synthesised.",
        "3. Explanatory-variable gaps are filled first from external observed sources (FRED USD/INR, OECD IIP, IMD rainfall, calendar), then from labelled synthetic estimates when `use_synthetic_drivers` is true. Each value's `<column>_source_status` records which.",
        "4. Any remaining feature gaps are handled by median imputation with missingness indicators fitted inside each training fold only.",
        "5. Extreme values are flagged, not removed. COVID-19, policy and market shocks are kept, with indicator variables.",
        "6. The raw pasted vehicle-count column is all-vehicle Vahan registrations with incomplete early coverage; it is used only for the seasonal shape of the synthetic registration series, never as fleet stock.",
        "7. Crude INR/bbl is derived only from same-month crude USD/bbl and USD/INR.",
        "8. Publication lags are applied before feature construction; row-level release vintages are still unavailable, so backtests are retrospective.",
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
