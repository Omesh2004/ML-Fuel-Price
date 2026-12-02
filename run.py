"""End-to-end pipeline: data -> Stage 1 demand -> Stage 2 price -> tests -> forecasts.

Outputs go to artifacts/runs/<run_id>/ with a provenance manifest.  The final
24 months are the untouched test window: hyperparameters are tuned and models
are selected on earlier data only (report Section 6.10).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import uuid
import warnings

import numpy as np
import pandas as pd
import sklearn
import yaml

from src import figures
from src.data import load_monthly_master
from src.demand import (ARIMAX, BENCHMARKS, HYBRID, MODEL_FAMILY, ORACLE_MODELS, SPEC_A, TIME_SERIES,
                        DemandForecaster, demand_oof_series, evaluate_demand)
from src.diagnostics import (correlation_analysis, permutation_importance_table, residual_diagnostics,
                             stationarity_tests)
from src.evaluation import assess_backtest_readiness, common_target_set, dm_table, select_models, summarise
from src.features import COVID_END, COVID_START
from src.forecast import demand_scenarios, empirical_interval, future_forecasts, price_scenarios
from src.hybrid import intensity_elasticities
from src.models import HYPERPARAMETER_GRIDS
from src.preprocessing import configured_update_paths, prepare_dataset
from src.price_stage import PRICE_MODELS, PriceForecaster, evaluate_price
from src.sensitivity import run_sensitivity

DEMAND_MODELS = [*BENCHMARKS, *TIME_SERIES, *ARIMAX, *SPEC_A, *HYBRID]
PRICE_NON_SELECTABLE = {"B3_proportional_reference"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def validate_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("Configuration file must contain a YAML mapping.")
    horizons = config.get("horizons", [1, 3, 6, 12])
    if not isinstance(horizons, list) or not horizons or any(type(h) is not int or h < 1 for h in horizons) \
            or len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be a non-empty list of unique positive integers.")
    for key in ("initial_train_months", "test_months", "stage2_min_train_rows"):
        if type(config.get(key, 1)) is not int or config.get(key, 1) < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("target_release_lag_months", "retail_price_target_release_lag_months", "random_seed"):
        if type(config.get(key, 0)) is not int or config.get(key, 0) < 0:
            raise ValueError(f"{key} must be a non-negative integer.")
    lags = config.get("release_lags_months", {})
    if not isinstance(lags, dict) or any(type(v) is not int or v < 0 for v in lags.values()):
        raise ValueError("release_lags_months must map source names to non-negative integer lags.")


def hypothesis_summary(dmet: pd.DataFrame, pmet: pd.DataFrame, ddm: pd.DataFrame, pdm: pd.DataFrame,
                       pfc: pd.DataFrame | None = None) -> pd.DataFrame:
    """H1-H3 (report 5.1) on the untouched test window.

    The driver-based model compared in H1/H2 is chosen on the development
    window, so the test window is used only to evaluate, never to pick.
    """
    rows = []
    test = dmet[dmet["window"] == "test"].set_index(["horizon", "model"])
    dev = dmet[dmet["window"] == "development"].set_index(["horizon", "model"])
    driver_models = [m for m in [*SPEC_A, "arimax_forecast_drivers", "hybrid_forecast_fleet"]]
    for h in sorted(dmet["horizon"].unique()):
        if h not in test.index.get_level_values(0) or h not in dev.index.get_level_values(0):
            continue
        t, d = test.loc[h], dev.loc[h]
        candidates = d.loc[d.index.intersection(driver_models).intersection(t.index)]["mae"]
        if candidates.empty:
            rows.append({"hypothesis": "H1/H2 (no driver-based model scored on the development window)",
                         "horizon": h, "model": "", "mae": np.nan, "comparison": "", "dm_p_values": "",
                         "supported": False})
            continue
        best = candidates.idxmin()
        bench = {b: t.loc[b, "mae"] for b in ("seasonal_naive", "sarima") if b in t.index}
        sig = ddm[(ddm["window"] == "test") & (ddm["horizon"] == h) & (ddm["model_1"] == best)]
        rows.append({"hypothesis": "H1 exogenous drivers beat seasonal-naive and ARIMA", "horizon": h,
                     "model": best, "mae": t.loc[best, "mae"],
                     "comparison": "; ".join(f"{k} MAE {v:.1f}" for k, v in bench.items()),
                     "dm_p_values": "; ".join(f"vs {r.model_2}: p={r.p_value:.3f}" for r in sig.itertuples()),
                     "supported": bool(all(t.loc[best, "mae"] < v for v in bench.values()))})
        spec_a = d.loc[d.index.intersection(list(SPEC_A)).intersection(t.index)]["mae"]
        if spec_a.empty:
            continue
        best_a = spec_a.idxmin()
        best_a_mae = t.loc[best_a, "mae"]
        hyb = t.loc["hybrid_forecast_fleet", "mae"] if "hybrid_forecast_fleet" in t.index else np.nan
        sig = ddm[(ddm["window"] == "test") & (ddm["horizon"] == h) & (ddm["model_1"] == "hybrid_forecast_fleet")
                  & (ddm["model_2"] == best_a)]
        rows.append({"hypothesis": "H2 hybrid comparable to best direct ML (within 10% MAE)", "horizon": h,
                     "model": "hybrid_forecast_fleet", "mae": hyb,
                     "comparison": f"dev-selected Spec-A {best_a} MAE {best_a_mae:.1f}",
                     "dm_p_values": "; ".join(f"vs {r.model_2}: p={r.p_value:.3f}" for r in sig.itertuples()),
                     "supported": bool(np.isfinite(hyb) and hyb <= 1.10 * best_a_mae)})
    # H3 is an ablation, so B4 and B2 are compared on the months where both exist
    # (paired), even if B4 covers too few months to enter the all-model common set.
    test_price = pfc[pfc["window"] == "test"] if pfc is not None else pd.DataFrame()
    for h in sorted(pmet["horizon"].unique()):
        part = test_price[test_price["horizon"] == h].pivot_table(index="target_month", columns="model", values="prediction")
        actual = test_price[test_price["horizon"] == h].groupby("target_month")["actual"].first()
        if not {"B2_market_ridge", "B4_market_plus_demand"}.issubset(part.columns):
            continue
        paired = part[["B2_market_ridge", "B4_market_plus_demand"]].dropna()
        err = paired.sub(actual.loc[paired.index], axis=0).abs().mean()
        b2, b4 = float(err["B2_market_ridge"]), float(err["B4_market_plus_demand"])
        dm = pdm[(pdm["window"] == "test") & (pdm["horizon"] == h) & (pdm["model_1"] == "B4_market_plus_demand")
                 & (pdm["model_2"] == "B2_market_ridge")]
        p = float(dm["p_value"].iloc[0]) if len(dm) else np.nan
        rows.append({"hypothesis": "H3 forecast demand lowers price error (B4 vs B2)", "horizon": h,
                     "model": "B4_market_plus_demand", "mae": b4,
                     "comparison": f"B2 MAE {b2:.3f} on the same {len(paired)} months",
                     "dm_p_values": f"p={p:.3f}", "supported": bool(b4 < b2 and np.isfinite(p) and p < 0.05)})
    return pd.DataFrame(rows)


def write_summary(path: Path, ctx: dict) -> None:
    def table(frame: pd.DataFrame, cols: list[str], fmt: int = 3) -> str:
        frame = frame[cols].copy()
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in frame.iterrows():
            lines.append("| " + " | ".join(f"{v:.{fmt}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
        return "\n".join(lines)
    d, p = ctx["demand_metrics"], ctx["price_metrics"]
    lines = [f"# Results summary - run {ctx['run_id']}", "",
             f"Data: {ctx['first']} to {ctx['last']} ({ctx['rows']} months). Test window (untouched): "
             f"{ctx['test_start']} to {ctx['last']}. Development window (selection): {ctx['dev_start']} to {ctx['dev_end']}.",
             f"Synthetic driver estimates used: {ctx['synthetic']}.", "",
             "## Selected models (lowest development-window MAE; oracle models excluded)", "",
             table(ctx["selection"], ["stage", "horizon", "selected_model", "selection_mae", "selection_mape_pct"]), "",
             "## Table 10 - demand models, test window", "",
             table(d[d.window == "test"], ["horizon", "model", "n", "mae", "mse", "rmse", "mape_pct", "mase", "r2",
                                            "skill_vs_seasonal_naive"]), "",
             "## Table 11 - price models, test window", "",
             table(p[p.window == "test"], ["horizon", "model", "n", "mae", "mse", "rmse", "mape_pct", "mase", "r2"]), "",
             "## Hypotheses (test window)", "",
             table(ctx["hypotheses"], ["hypothesis", "horizon", "model", "mae", "comparison", "dm_p_values", "supported"]), "",
             "## Table 12 - future forecasts (80% empirical intervals)", "",
             table(ctx["future"], ["stage", "horizon", "origin_month", "target_month", "model", "forecast",
                                   "lower_80", "upper_80"], 2), "",
             "Forecasts are conditional on the stated data and assumptions. Explanatory variables with status "
             "prefix SYNTHETIC_ are estimates, not official observations; see artifacts/preprocessing/data_quality_report.md.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the petrol demand -> price forecasting pipeline.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--prepare-only", action="store_true", help="Run data preparation/QC only")
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--no-lstm", action="store_true", help="Exclude the (slow) LSTM for quick runs")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    t0 = time.time()
    say = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    source_path = Path(config["raw_data_path"])
    prepared_path = Path(config["data_path"])
    output_root = Path(config.get("output_dir", "artifacts"))
    update_paths = configured_update_paths(config)
    for candidate in [source_path, *update_paths]:
        if not candidate.is_file():
            raise FileNotFoundError(f"Required configured input does not exist: {candidate}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = output_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = run_dir / "run_manifest.json"
    from importlib.metadata import version
    manifest = {
        "run_id": run_id, "status": "RUNNING", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path.resolve()), "config_sha256": sha256_file(config_path), "config": config,
        "source_data": {"path": str(source_path.resolve()), "sha256": sha256_file(source_path)},
        "update_files": [{"path": str(p.resolve()), "sha256": sha256_file(p)} for p in update_paths],
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                        "statsmodels": version("statsmodels"), "xgboost": version("xgboost")},
        "stages": {},
    }
    write_json_atomic(manifest_path, manifest)

    try:
        say("preparing data")
        prepare_dataset(source_path, prepared_path, output_root / "preprocessing", update_path=update_paths)
        df = load_monthly_master(prepared_path)
        n = len(df)
        months = pd.DatetimeIndex(df["month"])
        manifest["prepared_data"] = {"path": str(prepared_path.resolve()), "sha256": sha256_file(prepared_path),
                                     "rows": n, "first_month": f"{months[0]:%Y-%m}", "last_month": f"{months[-1]:%Y-%m}"}
        if args.prepare_only:
            manifest["stages"] = {"all": {"status": "NOT_RUN_PREPARE_ONLY"}}
            manifest["status"] = "COMPLETED"
            write_json_atomic(manifest_path, manifest)
            say("prepare-only: done")
            return

        horizons = tuple(config["horizons"])
        test_months = int(config["test_months"])
        lag = int(config["target_release_lag_months"])
        price_lag = int(config["retail_price_target_release_lag_months"])
        for name, target, kwargs in (
            ("demand", df["demand_tmt"], {"min_train_rows": config["initial_train_months"], "target_release_lag_months": lag}),
            ("price", df["retail_price_inr_litre"], {"min_train_rows": config["stage2_min_train_rows"],
                                                     "target_release_lag_months": price_lag, "require_origin_target": True})):
            readiness = assess_backtest_readiness(target, horizons=horizons, test_months=test_months, **kwargs)
            manifest["stages"][f"{name}_readiness"] = readiness
            if not readiness["ready"]:
                raise ValueError(f"{name} target history is not sufficient for the configured backtest: {readiness}")

        test_start = n - test_months
        dev_start = int(months.searchsorted(pd.Timestamp(config.get("development_start_month", "2018-01-01"))))
        windows = {"development": (dev_start, test_start), "test": (test_start, n)}
        refit = config.get("refit_every_months", {"development": 3, "test": 1})
        fc_kwargs = {"horizons": horizons, "release_lags_months": config.get("release_lags_months"),
                     "target_release_lag_months": lag, "initial_train_months": int(config["initial_train_months"]),
                     "seed": int(config.get("random_seed", 42)), "lstm_seeds": int(config.get("lstm_seeds", 3))}
        demand_models = [m for m in DEMAND_MODELS if not (args.no_lstm and m == "lstm")]

        # ---------------- Stage 1 ------------------------------------------
        fc = DemandForecaster(df, **fc_kwargs)
        say("tuning Stage-1 hyperparameters (forward-chaining, pre-test data only)")
        hyper_rows = []
        for model in SPEC_A:
            if model not in demand_models:
                continue
            for h in horizons:
                params = fc.tune(model, h, last_target_pos=test_start - 1)
                hyper_rows.append({"stage": "demand", "model": model, "horizon": h, "selected_params": json.dumps(params),
                                   "grid": json.dumps(HYPERPARAMETER_GRIDS[model])})
        say("Stage 1 rolling-origin evaluation")
        dfc = evaluate_demand(fc, windows, demand_models, refit_every=refit, progress=say)
        # Demand: every model is scored on exactly the same months (strict intersection).
        dfc_common = common_target_set(dfc, demand_models, min_coverage=0.0)
        covid = (pd.to_datetime(dfc_common["target_month"]) >= COVID_START) & (pd.to_datetime(dfc_common["target_month"]) <= COVID_END)
        ex_covid = dfc_common[(dfc_common["window"] == "development") & ~covid].assign(window="development_ex_covid")
        dmet = summarise(pd.concat([dfc_common, ex_covid]), fc.demand, lag, "seasonal_naive")
        dmet["family"] = dmet["model"].map(MODEL_FAMILY)
        dmet["uses_future_information"] = dmet["model"].isin(ORACLE_MODELS)
        dsel = select_models(dmet, "development", excluded=ORACLE_MODELS)
        demand_selected = dict(zip(dsel["horizon"], dsel["selected_model"]))
        say(f"selected demand models: {demand_selected}")
        dm_pairs = [(m, b) for m in demand_models for b in ("seasonal_naive", "sarima") if m != b]
        dm_pairs += [("hybrid_forecast_fleet", m) for m in SPEC_A if m in demand_models]
        dm_pairs += [("arimax_forecast_drivers", "arimax_oracle_drivers"), ("hybrid_forecast_fleet", "hybrid_oracle_fleet")]
        ddm = dm_table(dfc_common, dm_pairs)
        manifest["stages"]["demand"] = {"status": "SUCCEEDED", "forecast_rows": len(dfc), "selected": demand_selected}

        # ---------------- Stage 2 ------------------------------------------
        say("building out-of-fold demand forecasts for Stage 2")
        stage2_model = config.get("stage2_demand_model", "selected")
        demand_input = {h: (demand_selected[h] if stage2_model == "selected" else stage2_model) for h in horizons}
        oof = {h: demand_oof_series(fc, demand_input[h], h, refit_every=refit.get("development", 3)) for h in horizons}
        price_kwargs = {"horizons": horizons, "release_lags_months": config.get("release_lags_months"),
                        "price_release_lag_months": price_lag, "demand_release_lag_months": lag,
                        "min_train_rows": int(config["stage2_min_train_rows"])}
        pf = PriceForecaster(df, demand_forecasts=oof, **price_kwargs)
        for h in horizons:
            alpha = pf.tune_alpha(h, last_target_pos=test_start - 1)
            hyper_rows.append({"stage": "price", "model": "B2/B4 ridge alpha", "horizon": h,
                               "selected_params": json.dumps({"alpha": alpha}), "grid": "[3, 30, 300, 3000]"})
        say("Stage 2 rolling-origin evaluation")
        pfc = evaluate_price(pf, windows, PRICE_MODELS, progress=say)
        pfc_common = common_target_set(pfc, list(PRICE_MODELS))
        pmet = summarise(pfc_common, pf.price, price_lag, "seasonal_naive")
        pmet_changed = summarise(pfc_common, pf.price, price_lag, "seasonal_naive", extra_groups=("price_changed",))
        psel = select_models(pmet, "development", excluded=PRICE_NON_SELECTABLE)
        price_selected = dict(zip(psel["horizon"], psel["selected_model"]))
        say(f"selected price models: {price_selected}")
        # DM tests are pairwise: each pair is compared on the months both models forecast.
        pdm = dm_table(pfc, [("B4_market_plus_demand", "B2_market_ridge")]
                       + [(m, "B0_no_change") for m in PRICE_MODELS if m != "B0_no_change"])
        manifest["stages"]["price"] = {"status": "SUCCEEDED", "forecast_rows": len(pfc), "selected": price_selected,
                                       "stage2_demand_input": demand_input}

        # ---------------- Diagnostics -------------------------------------
        say("diagnostics")
        stationarity = stationarity_tests({"demand_tmt": fc.demand.dropna(), "retail_price_inr_litre": pf.price.dropna()})
        residuals = pd.concat([residual_diagnostics(dfc_common[dfc_common.window == "test"]).assign(stage="demand"),
                               residual_diagnostics(pfc_common[pfc_common.window == "test"]).assign(stage="price")])
        drivers = ["retail_price_inr_litre", "iip_index", "gdp_real", "crude_usd_bbl", "usd_inr", "petrol_fleet_vehicles",
                   "vehicle_registrations", "ev_share", "rainfall_mm", "temperature_c", "central_excise_inr_litre",
                   "delhi_vat_rate_pct"]
        corr, xcorr = correlation_analysis(df, "demand_tmt", drivers)
        importance = permutation_importance_table(fc, ("random_forest", "xgboost"), horizons, test_start)
        elasticities = intensity_elasticities(fc, h=1, last_target_pos=test_start - 1)
        hypotheses = hypothesis_summary(dmet, pmet, ddm, pdm, pfc)

        sensitivity = pd.DataFrame()
        if not args.skip_sensitivity:
            sensitivity = run_sensitivity(df, {**fc_kwargs, "tuned_params": dict(fc.tuned_params)}, windows["test"],
                                          {**price_kwargs, "alpha": dict(pf.alpha)}, oof, progress=say)

        # Save the evaluation results before forecasting, so a late failure keeps them.
        selection = pd.concat([dsel.assign(stage="demand"), psel.assign(stage="price")])
        outputs = {
            "demand_forecasts.csv": dfc, "demand_metrics.csv": dmet, "demand_dm_tests.csv": ddm,
            "price_forecasts.csv": pfc, "price_metrics.csv": pmet, "price_metrics_by_change_month.csv": pmet_changed,
            "price_dm_tests.csv": pdm, "model_selection.csv": selection, "hyperparameters.csv": pd.DataFrame(hyper_rows),
            "hypotheses.csv": hypotheses, "stationarity_tests.csv": stationarity, "residual_diagnostics.csv": residuals,
            "correlation_matrix.csv": corr.reset_index(names="series"), "lagged_cross_correlation.csv": xcorr,
            "permutation_importance.csv": importance, "hybrid_intensity_elasticities.csv": elasticities,
            "sensitivity_analysis.csv": sensitivity,
        }
        for name, frame in outputs.items():
            frame.to_csv(run_dir / name, index=False)

        # ---------------- Future forecasts --------------------------------
        say("future forecasts")
        future, ffc, fpf = future_forecasts({**fc_kwargs, "tuned_params": dict(fc.tuned_params)}, df, horizons,
                                            demand_selected, price_selected, dfc, pfc,
                                            {**price_kwargs, "alpha": dict(pf.alpha)}, oof)
        last_price = int(np.flatnonzero(fpf.months == pd.Timestamp(future[future.stage == "price"].origin_month.iloc[0]))[0])
        d_origin = int(np.flatnonzero(ffc.months == pd.Timestamp(future[future.stage == "demand"].origin_month.iloc[0]))[0])
        scenarios = pd.concat([demand_scenarios(ffc, d_origin, horizons), price_scenarios(fpf, last_price, horizons)])
        future.to_csv(run_dir / "future_forecasts.csv", index=False)
        scenarios.to_csv(run_dir / "scenario_forecasts.csv", index=False)
        write_summary(run_dir / "results_summary.md", {
            "run_id": run_id, "first": f"{months[0]:%Y-%m}", "last": f"{months[-1]:%Y-%m}", "rows": n,
            "test_start": f"{months[test_start]:%Y-%m}", "dev_start": f"{months[dev_start]:%Y-%m}",
            "dev_end": f"{months[test_start - 1]:%Y-%m}", "synthetic": bool(config.get("use_synthetic_drivers", True)),
            "selection": selection, "demand_metrics": dmet, "price_metrics": pmet, "hypotheses": hypotheses,
            "future": future})

        if not args.skip_figures:
            say("figures")
            fig_dir = run_dir / "figures"
            figures.fig_history(df, "demand_tmt", "All-India petrol (motor spirit) consumption", "thousand tonnes / month", fig_dir / "fig03_demand_history.png")
            figures.fig_history(df, "retail_price_inr_litre", "Delhi petrol retail price (monthly mean)", "INR per litre", fig_dir / "fig04_price_history.png")
            figures.fig_correlation(corr, fig_dir / "fig05_correlation_heatmap.png")
            figures.fig_importance(importance, "random_forest", fig_dir / "fig06_feature_importance.png")
            main_demand = pd.Series(list(demand_selected.values())).mode().iloc[0]
            top_demand = list(dict.fromkeys([main_demand, "mlr_ridge", "hybrid_forecast_fleet"]))
            d_int = {(main_demand, h): empirical_interval(dfc[dfc.window == "development"], main_demand, h)[:2] for h in horizons}
            figures.fig_actual_vs_predicted(dfc, fc.demand.dropna(), top_demand, "Actual vs predicted demand (test window)",
                                            "thousand tonnes", fig_dir / "fig07_actual_vs_predicted_demand.png", d_int)
            main_price = pd.Series(list(price_selected.values())).mode().iloc[0]
            top_price = list(dict.fromkeys([main_price, "B2_market_ridge", "B4_market_plus_demand"]))
            p_int = {(main_price, h): empirical_interval(pfc[pfc.window == "development"], main_price, h)[:2] for h in horizons}
            figures.fig_actual_vs_predicted(pfc, pf.price.dropna(), top_price, "Actual vs predicted Delhi petrol price (test window)",
                                            "INR per litre", fig_dir / "fig08_actual_vs_predicted_price.png", p_int)
            figures.fig_model_comparison(dmet, demand_selected, set(BENCHMARKS) | set(TIME_SERIES),
                                         "Demand models by horizon, test window", fig_dir / "fig09_model_comparison_demand.png")
            figures.fig_model_comparison(pmet, price_selected, {"B0_no_change", "seasonal_naive", "B1_arima"},
                                         "Price models by horizon, test window", fig_dir / "fig09b_model_comparison_price.png")
            figures.fig_residual_acf(dfc_common, demand_selected, "Residual autocorrelation, selected demand models",
                                     fig_dir / "fig10_residual_acf_demand.png")

        manifest["status"] = "COMPLETED"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["runtime_seconds"] = round(time.time() - t0, 1)
        manifest["run_outputs"] = {p.name: sha256_file(p) for p in sorted(run_dir.glob("*.csv"))}
        write_json_atomic(manifest_path, manifest)

        print("\nSelected models:\n" + selection.to_string(index=False))
        print("\nHypotheses (test window):\n" + hypotheses[["hypothesis", "horizon", "model", "supported"]].to_string(index=False))
        print("\nFuture forecasts:\n" + future[["stage", "horizon", "target_month", "model", "forecast", "lower_80", "upper_80"]].round(2).to_string(index=False))
        print(f"\nRun artifacts: {run_dir.resolve()}\nSummary: {(run_dir / 'results_summary.md').resolve()}")
    except Exception as exc:
        manifest["status"] = "FAILED"
        manifest["failed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        write_json_atomic(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
