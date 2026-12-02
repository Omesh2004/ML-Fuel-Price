"""Error metrics (report Section 6.11), Diebold-Mariano tests and summaries."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def metric_row(y_true, y_pred, mase_scale: float) -> dict:
    yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[ok], yp[ok]
    keys = ("mae", "mse", "rmse", "mape_pct", "mase", "r2", "bias_pct")
    if len(yt) == 0:
        return {"n": 0, **{k: np.nan for k in keys}}
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    nz = np.abs(yt) > 1e-12
    sst = float(np.sum((yt - yt.mean()) ** 2))
    return {
        "n": int(len(yt)), "mae": mae, "mse": rmse ** 2, "rmse": rmse,
        "mape_pct": float(np.mean(np.abs(err[nz]) / np.abs(yt[nz])) * 100) if nz.any() else np.nan,
        "mase": mae / mase_scale if np.isfinite(mase_scale) and mase_scale > 0 else np.nan,
        "r2": 1 - float(np.sum(err ** 2)) / sst if len(yt) >= 2 and sst > 0 else np.nan,
        "bias_pct": float(err.sum() / np.abs(yt).sum() * 100),
    }


def seasonal_mase_scale(series: pd.Series, cutoff: pd.Timestamp, m: int = 12) -> float:
    """Mean |y_t - y_{t-m}| over history released by the first forecast origin (eq. 13)."""
    hist = series.loc[series.index <= cutoff]
    return float((hist - hist.shift(m)).abs().dropna().mean())


def common_target_set(forecasts: pd.DataFrame, models: list[str] | None = None,
                      min_coverage: float = 0.8) -> pd.DataFrame:
    """Per (window, horizon), score every model on the same target months.

    Models covering at least ``min_coverage`` of the group's target months
    define the common set.  A model with lower coverage there (e.g. B4 when its
    out-of-fold demand input only starts late in the development window) is
    dropped from that group instead of shrinking everyone's sample; it is
    still scored in groups where it has full coverage (such as the test window).
    """
    if forecasts.empty:
        return forecasts
    models = models or sorted(forecasts["model"].unique())
    part = forecasts[forecasts["model"].isin(models) & forecasts["prediction"].notna()]
    kept = []
    for _, group in part.groupby(["window", "horizon"]):
        months = group["target_month"].nunique()
        coverage = group.groupby("model")["target_month"].nunique() / months
        required = coverage[coverage >= min_coverage].index
        group = group[group["model"].isin(required)]
        counts = group.groupby("target_month")["model"].nunique()
        kept.append(group[group["target_month"].isin(counts[counts == len(required)].index)])
    return pd.concat(kept, ignore_index=True) if kept else part.iloc[:0]


def summarise(forecasts: pd.DataFrame, series: pd.Series, release_lag: int,
              reference_model: str = "seasonal_naive", extra_groups: tuple[str, ...] = ()) -> pd.DataFrame:
    """Metrics per window/horizon/model plus skill = 1 - RMSE/RMSE_reference."""
    rows = []
    groups = ["window", "horizon", *extra_groups, "model"]
    for keys, part in forecasts.groupby(groups, dropna=False):
        cutoff = pd.to_datetime(part["origin_month"]).min() - pd.DateOffset(months=release_lag)
        row = dict(zip(groups, keys))
        row.update(metric_row(part["actual"], part["prediction"], seasonal_mase_scale(series, cutoff)))
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    ref = out[out["model"] == reference_model].set_index(["window", "horizon", *extra_groups])["rmse"]
    key = list(zip(*[out[c] for c in ["window", "horizon", *extra_groups]]))
    ref_rmse = [ref.get(k if len(k) > 1 else k[0], np.nan) for k in key]
    out[f"skill_vs_{reference_model}"] = 1 - out["rmse"] / np.asarray(ref_rmse, float)
    return out.sort_values([*["window", "horizon", *extra_groups], "mae"]).reset_index(drop=True)


def diebold_mariano(e1, e2, horizon: int, loss: str = "squared") -> dict:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    H0: equal expected loss.  Negative statistic => model 1 has lower loss.
    """
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    ok = np.isfinite(e1) & np.isfinite(e2)
    e1, e2 = e1[ok], e2[ok]
    n = len(e1)
    if n < 5:
        return {"n": n, "dm_stat": np.nan, "p_value": np.nan}
    d = (e1 ** 2 - e2 ** 2) if loss == "squared" else (np.abs(e1) - np.abs(e2))
    dbar = d.mean()
    h = max(1, int(horizon))
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        # Overlapping forecasts can give a non-positive long-run variance; fall back to lag 0.
        var = gamma[0] / n
    if var <= 0:
        return {"n": n, "dm_stat": 0.0 if abs(dbar) < 1e-15 else np.nan, "p_value": 1.0 if abs(dbar) < 1e-15 else np.nan}
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = float(dbar / np.sqrt(var) * correction)
    return {"n": n, "dm_stat": stat, "p_value": float(2 * stats.t.sf(abs(stat), df=n - 1))}


def dm_table(forecasts: pd.DataFrame, pairs: list[tuple[str, str]], loss: str = "squared") -> pd.DataFrame:
    rows = []
    for (window, horizon), part in forecasts.groupby(["window", "horizon"]):
        wide = part.pivot_table(index="target_month", columns="model", values="prediction")
        actual = part.groupby("target_month")["actual"].first()
        for a, b in pairs:
            if a not in wide or b not in wide:
                continue
            both = wide[[a, b]].dropna()
            res = diebold_mariano(both[a] - actual.loc[both.index], both[b] - actual.loc[both.index], horizon, loss)
            rows.append({"window": window, "horizon": horizon, "model_1": a, "model_2": b, "loss": loss, **res,
                         "better_model": a if res["dm_stat"] < 0 else (b if res["dm_stat"] > 0 else "tie"),
                         "significant_5pct": bool(np.isfinite(res["p_value"]) and res["p_value"] < 0.05)})
    return pd.DataFrame(rows)


def select_models(metrics: pd.DataFrame, window: str = "development", excluded: set[str] | None = None) -> pd.DataFrame:
    """Lowest-MAE model per horizon on the development window (never the test window)."""
    excluded = excluded or set()
    part = metrics[(metrics["window"] == window) & ~metrics["model"].isin(excluded) & (metrics["n"] > 0)]
    idx = part.groupby("horizon")["mae"].idxmin()
    return part.loc[idx, ["horizon", "model", "n", "mae", "mape_pct"]].rename(
        columns={"model": "selected_model", "n": "selection_n", "mae": "selection_mae",
                 "mape_pct": "selection_mape_pct"}).reset_index(drop=True)


def assess_backtest_readiness(target, horizons=(1, 3, 6, 12), test_months=24, min_train_rows=84,
                              target_release_lag_months=0, require_origin_target=False) -> dict:
    """Check every horizon has enough chronological history and a complete holdout."""
    if test_months < 1 or min_train_rows < 1:
        raise ValueError("test_months and min_train_rows must be positive")
    if target_release_lag_months < 0:
        raise ValueError("target_release_lag_months cannot be negative")
    y = pd.to_numeric(pd.Series(target), errors="coerce").reset_index(drop=True)
    n = len(y)
    test_start = max(0, n - test_months)
    test_observed = int(y.iloc[test_start:].notna().sum())
    train_counts, origin_counts = {}, {}
    for h in horizons:
        if type(h) is not int or h < 1:
            raise ValueError("All horizons must be positive integers")
        last_target = test_start - h - target_release_lag_months
        last_feature = last_target - h
        if last_feature < 0:
            train_counts[h] = 0
        elif require_origin_target:
            pairs = y.notna() & y.shift(-h).notna()
            train_counts[h] = int(pairs.iloc[:last_feature + 1].sum())
        else:
            train_counts[h] = int(y.iloc[h:last_target + 1].notna().sum()) if last_target >= h else 0
        if require_origin_target:
            a = max(0, test_start - h)
            origin_counts[h] = int(y.iloc[a:max(a, n - h)].notna().sum())
    enough = all(v >= min_train_rows for v in train_counts.values())
    complete = n >= test_months and test_observed == test_months
    if require_origin_target:
        complete = complete and all(v == test_months for v in origin_counts.values())
    return {"ready": bool(enough and complete), "test_start_position": test_start,
            "test_months_expected": int(test_months), "test_months_observed": test_observed,
            "train_rows_by_horizon": train_counts, "test_origin_observed_by_horizon": origin_counts,
            "min_train_rows": int(min_train_rows), "complete_holdout": bool(complete),
            "enough_history": bool(enough)}
