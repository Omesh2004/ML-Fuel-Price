"""Statistical diagnostics promised in report Sections 6.5 and 7.2."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def stationarity_tests(series: dict[str, pd.Series]) -> pd.DataFrame:
    """ADF (H0: unit root) and KPSS (H0: stationary) on levels and differences."""
    from statsmodels.tsa.stattools import adfuller, kpss
    rows = []
    for name, s in series.items():
        s = pd.to_numeric(s, errors="coerce").dropna()
        for label, x in (("log level", np.log(s)), ("first difference of log", np.log(s).diff()),
                         ("seasonal (12) difference of log", np.log(s).diff(12))):
            x = x.dropna()
            if len(x) < 30:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adf = adfuller(x, autolag="AIC")
                kp = kpss(x, regression="c", nlags="auto")
            rows.append({"series": name, "transform": label, "n": len(x),
                         "adf_stat": adf[0], "adf_p_value": adf[1], "kpss_stat": kp[0], "kpss_p_value": kp[1],
                         "conclusion": ("stationary" if adf[1] < 0.05 and kp[1] > 0.05 else
                                        "non-stationary" if adf[1] >= 0.05 and kp[1] <= 0.05 else "inconclusive")})
    return pd.DataFrame(rows)


def residual_diagnostics(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Ljung-Box, Jarque-Bera and ARCH-LM on test-window forecast errors.

    h-step errors from consecutive origins overlap, so autocorrelation up to
    lag h-1 is expected even for an optimal forecast.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    from scipy import stats
    rows = []
    for (window, h, model), part in forecasts.groupby(["window", "horizon", "model"]):
        e = (part.sort_values("target_month")["actual"] - part.sort_values("target_month")["prediction"]).to_numpy(float)
        if len(e) < 12:
            continue
        lags = min(6, len(e) // 3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lb = acorr_ljungbox(e, lags=[lags], return_df=True)
            jb = stats.jarque_bera(e)
            try:
                arch_p = het_arch(e, nlags=min(3, len(e) // 5))[1]
            except (ValueError, np.linalg.LinAlgError):
                arch_p = np.nan
        rows.append({"window": window, "horizon": h, "model": model, "n": len(e),
                     "mean_error": float(e.mean()), "ljung_box_lag": lags,
                     "ljung_box_p": float(lb["lb_pvalue"].iloc[0]), "jarque_bera_p": float(jb.pvalue),
                     "arch_lm_p": float(arch_p)})
    return pd.DataFrame(rows)


def correlation_analysis(df: pd.DataFrame, target: str, drivers: list[str], max_lag: int = 6
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlations on 12-month log differences (removes shared trend and seasonality).

    Returns (contemporaneous correlation matrix, lagged cross-correlation table:
    corr(dlog12 driver at t-lag, dlog12 target at t)).
    """
    cols = [target, *[d for d in drivers if d in df and pd.to_numeric(df[d], errors="coerce").notna().sum() > 36]]
    frame = pd.DataFrame(index=pd.DatetimeIndex(pd.to_datetime(df["month"])))
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
        frame[c] = np.log(np.where(s > 0, s, np.nan)) if np.nanmin(s) > 0 else s
        frame[c] = frame[c].diff(12)
    corr = frame.corr()
    rows = []
    for d in cols[1:]:
        for lag in range(0, max_lag + 1):
            pair = pd.concat([frame[d].shift(lag), frame[target]], axis=1).dropna()
            rows.append({"driver": d, "lag_months": lag, "n": len(pair),
                         "correlation": float(pair.corr().iloc[0, 1]) if len(pair) > 10 else np.nan})
    return corr, pd.DataFrame(rows)


def permutation_importance_table(fc, models: tuple[str, ...], horizons, test_start: int,
                                 n_repeats: int = 10) -> pd.DataFrame:
    """Permutation importance on held-out (test-period) rows for tree models.

    Each model is fitted on rows released before the test period; features are
    permuted on test-period origins, and the loss is MAE of log growth.
    """
    from sklearn.inspection import permutation_importance
    from .models import make_model
    rows = []
    for h in horizons:
        X, y = fc.supervised(h)
        train = fc.train_positions(h, test_start - h)
        test = np.array([o for o in range(test_start - h, len(X)) if np.isfinite(y.iloc[o])])
        if len(train) < fc.initial_train_months or len(test) < 6:
            continue
        for model in models:
            est = make_model(model, fc.tuned_params.get((model, h)), fc.seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(X.iloc[train], y.iloc[train])
                result = permutation_importance(est, X.iloc[test], y.iloc[test], scoring="neg_mean_absolute_error",
                                                n_repeats=n_repeats, random_state=fc.seed)
            for name, mean, std in zip(X.columns, result.importances_mean, result.importances_std):
                rows.append({"horizon": h, "model": model, "feature": name,
                             "importance_mean": float(mean), "importance_std": float(std)})
    out = pd.DataFrame(rows)
    return out.sort_values(["horizon", "model", "importance_mean"], ascending=[True, True, False]) if not out.empty else out
