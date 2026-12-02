"""Report figures 3-10 (report Section 7.4) as static PNGs.

Palette: categorical slots in fixed order, a single-hue sequential ramp and a
blue<->red diverging pair with a gray midpoint.  One y-axis per panel; many
models are shown as small multiples rather than a crowded legend.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#9c9c9c"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f39a9a", "#c42f30"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titlecolor": INK, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def fig_history(df: pd.DataFrame, column: str, title: str, ylabel: str, path: Path) -> Path:
    months = pd.to_datetime(df["month"])
    y = pd.to_numeric(df[column], errors="coerce")
    fig, ax = plt.subplots(figsize=(7.5, 3))
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-31"), color="#efefef", lw=0)
    ax.axvline(pd.Timestamp("2017-06-16"), color=AXIS, lw=1, ls="--")
    ax.plot(months, y, color=SERIES[0], lw=2)
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    trans = ax.get_xaxis_transform()  # x in data, y in axes fraction
    ax.text(pd.Timestamp("2020-04-01"), 0.97, "COVID-19", transform=trans, va="top", color=INK2, fontsize=8)
    ax.text(pd.Timestamp("2017-07-01"), 0.03, " daily pricing from 16 Jun 2017", transform=trans, color=INK2, fontsize=7, va="bottom")
    return _save(fig, path)


def fig_correlation(corr: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.to_numpy(), cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.7, label="correlation of 12-month log changes")
    ax.set_title("Correlation of year-on-year log changes", loc="left")
    return _save(fig, path)


def fig_importance(imp: pd.DataFrame, model: str, path: Path, top: int = 12) -> Path | None:
    part = imp[imp["model"] == model]
    if part.empty:
        return None
    horizons = sorted(part["horizon"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(3.2 * len(horizons), 4), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, horizons):
        d = part[part["horizon"] == h].nlargest(top, "importance_mean").iloc[::-1]
        ax.barh(d["feature"], d["importance_mean"], xerr=d["importance_std"], color=SERIES[0],
                height=0.6, error_kw={"ecolor": INK2, "lw": 0.8})
        ax.set_title(f"h = {h}", loc="left")
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlabel("MAE increase when permuted (log growth)")
    fig.suptitle(f"Permutation importance on held-out test origins - {model}", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    return _save(fig, path)


def fig_actual_vs_predicted(forecasts: pd.DataFrame, history: pd.Series, models: list[str],
                            title: str, ylabel: str, path: Path, intervals: dict | None = None) -> Path:
    horizons = sorted(forecasts["horizon"].unique())
    fig, axes = plt.subplots(len(horizons), 1, figsize=(7.5, 2.2 * len(horizons)), sharex=True)
    axes = np.atleast_1d(axes)
    test = forecasts[forecasts["window"] == "test"]
    start = pd.to_datetime(test["target_month"]).min() - pd.DateOffset(months=18)
    for ax, h in zip(axes, horizons):
        hist = history.loc[history.index >= start]
        ax.plot(hist.index, hist.to_numpy(), color=INK, lw=2, label="actual")
        for i, model in enumerate(models):
            d = test[(test["horizon"] == h) & (test["model"] == model)].sort_values("target_month")
            if d.empty:
                continue
            x = pd.to_datetime(d["target_month"])
            if i == 0 and intervals and (model, h) in intervals:
                lo, hi = intervals[(model, h)]
                if np.isfinite(lo):
                    ax.fill_between(x, d["prediction"] * np.exp(lo), d["prediction"] * np.exp(hi),
                                    color=SERIES[0], alpha=0.15, lw=0, label="80% interval")
            ax.plot(x, d["prediction"], color=SERIES[i], lw=2, marker="o", ms=3, label=model)
        ax.set_title(f"h = {h} months", loc="left")
        ax.set_ylabel(ylabel)
    axes[0].legend(ncol=min(4, len(models) + 2), loc="lower left", bbox_to_anchor=(0, 1.15))
    fig.suptitle(title, x=0.01, ha="left", color=INK, y=1.02)
    fig.tight_layout()
    return _save(fig, path)


def fig_model_comparison(metrics: pd.DataFrame, selected: dict[int, str], benchmarks: set[str],
                         title: str, path: Path, metric: str = "mase") -> Path:
    test = metrics[metrics["window"] == "test"]
    horizons = sorted(test["horizon"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(3.3 * len(horizons), 0.28 * test["model"].nunique() + 1.5), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, horizons):
        d = test[test["horizon"] == h].sort_values(metric, ascending=False)
        colors = [SERIES[1] if m == selected.get(h) else (NEUTRAL if m in benchmarks else SERIES[0]) for m in d["model"]]
        ax.barh(d["model"], d[metric], color=colors, height=0.6)
        if metric == "mase":
            ax.axvline(1.0, color=INK2, lw=1, ls="--")
        ax.set_title(f"h = {h}", loc="left")
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(metric.upper())
    fig.suptitle(title + "  (orange = selected on development window; gray = benchmark)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    return _save(fig, path)


def fig_residual_acf(forecasts: pd.DataFrame, selected: dict[int, str], title: str, path: Path, max_lag: int = 12) -> Path:
    from statsmodels.tsa.stattools import acf
    test = forecasts[forecasts["window"] == "test"]
    horizons = sorted(selected)
    fig, axes = plt.subplots(1, len(horizons), figsize=(3.2 * len(horizons), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, horizons):
        d = test[(test["horizon"] == h) & (test["model"] == selected[h])].sort_values("target_month")
        e = (d["actual"] - d["prediction"]).to_numpy(float)
        if len(e) < 8:
            continue
        lags = min(max_lag, len(e) - 2)
        r = acf(e, nlags=lags, fft=False)
        band = 1.96 / np.sqrt(len(e))
        ax.axhspan(-band, band, color="#efefef", lw=0)
        ax.vlines(range(lags + 1), 0, r, color=SERIES[0], lw=2)
        ax.plot(range(lags + 1), r, "o", color=SERIES[0], ms=4)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_title(f"h = {h}: {selected[h]}", loc="left", fontsize=8)
        ax.set_xlabel("lag (months)")
    axes[0].set_ylabel("autocorrelation of errors")
    fig.suptitle(title + "  (shaded: approx. 95% band)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    return _save(fig, path)
