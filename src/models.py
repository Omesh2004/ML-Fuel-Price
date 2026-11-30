from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor


def _imputer() -> SimpleImputer:
    # Imputation is fitted within each rolling training fold, never on the full
    # historical dataset. Indicators allow models to learn that a source began
    # later or was unavailable at a particular period.
    return SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)


def make_models(seed: int = 42) -> dict:
    """Small-sample-friendly model set for the first demand-model iteration."""
    return {
        "ridge": Pipeline([
            ("imputer", _imputer()),
            ("scaler", RobustScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "random_forest": Pipeline([
            ("imputer", _imputer()),
            ("model", RandomForestRegressor(
                n_estimators=250, max_depth=4, min_samples_leaf=3,
                max_features=0.8, random_state=seed, n_jobs=1,
            )),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("imputer", _imputer()),
            ("model", HistGradientBoostingRegressor(
                max_iter=100, learning_rate=0.04, max_leaf_nodes=7,
                l2_regularization=2.0, early_stopping=False, random_state=seed,
            )),
        ]),
    }
