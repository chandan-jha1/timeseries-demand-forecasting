"""Classical ML forecasting models, detrended residual booster, and quantile intervals."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class DetrendedGBR(BaseEstimator, RegressorMixin):
    """Linear-trend + Gradient Boosting residual model so trees extrapolate trends cleanly."""

    def __init__(
        self,
        trend_col_idx: int = 14,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = 3,
        loss: str = "squared_error",
        alpha: float = 0.9,
        random_state: int = 42,
    ) -> None:
        self.trend_col_idx = trend_col_idx
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.loss = loss
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DetrendedGBR":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        self.trend_model_ = Ridge(alpha=1.0).fit(X_arr[:, [self.trend_col_idx]], y_arr)
        residuals = y_arr - self.trend_model_.predict(X_arr[:, [self.trend_col_idx]])
        self.resid_model_ = GradientBoostingRegressor(
            loss=self.loss,
            alpha=self.alpha,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=0.85,
            random_state=self.random_state,
        ).fit(X_arr, residuals)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        trend_pred = self.trend_model_.predict(X_arr[:, [self.trend_col_idx]])
        return trend_pred + self.resid_model_.predict(X_arr)


def build_model_registry(trend_col_idx: int = 14, random_state: int = 42) -> dict[str, object]:
    """Return classical ML regressors benchmarked against Seasonal Naive."""
    return {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=5.0))]),
        "DetrendedGBR": DetrendedGBR(trend_col_idx=trend_col_idx, random_state=random_state),
        "RandomForest": RandomForestRegressor(
            n_estimators=220, max_depth=8, min_samples_leaf=2, random_state=random_state, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=220, learning_rate=0.05, max_depth=3, subsample=0.85, random_state=random_state
        ),
    }


def fit_quantile_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    trend_col_idx: int = 14,
    quantiles: tuple[float, float, float] = (0.10, 0.50, 0.90),
    random_state: int = 42,
) -> dict[float, DetrendedGBR]:
    """Fit detrended Gradient Boosting quantile regressors for P10/P50/P90 intervals."""
    models: dict[float, DetrendedGBR] = {}
    for q in quantiles:
        reg = DetrendedGBR(
            trend_col_idx=trend_col_idx,
            loss="quantile",
            alpha=q,
            n_estimators=180,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
        )
        reg.fit(X_train, y_train)
        models[q] = reg
    return models
