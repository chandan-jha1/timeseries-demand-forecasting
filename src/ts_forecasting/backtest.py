"""Expanding-window time-series cross-validation backtester (zero random shuffling)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .features import FEATURE_COLUMNS
from .metrics import compute_metrics
from .models import build_model_registry


@dataclass(frozen=True)
class BacktestSummary:
    model_name: str
    fold_rmse: list[float]
    metrics: dict[str, float]


def expanding_window_backtest(
    feat_df: pd.DataFrame,
    n_splits: int = 5,
    test_size: int = 12,
    random_state: int = 42,
) -> list[BacktestSummary]:
    """Evaluate Seasonal Naive and classical ML models on expanding chronological folds."""
    X = feat_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = feat_df["demand"].to_numpy(dtype=float)
    lag_52 = feat_df["lag_52"].to_numpy(dtype=float)

    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
    oof_preds: dict[str, list[float]] = {"SeasonalNaive": []}
    fold_rmses: dict[str, list[float]] = {"SeasonalNaive": []}
    oof_true: list[float] = []

    for name in build_model_registry(random_state=random_state):
        oof_preds[name] = []
        fold_rmses[name] = []

    for train_idx, test_idx in splitter.split(X):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        oof_true.extend(y_te.tolist())

        # Baseline: same week last year (lag_52)
        naive_pred = lag_52[test_idx]
        oof_preds["SeasonalNaive"].extend(naive_pred.tolist())
        fold_rmses["SeasonalNaive"].append(compute_metrics(y_te, naive_pred)["rmse"])

        # Classical ML models re-trained strictly on past training fold
        for name, model in build_model_registry(random_state=random_state).items():
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            oof_preds[name].extend(preds.tolist())
            fold_rmses[name].append(compute_metrics(y_te, preds)["rmse"])

    y_all = np.asarray(oof_true, dtype=float)
    summaries = [
        BacktestSummary(
            model_name=name,
            fold_rmse=fold_rmses[name],
            metrics=compute_metrics(y_all, np.asarray(preds, dtype=float)),
        )
        for name, preds in oof_preds.items()
    ]
    summaries.sort(key=lambda s: s.metrics["rmse"])
    return summaries
