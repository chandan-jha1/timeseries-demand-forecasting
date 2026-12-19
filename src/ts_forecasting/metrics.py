"""Time-series forecasting accuracy and prediction-interval coverage metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    denom = np.where(np.abs(yt) > 1e-9, np.abs(yt), 1.0)
    mape = float(np.mean(np.abs((yt - yp) / denom)) * 100.0)
    wmape = float(np.sum(np.abs(yt - yp)) / max(np.sum(np.abs(yt)), 1e-9) * 100.0)
    smape = float(np.mean(2.0 * np.abs(yp - yt) / (np.abs(yt) + np.abs(yp) + 1e-9)) * 100.0)
    r2 = float(r2_score(yt, yp)) if len(yt) > 1 else 0.0
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "wmape_pct": round(wmape, 2),
        "smape_pct": round(smape, 2),
        "r2": round(r2, 4),
    }


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of actual observations falling inside [lower, upper]."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return round(float(np.mean((yt >= lo) & (yt <= hi)) * 100.0), 2)
