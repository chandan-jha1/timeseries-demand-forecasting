"""Leakage-free lag, shifted rolling, cyclical calendar, and exogenous features."""

from __future__ import annotations

import numpy as np
import pandas as pd

LAGS: tuple[int, ...] = (1, 2, 4, 8, 12, 52)
ROLL_WINDOWS: tuple[int, ...] = (4, 8, 12)

FEATURE_COLUMNS: list[str] = [
    *[f"lag_{lag}" for lag in LAGS],
    *[f"roll_mean_{w}" for w in ROLL_WINDOWS],
    *[f"roll_std_{w}" for w in ROLL_WINDOWS],
    "woy_sin",
    "woy_cos",
    "trend_idx",
    "is_promo",
    "is_holiday",
    "price",
]


def build_features(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """Create strictly past-only time-series features (all rolling stats use shift(1))."""
    out = df.sort_values("date").reset_index(drop=True).copy()
    out["date"] = pd.to_datetime(out["date"])

    # Past-only lag features
    for lag in LAGS:
        out[f"lag_{lag}"] = out["demand"].shift(lag)

    # Shifted rolling features prevent target leakage from the current week
    shifted = out["demand"].shift(1)
    for w in ROLL_WINDOWS:
        out[f"roll_mean_{w}"] = shifted.rolling(window=w, min_periods=w).mean()
        out[f"roll_std_{w}"] = shifted.rolling(window=w, min_periods=w).std(ddof=1)

    # Cyclical calendar encoding for annual seasonality
    woy = out["date"].dt.isocalendar().week.astype(float)
    out["woy_sin"] = np.sin(2.0 * np.pi * woy / 52.0)
    out["woy_cos"] = np.cos(2.0 * np.pi * woy / 52.0)
    out["trend_idx"] = np.arange(len(out), dtype=float)

    if drop_na:
        out = out.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return out
