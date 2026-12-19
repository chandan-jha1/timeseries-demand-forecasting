"""Reproducible synthetic weekly demand dataset generator (zero confidential data)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_demand(
    n_weeks: int = 182,
    start_date: str = "2023-01-02",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate weekly demand with trend, annual seasonality, promos, price, and holiday spikes."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks, dtype=float)
    week_of_year = dates.isocalendar().week.astype(int).to_numpy()

    trend = 1000.0 + 2.4 * t
    seasonality = 175.0 * np.sin(2.0 * np.pi * week_of_year / 52.0) + 55.0 * np.cos(4.0 * np.pi * week_of_year / 52.0)
    is_holiday = np.isin(week_of_year, [47, 48, 51, 52]).astype(int)
    holiday_lift = 230.0 * is_holiday

    is_promo = (rng.random(n_weeks) < 0.22).astype(int)
    price = np.round(50.0 - 5.5 * is_promo + rng.normal(0.0, 1.3, size=n_weeks), 2)
    promo_lift = 160.0 * is_promo - 8.5 * (price - 50.0)

    noise = rng.normal(0.0, 48.0 + 0.12 * np.abs(seasonality), size=n_weeks)
    demand = np.maximum(np.round(trend + seasonality + holiday_lift + promo_lift + noise, 1), 150.0)

    return pd.DataFrame(
        {
            "date": dates,
            "demand": demand,
            "is_promo": is_promo,
            "is_holiday": is_holiday,
            "price": price,
        }
    )
