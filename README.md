# timeseries-demand-forecasting

[![CI](https://github.com/chandan-jha1/timeseries-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/chandan-jha1/timeseries-demand-forecasting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Classical%20ML-F7931E?logo=scikitlearn&logoColor=white)

End-to-end **classical machine learning time-series forecasting** pipeline featuring strictly **leakage-free lag/rolling features**, **expanding-window chronological backtesting**, **quantile prediction intervals (`P10/P50/P90`)**, and automated **target-leakage unit tests**.

> **Note:** Uses a 100% synthetic weekly demand series (`data/synthetic_demand.csv`) with trend, annual seasonality, promotions, holiday spikes, and price elasticity — no proprietary or client data is included.

## Visual Benchmarks

![Model Comparison](docs/model_comparison.png)

![Forecast vs Actual Holdout](docs/forecast_vs_actual.png)

## 5-Fold Expanding-Window Backtest Results

```text
Model                   RMSE       MAE   WMAPE%   sMAPE%       R2
-----------------------------------------------------------------
Ridge                  96.02     72.23    5.04%    5.43%   0.7831
GradientBoosting      119.28     97.95    6.84%    7.12%   0.6652
DetrendedGBR          119.80     91.40    6.38%    6.75%   0.6623
RandomForest          133.93    108.43    7.57%    7.87%   0.5779
SeasonalNaive         189.32    150.68   10.52%   11.06%   0.1566

Quantile Holdout (20 wks): P50 RMSE=85.54 | P10-P90 Coverage=65.0%
```

*Key insight:* Regularized `Ridge` cuts RMSE **49.3%** vs. `SeasonalNaive` because it cleanly extrapolates the linear upward trend, while `DetrendedGBR` (linear trend + Gradient Boosting residuals) cuts holdout P50 RMSE from `105.60` down to **`85.54`** compared to raw tree boosting.

## Architecture

```mermaid
flowchart LR
    A["Weekly Demand CSV (trend, seasonality, promo, price, holiday)"] --> B["Leakage-Free Features (lags, shift(1) rolling stats, sin/cos calendar)"]
    B --> C["5-Fold Expanding-Window Backtest (TimeSeriesSplit)"]
    C --> D["Seasonal Naive vs. Ridge vs. RandomForest vs. GradientBoosting"]
    B --> E["Quantile GBR (P10 / P50 / P90 Holdout Intervals)"]
    D & E --> F["RMSE / MAE / WMAPE / sMAPE / R2 / Coverage"]
```

## Quickstart

```bash
git clone https://github.com/chandan-jha1/timeseries-demand-forecasting.git
cd timeseries-demand-forecasting
pip install -e ".[plots]"

# Run unit tests (includes automated zero-leakage check)
python3 -m unittest discover -s tests -v

# Run full 5-fold backtest + quantile holdout CLI
python3 -m ts_forecasting.benchmark --data data/synthetic_demand.csv --holdout 20

# Regenerate synthetic dataset and charts
PYTHONPATH=src python3 scripts/generate_charts.py
```

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for leakage-prevention guarantees, WMAPE rationale, and quantile interval calibration details.
