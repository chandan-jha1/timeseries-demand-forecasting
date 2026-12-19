# timeseries-demand-forecasting

Weekly demand forecasting benchmark using classical ML on a synthetic retail-like series (`data/synthetic_demand.csv`: trend, annual seasonality, promo/price effects, holiday spikes).

Main things tested here:
- Strictly past-only lag and `shift(1)` rolling features (verified by `test_zero_target_leakage`).
- 5-fold expanding-window CV (`TimeSeriesSplit`) instead of random splits.
- `DetrendedGBR`: fits a linear trend with `Ridge` inside each training fold, then boosts residuals with GBR so trees can extrapolate trend properly.
- `P10 / P50 / P90` quantile intervals on a 20-week chronological holdout.

Notes on feature choices and metrics are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Backtest results

![Model Comparison](docs/model_comparison.png)

![Forecast vs Actual Holdout](docs/forecast_vs_actual.png)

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

`Ridge` wins overall on 5-fold CV because the series has a steady linear trend (`49%` lower RMSE than `SeasonalNaive`). On the 20-week holdout, detrending cut Quantile GBR's P50 RMSE from `105.60` down to `85.54`.

## Run locally

```bash
pip install -e ".[plots]"
python3 -m unittest discover -s tests -v
python3 -m ts_forecasting.benchmark --data data/synthetic_demand.csv --holdout 20
PYTHONPATH=src python3 scripts/generate_charts.py
```
