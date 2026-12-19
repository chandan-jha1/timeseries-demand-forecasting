# Methodology

## 1. Leakage Prevention

Random train/test splits and unshifted rolling averages silently leak future observations into time-series models. This repository enforces two strict rules:

- Every rolling statistic (`roll_mean_w`, `roll_std_w`) is computed over `demand.shift(1)` so week `t` never sees its own target.
- A dedicated unit test (`test_zero_target_leakage`) mutates the final target to `999,999` and asserts that **all** lag and rolling features remain bit-for-bit identical.

## 2. Expanding-Window Backtesting

All models are evaluated using chronological `TimeSeriesSplit(n_splits=5, test_size=12)` folds (no shuffling), reporting out-of-fold:

- **RMSE** & **MAE** (scale-aware error magnitude)
- **WMAPE** (`sum(|y - ŷ|) / sum(|y|)` — preferred over MAPE when low-volume weeks distort percentage errors)
- **sMAPE** & **R²**

## 3. Why Detrended Gradient Boosting?

Standard tree ensembles (`RandomForest`, `GradientBoosting`) cannot extrapolate linear trends beyond the maximum target seen during training. `DetrendedGBR` fits a regularized linear trend (`Ridge` on `trend_idx`) strictly inside each training fold, then trains Gradient Boosting on the residuals—giving both crisp trend extrapolation and nonlinear promo/holiday interactions.

## 4. Uncertainty Intervals (P10 / P50 / P90)

Point forecasts alone under-serve inventory and commercial planning. Separate detrended Gradient Boosting quantile regressors estimate lower (`P10`), median (`P50`), and upper (`P90`) bounds, verified by holdout coverage (`interval_coverage`).
