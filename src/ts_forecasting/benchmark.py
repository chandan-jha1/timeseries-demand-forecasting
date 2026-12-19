"""CLI benchmark comparing Seasonal Naive vs. classical ML + P10/P90 holdout intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .backtest import expanding_window_backtest
from .data import generate_synthetic_demand
from .features import FEATURE_COLUMNS, build_features
from .metrics import compute_metrics, interval_coverage
from .models import fit_quantile_models


def run_pipeline(data_path: str | None = None, holdout_weeks: int = 20) -> dict:
    raw = pd.read_csv(data_path, parse_dates=["date"]) if data_path else generate_synthetic_demand()
    feat_df = build_features(raw)
    summaries = expanding_window_backtest(feat_df, n_splits=5, test_size=12)

    # Final chronological holdout for quantile prediction intervals
    train_df = feat_df.iloc[:-holdout_weeks]
    test_df = feat_df.iloc[-holdout_weeks:]
    q_models = fit_quantile_models(train_df[FEATURE_COLUMNS].to_numpy(), train_df["demand"].to_numpy())
    X_test = test_df[FEATURE_COLUMNS].to_numpy()
    p10 = q_models[0.10].predict(X_test)
    p50 = q_models[0.50].predict(X_test)
    p90 = q_models[0.90].predict(X_test)
    y_test = test_df["demand"].to_numpy()

    return {
        "rows_after_features": len(feat_df),
        "backtest": [
            {"model": s.model_name, **s.metrics, "fold_rmse": s.fold_rmse}
            for s in summaries
        ],
        "quantile_holdout": {
            "weeks": holdout_weeks,
            "p50_metrics": compute_metrics(y_test, p50),
            "coverage_80pct": interval_coverage(y_test, p10, p90),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run classical ML time-series forecasting benchmark.")
    parser.add_argument("--data", default=None, help="Optional CSV path (defaults to synthetic dataset).")
    parser.add_argument("--holdout", type=int, default=20)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = run_pipeline(data_path=args.data, holdout_weeks=args.holdout)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    header = f"{'Model':<18}  {'RMSE':>8}  {'MAE':>8}  {'WMAPE%':>7}  {'sMAPE%':>7}  {'R2':>7}"
    print(header)
    print("-" * len(header))
    for row in result["backtest"]:
        print(
            f"{row['model']:<18}  {row['rmse']:>8.2f}  {row['mae']:>8.2f}  "
            f"{row['wmape_pct']:>6.2f}%  {row['smape_pct']:>6.2f}%  {row['r2']:>7.4f}"
        )
    qh = result["quantile_holdout"]
    print(
        f"\nQuantile Holdout ({qh['weeks']} wks): "
        f"P50 RMSE={qh['p50_metrics']['rmse']:.2f} | "
        f"P10-P90 Coverage={qh['coverage_80pct']:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
