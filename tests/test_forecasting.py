import unittest

import numpy as np

from ts_forecasting import (
    FEATURE_COLUMNS,
    build_features,
    compute_metrics,
    expanding_window_backtest,
    fit_quantile_models,
    generate_synthetic_demand,
    interval_coverage,
)


class TestTimeSeriesForecasting(unittest.TestCase):
    def test_zero_target_leakage(self):
        raw_a = generate_synthetic_demand(n_weeks=120, seed=42)
        raw_b = raw_a.copy()
        # Mutate the final week's target dramatically; earlier weeks' features must remain identical.
        raw_b.loc[len(raw_b) - 1, "demand"] = 999999.0

        fa = build_features(raw_a, drop_na=False)
        fb = build_features(raw_b, drop_na=False)
        pd_cols = [c for c in FEATURE_COLUMNS if c != "price"]
        np.testing.assert_allclose(
            fa.iloc[:-1][pd_cols].fillna(0.0).to_numpy(),
            fb.iloc[:-1][pd_cols].fillna(0.0).to_numpy(),
        )
        # Even the final row's lag/rolling features must NOT include its own mutated demand.
        self.assertEqual(fa.iloc[-1]["lag_1"], fb.iloc[-1]["lag_1"])
        self.assertEqual(fa.iloc[-1]["roll_mean_4"], fb.iloc[-1]["roll_mean_4"])

    def test_ml_models_beat_seasonal_naive(self):
        raw = generate_synthetic_demand()
        feat_df = build_features(raw)
        summaries = expanding_window_backtest(feat_df, n_splits=5, test_size=12)
        by_name = {s.model_name: s.metrics["rmse"] for s in summaries}
        best_rmse = summaries[0].metrics["rmse"]
        self.assertLess(best_rmse, by_name["SeasonalNaive"])

    def test_quantile_intervals_and_metrics(self):
        raw = generate_synthetic_demand()
        feat_df = build_features(raw)
        train_df = feat_df.iloc[:-20]
        test_df = feat_df.iloc[-20:]
        q_models = fit_quantile_models(train_df[FEATURE_COLUMNS].to_numpy(), train_df["demand"].to_numpy())
        X_te = test_df[FEATURE_COLUMNS].to_numpy()
        p10 = q_models[0.10].predict(X_te)
        p50 = q_models[0.50].predict(X_te)
        p90 = q_models[0.90].predict(X_te)
        y_te = test_df["demand"].to_numpy()

        cov = interval_coverage(y_te, p10, p90)
        self.assertGreater(cov, 45.0)
        m = compute_metrics(y_te, p50)
        self.assertLess(m["wmape_pct"], 8.0)
        # Ensure detrended quantile P50 stays meaningfully better than naive lag-52 on holdout.
        naive_m = compute_metrics(y_te, test_df["lag_52"].to_numpy())
        self.assertLess(m["rmse"], naive_m["rmse"])


if __name__ == "__main__":
    unittest.main()
