"""Generate reproducible synthetic CSV and publication-grade forecast charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ts_forecasting.backtest import expanding_window_backtest
from ts_forecasting.data import generate_synthetic_demand
from ts_forecasting.features import FEATURE_COLUMNS, build_features
from ts_forecasting.metrics import interval_coverage
from ts_forecasting.models import fit_quantile_models

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"

COLORS = {
    "Ridge": "#0F4C81",
    "DetrendedGBR": "#1B9E77",
    "GradientBoosting": "#2E8B57",
    "RandomForest": "#D97706",
    "SeasonalNaive": "#6B7280",
}


def plot_model_comparison(summaries, out_path: Path) -> None:
    names = [s.model_name for s in summaries]
    rmses = [s.metrics["rmse"] for s in summaries]
    wmapes = [s.metrics["wmape_pct"] for s in summaries]
    bar_colors = [COLORS.get(n, "#3B82F6") for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    b1 = ax1.bar(names, rmses, color=bar_colors, alpha=0.92, width=0.58)
    for bar, v in zip(b1, rmses):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + max(rmses) * 0.02, f"{v:.1f}", ha="center", fontsize=8.2, color="#1F2937")
    ax1.set_title("5-Fold Expanding-Window Backtest — RMSE", fontsize=10.2, fontweight="bold", color="#0F2744", pad=10)
    ax1.set_ylabel("RMSE (units, lower is better)", fontsize=9, color="#1F2937")
    ax1.set_ylim(0, max(rmses) * 1.18)
    ax1.tick_params(axis="x", labelsize=7.9, rotation=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)

    b2 = ax2.bar(names, wmapes, color=bar_colors, alpha=0.92, width=0.58)
    for bar, v in zip(b2, wmapes):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + max(wmapes) * 0.02, f"{v:.1f}%", ha="center", fontsize=8.2, color="#1F2937")
    ax2.set_title("5-Fold Expanding-Window Backtest — WMAPE (%)", fontsize=10.2, fontweight="bold", color="#0F2744", pad=10)
    ax2.set_ylabel("WMAPE % (lower is better)", fontsize=9, color="#1F2937")
    ax2.set_ylim(0, max(wmapes) * 1.18)
    ax2.tick_params(axis="x", labelsize=7.9, rotation=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Classical ML Time-Series Demand Forecasting — Model Benchmark", y=1.03, fontsize=11.5, fontweight="bold", color="#0F2744")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def plot_forecast_holdout(feat_df, out_path: Path, holdout_weeks: int = 20) -> None:
    train_df = feat_df.iloc[:-holdout_weeks]
    test_df = feat_df.iloc[-holdout_weeks:]

    q_models = fit_quantile_models(train_df[FEATURE_COLUMNS].to_numpy(), train_df["demand"].to_numpy())
    X_test = test_df[FEATURE_COLUMNS].to_numpy()
    p10 = q_models[0.10].predict(X_test)
    p50 = q_models[0.50].predict(X_test)
    p90 = q_models[0.90].predict(X_test)
    y_test = test_df["demand"].to_numpy()
    naive = test_df["lag_52"].to_numpy()
    cov = interval_coverage(y_test, p10, p90)

    fig, ax = plt.subplots(figsize=(11.2, 4.4), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    hist_df = train_df.iloc[-24:]
    ax.plot(hist_df["date"], hist_df["demand"], color="#9CA3AF", linewidth=1.6, label="Train History (recent)")
    ax.plot(test_df["date"], y_test, color="#0F2744", linewidth=2.2, marker="o", markersize=3.5, label="Actual Demand")
    ax.plot(test_df["date"], p50, color="#2E8B57", linewidth=2.0, label="Quantile GBR (P50)")
    ax.plot(test_df["date"], naive, color="#C85A32", linewidth=1.4, linestyle="--", label="Seasonal Naive (lag-52)")
    ax.fill_between(test_df["date"], p10, p90, color="#2E8B57", alpha=0.16, label=f"P10–P90 Interval ({cov:.0f}% coverage)")

    ax.axvline(test_df["date"].iloc[0], color="#4B5563", linestyle=":", linewidth=1.2)
    ax.set_title("Chronological 20-Week Holdout Forecast with Prediction Intervals", fontsize=11, fontweight="bold", color="#0F2744", pad=10)
    ax.set_ylabel("Weekly Demand (units, synthetic)", fontsize=9.2, color="#1F2937")
    ax.grid(alpha=0.25, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=8.3)
    plt.xticks(rotation=20, ha="right", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    raw = generate_synthetic_demand()
    raw.to_csv(DATA_DIR / "synthetic_demand.csv", index=False)

    feat_df = build_features(raw)
    summaries = expanding_window_backtest(feat_df, n_splits=5, test_size=12)
    plot_model_comparison(summaries, DOCS_DIR / "model_comparison.png")
    plot_forecast_holdout(feat_df, DOCS_DIR / "forecast_vs_actual.png", holdout_weeks=20)
    print("Saved synthetic CSV and charts.")


if __name__ == "__main__":
    main()
