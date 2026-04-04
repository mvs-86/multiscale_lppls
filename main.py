"""
Main pipeline for Multi-Scale LPPLS Bubble Detection and Gold Return Forecasting.

Reproduces Gabauer et al. (2022) "Stock Market Bubbles and the Forecastability
of Gold Returns (and Volatility)".

Usage:
    python main.py --stage all --dataset g7
    python main.py --stage data
    python main.py --stage lppls --dataset g7
    python main.py --stage forecast --dataset g7
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR = Path("data/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

from data.loader import (
    fetch_gold_prices, fetch_all_countries,
    G7_COUNTRIES, BRICS_COUNTRIES, ALL_COUNTRIES,
)
from data.preprocessing import (
    daily_to_weekly, compute_log_returns,
    align_gold_and_indicators, resample_indicators_to_weekly,
)
from lppls.confidence_indicator import compute_all_indicators, build_predictor_matrix
from forecasting.tvpgarch import fit_tvpgarch
from forecasting.lasso_forecast import run_forecasting_experiment


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------

def stage_data(args):
    print("=== Stage 1: Fetching data ===")
    # Gold prices
    start_g7 = "1973-01-01"
    start_brics = "1999-02-01"
    end = "2020-09-30"

    print("Fetching gold prices...")
    gold_daily = fetch_gold_prices(start=start_g7, end=end)
    print(f"  Gold: {len(gold_daily)} daily observations")

    # Weekly gold
    gold_weekly = daily_to_weekly(gold_daily)
    gold_returns = compute_log_returns(gold_weekly)
    gold_returns.to_frame("gold_return").to_parquet(OUTPUT_DIR / "gold_returns_weekly.parquet")
    print(f"  Gold weekly returns: {len(gold_returns)} observations")

    # Stock P/D ratios
    print("Fetching G7 stock P/D ratios...")
    g7_data = fetch_all_countries(G7_COUNTRIES, start=start_g7, end=end)

    print("Fetching BRICS stock P/D ratios...")
    brics_data = fetch_all_countries(BRICS_COUNTRIES, start=start_brics, end=end)

    # Save to parquet
    for country, series in {**g7_data, **brics_data}.items():
        series.to_frame(name="log_pd").to_parquet(OUTPUT_DIR / f"{country}_log_pd.parquet")

    print("Data stage complete.")
    return gold_returns, g7_data, brics_data


def stage_lppls(args, g7_data: dict, brics_data: dict):
    print("=== Stage 2: Computing LPPLS Confidence Indicators ===")
    n_jobs = args.n_jobs

    dataset = args.dataset
    if dataset == "g7":
        countries_data = {k: v.values for k, v in g7_data.items() if k in g7_data}
        dates_dict = {k: v.index for k, v in g7_data.items() if k in g7_data}
        label = "G7"
    else:
        all_data = {**g7_data, **brics_data}
        # Restrict BRICS to Feb 1999
        countries_data = {k: v.values for k, v in all_data.items()}
        dates_dict = {k: v.index for k, v in all_data.items()}
        label = "G7+BRICS"

    print(f"  Dataset: {label} ({len(countries_data)} countries)")

    indicator_dict = compute_all_indicators(
        countries_data, dates_dict=dates_dict, t2_step=5, n_jobs=n_jobs
    )

    # Save indicators
    for country, df in indicator_dict.items():
        df.to_parquet(OUTPUT_DIR / f"{country}_ci.parquet")
        print(f"  Saved CI for {country}: {len(df)} time points")

    print("LPPLS stage complete.")
    return indicator_dict


def stage_tvpgarch(gold_returns: pd.Series) -> pd.Series:
    print("=== Stage 3: Estimating TVPGARCH Volatility ===")
    y = gold_returns.values
    sigma2, bn = fit_tvpgarch(y, bandwidth=None, n_grid=min(len(y), 200))
    vol_series = pd.Series(sigma2, index=gold_returns.index, name="gold_volatility")
    vol_series.to_frame("gold_volatility").to_parquet(OUTPUT_DIR / "gold_volatility.parquet")
    print(f"  Saved gold volatility ({len(vol_series)} obs), bandwidth={bn:.3f}")
    return vol_series


def stage_forecast(args, gold_returns: pd.Series, vol_series: pd.Series, indicator_dict: dict):
    print("=== Stage 4: Forecasting ===")
    horizons = [1, 4, 8, 12]

    # Build and align predictor matrix
    print("Building predictor matrix...")
    predictor_matrix = build_predictor_matrix(indicator_dict)
    y_series, X_df = align_gold_and_indicators(gold_returns, predictor_matrix, lag=1)

    y = y_series.values
    X = X_df.values

    print(f"  y shape: {y.shape}, X shape: {X.shape}")

    all_results = []

    for target_name, target_series in [("returns", y_series), ("volatility", vol_series)]:
        target_aligned, X_aligned = align_gold_and_indicators(target_series, predictor_matrix, lag=1)
        y_tgt = target_aligned.values
        X_tgt = X_aligned.values

        print(f"\nForecasting gold {target_name}...")
        results = run_forecasting_experiment(
            y_tgt, X_tgt, horizons=horizons, min_train=100
        )
        results["target"] = target_name
        all_results.append(results)
        print(results.to_string(index=False))

    summary = pd.concat(all_results, ignore_index=True)
    summary.to_csv(OUTPUT_DIR / "forecast_summary.csv", index=False)
    print("\nForecast stage complete. Results saved to data/output/forecast_summary.csv")
    return summary


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_gold_data(gold_returns: pd.Series, vol_series: pd.Series):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    axes[0].plot(gold_returns.index, gold_returns.values, linewidth=0.7, color="steelblue")
    axes[0].set_title("Panel A: Gold Returns", fontsize=12)
    axes[0].set_ylabel("Log Return")
    axes[0].axhline(0, color="black", linewidth=0.5)

    axes[1].plot(vol_series.index, vol_series.values, linewidth=0.7, color="steelblue")
    axes[1].set_title("Panel B: Gold Volatility (TVPGARCH)", fontsize=12)
    axes[1].set_ylabel("Conditional Variance")

    fig.suptitle("Fig. 1: Gold Data", fontsize=14)
    plt.tight_layout()
    path = OUTPUT_DIR / "fig1_gold_data.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_lppls_ci(indicator_dict: dict, log_pd_dict: dict):
    for country, ci_df in indicator_dict.items():
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        colors = {"short": "green", "medium": "purple", "long": "red"}

        for sign_idx, (sign_label, sign_col) in enumerate([("pos", "Positive"), ("neg", "Negative")]):
            ax = axes[sign_idx]
            ax2 = ax.twinx()

            # Plot log P/D ratio if available
            if country in log_pd_dict:
                lpd = log_pd_dict[country]
                if hasattr(lpd, "index"):
                    ax2.plot(lpd.index, lpd.values, color="black", linewidth=0.5, alpha=0.5)
                ax2.set_ylabel("log(P/D)", fontsize=8)

            for scale, color in colors.items():
                col = f"ci_{scale}_{sign_col}"
                if col in ci_df.columns:
                    ax.bar(
                        ci_df.index,
                        ci_df[col].fillna(0),
                        color=color,
                        alpha=0.5,
                        width=5,
                        label=f"{scale}",
                    )

            ax.set_ylim(0, 1)
            ax.set_ylabel(f"{sign_col} Bubble Indicator")
            ax.set_title(f"{sign_label.title()} Bubble Indicators")
            ax.legend(loc="upper left", fontsize=8)

        fig.suptitle(f"Weekly {country} Multiscale LPPLS Confidence Indicators", fontsize=11)
        plt.tight_layout()
        path = OUTPUT_DIR / f"fig2_{country}_ci.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Multi-Scale LPPLS Bubble Detection & Gold Return Forecasting"
    )
    parser.add_argument(
        "--stage",
        choices=["data", "lppls", "tvpgarch", "forecast", "plot", "all"],
        default="all",
        help="Pipeline stage to run",
    )
    parser.add_argument(
        "--dataset",
        choices=["g7", "g7_brics"],
        default="g7",
        help="Country set: G7 only (42 predictors) or G7+BRICS (72 predictors)",
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=-1,
        help="Parallel jobs for LPPLS CI computation (-1 = all cores)",
    )
    args = parser.parse_args()

    run_all = args.stage == "all"

    # ---- Data ----
    if args.stage == "data" or run_all:
        gold_returns, g7_data, brics_data = stage_data(args)
    else:
        # Load from cache
        gold_returns = pd.read_parquet(OUTPUT_DIR / "gold_returns_weekly.parquet").squeeze()
        g7_data, brics_data = {}, {}
        for country in G7_COUNTRIES:
            path = OUTPUT_DIR / f"{country}_log_pd.parquet"
            if path.exists():
                g7_data[country] = pd.read_parquet(path)["log_pd"]
        for country in BRICS_COUNTRIES:
            path = OUTPUT_DIR / f"{country}_log_pd.parquet"
            if path.exists():
                brics_data[country] = pd.read_parquet(path)["log_pd"]

    # ---- LPPLS CI ----
    if args.stage == "lppls" or run_all:
        indicator_dict = stage_lppls(args, g7_data, brics_data)
    else:
        indicator_dict = {}
        all_data = {**g7_data, **brics_data}
        for country in all_data:
            path = OUTPUT_DIR / f"{country}_ci.parquet"
            if path.exists():
                indicator_dict[country] = pd.read_parquet(path)

    # ---- TVPGARCH ----
    vol_path = OUTPUT_DIR / "gold_volatility.parquet"
    if args.stage == "tvpgarch" or run_all:
        vol_series = stage_tvpgarch(gold_returns)
    else:
        if vol_path.exists():
            vol_series = pd.read_parquet(vol_path).squeeze()
        else:
            vol_series = gold_returns ** 2  # crude proxy if not computed

    # ---- Forecast ----
    if args.stage == "forecast" or run_all:
        if len(indicator_dict) > 0:
            summary = stage_forecast(args, gold_returns, vol_series, indicator_dict)
        else:
            print("WARNING: No indicator data found. Run --stage lppls first.")

    # ---- Plot ----
    if args.stage == "plot" or run_all:
        print("=== Stage 5: Generating plots ===")
        all_data = {**g7_data, **brics_data}
        plot_gold_data(gold_returns, vol_series)
        if len(indicator_dict) > 0:
            plot_lppls_ci(indicator_dict, all_data)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
