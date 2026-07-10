#!/usr/bin/env python3
"""
RegimeShift - full pipeline, top to bottom.

    data -> features -> walk-forward regime detection -> regime-conditioned
    portfolio optimization -> backtest -> comparison vs static benchmarks
    -> figures + performance summary written to outputs/

Usage:
    python run_pipeline.py                  # tries live data, falls back to
                                             # synthetic if network/data fails
    python run_pipeline.py --synthetic      # force the synthetic generator
    python run_pipeline.py --no-cache       # ignore any cached data/market_data.csv

Live data requires internet access to Yahoo Finance. In network-restricted
sandboxes (no route to query1.finance.yahoo.com) this will automatically
fall back to the synthetic regime-switching generator in
src/synthetic_data.py, and every output produced that way is labeled
SYNTHETIC in its filename, its title, and in performance_summary.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    TICKERS, DATA, FEATURES, HMM, WALKFORWARD, PORTFOLIO, BACKTEST,
    REGIME_NAMES, REGIME_COLORS, RANDOM_SEED,
)
from src.data_loader import load_market_data, DataUnavailableError, check_network_available
from src.synthetic_data import simulate_regime_switching_market
from src.features import build_raw_feature_frame, log_returns
from src.walkforward import run_walk_forward_regime_detection
from src.backtest import backtest_static, backtest_dynamic_regime_strategy
from src.metrics import performance_summary, equity_curve, drawdown_series
from src.portfolio import ASSET_ORDER

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
TABLE_DIR = os.path.join(OUT_DIR, "tables")


def get_data(force_synthetic: bool, use_cache: bool) -> tuple[pd.DataFrame, bool]:
    """Returns (price_df, is_synthetic)."""
    if not force_synthetic:
        try:
            df = load_market_data(use_cache=use_cache)
            print(f"[data] Loaded LIVE market data: {len(df)} rows, "
                  f"{df.index[0].date()} to {df.index[-1].date()}")
            return df, False
        except DataUnavailableError as e:
            print(f"[data] Live data unavailable ({e}). Falling back to synthetic data.")
        except Exception as e:
            print(f"[data] Unexpected error fetching live data ({e}). Falling back to synthetic data.")

    df = simulate_regime_switching_market(n_days=3500, seed=RANDOM_SEED)
    print(f"[data] Using SYNTHETIC regime-switching data: {len(df)} rows, "
          f"{df.index[0].date()} to {df.index[-1].date()}")
    return df, True


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    feat = build_raw_feature_frame(prices)
    feat = feat.dropna()
    return feat


def plot_regime_overlay(prices: pd.DataFrame, regimes: pd.Series, is_synthetic: bool, path: str):
    fig, ax = plt.subplots(figsize=(13, 5.5))
    equity = prices.loc[regimes.index, "equity"]
    ax.plot(equity.index, equity.values, color="black", lw=1.1, zorder=3)

    vals = regimes.values
    idx = regimes.index
    start = 0
    for i in range(1, len(vals) + 1):
        if i == len(vals) or vals[i] != vals[start]:
            ax.axvspan(idx[start], idx[min(i, len(vals) - 1)],
                       color=REGIME_COLORS[vals[start]], alpha=0.28, lw=0)
            start = i

    handles = [plt.Rectangle((0, 0), 1, 1, color=REGIME_COLORS[r], alpha=0.4) for r in REGIME_NAMES]
    ax.legend(handles, REGIME_NAMES, loc="upper left")
    title = "Equity Price with Walk-Forward HMM Regimes (Out-of-Sample)"
    if is_synthetic:
        title += "  [SYNTHETIC DATA]"
    ax.set_title(title)
    ax.set_ylabel("Equity leg price level")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_true_vs_predicted(prices: pd.DataFrame, regimes: pd.Series, path: str):
    """Synthetic-data-only diagnostic: ground truth regime vs HMM's OOS call."""
    if "true_regime" not in prices.columns:
        return
    common = regimes.index
    true = prices.loc[common, "true_regime"].astype(str)
    pred = regimes.loc[common]

    fig, axes = plt.subplots(2, 1, figsize=(13, 5), sharex=True)
    for ax, series, title in [(axes[0], true, "Ground truth regime (synthetic)"),
                               (axes[1], pred, "HMM out-of-sample predicted regime")]:
        vals = series.values
        idx = series.index
        start = 0
        for i in range(1, len(vals) + 1):
            if i == len(vals) or vals[i] != vals[start]:
                ax.axvspan(idx[start], idx[min(i, len(vals) - 1)],
                           color=REGIME_COLORS[vals[start]], alpha=0.55, lw=0)
                start = i
        ax.set_yticks([])
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    agree = (true.values == pred.values).mean()
    print(f"[validation] HMM out-of-sample regime label matches synthetic ground truth "
          f"on {agree:.1%} of days")
    return agree


def plot_transition_matrix(tm: pd.DataFrame, path: str):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(tm.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(tm.columns)))
    ax.set_xticklabels(tm.columns)
    ax.set_yticks(range(len(tm.index)))
    ax.set_yticklabels(tm.index)
    for i in range(tm.shape[0]):
        for j in range(tm.shape[1]):
            ax.text(j, i, f"{tm.values[i, j]:.3f}", ha="center", va="center",
                     color="white" if tm.values[i, j] > 0.5 else "black", fontsize=10)
    ax.set_title("Regime Transition Matrix\n(final walk-forward fold)")
    ax.set_xlabel("To")
    ax.set_ylabel("From")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_walkforward_folds(fold_results, path: str):
    fig, ax = plt.subplots(figsize=(12, max(2.5, 0.35 * len(fold_results))))
    for i, fr in enumerate(fold_results):
        ax.barh(i, fr.n_train, left=0, color="steelblue", label="train" if i == 0 else "")
        ax.barh(i, fr.n_test, left=fr.n_train, color="firebrick", label="test" if i == 0 else "")
    ax.set_yticks(range(len(fold_results)))
    ax.set_yticklabels([f"Fold {fr.fold + 1}" for fr in fold_results])
    ax.set_xlabel("Observation index (expanding train, sliding test)")
    ax.set_title("Walk-Forward Fold Structure")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_equity_curves(returns_dict: dict, is_synthetic: bool, path: str):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})
    for label, ret in returns_dict.items():
        curve = equity_curve(ret)
        axes[0].plot(curve.index, curve.values, lw=1.4, label=label)
    title = "Equity Curves: Dynamic Regime Strategy vs Benchmarks"
    if is_synthetic:
        title += "  [SYNTHETIC DATA]"
    axes[0].set_title(title)
    axes[0].set_ylabel("Growth of ₹1")
    axes[0].legend(loc="upper left", fontsize=9)

    for label, ret in returns_dict.items():
        dd = drawdown_series(ret)
        axes[1].plot(dd.index, dd.values, lw=1.0, label=label)
    axes[1].set_ylabel("Drawdown")
    axes[1].axhline(0, color="grey", lw=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_regime_weights(weights: pd.DataFrame, regimes: pd.Series, path: str):
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.stackplot(weights.index, [weights[a] for a in ASSET_ORDER], labels=ASSET_ORDER,
                  colors=["#3498db", "#95a5a6", "#f1c40f"], alpha=0.85)
    ax.set_ylim(0, 1)
    ax.set_title("Dynamic Strategy Asset Weights Over Time")
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run the full RegimeShift pipeline")
    parser.add_argument("--synthetic", action="store_true", help="force synthetic data")
    parser.add_argument("--no-cache", action="store_true", help="ignore cached market data")
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(TABLE_DIR, exist_ok=True)

    np.random.seed(RANDOM_SEED)

    # ---------- 1. DATA ----------
    prices, is_synthetic = get_data(force_synthetic=args.synthetic, use_cache=not args.no_cache)

    # ---------- 2. FEATURES ----------
    feat = build_features(prices)
    print(f"[features] Built feature frame: {feat.shape[0]} rows x {feat.shape[1]} cols "
          f"after warmup/NaN drop")

    # ---------- 3. WALK-FORWARD REGIME DETECTION ----------
    wf_result = run_walk_forward_regime_detection(feat)
    print(f"[hmm] Walk-forward produced {len(wf_result.fold_results)} folds, "
          f"{len(wf_result.regimes)} out-of-sample regime-labeled days")
    print(f"[hmm] Regime distribution (out-of-sample):\n"
          f"{wf_result.regimes.value_counts().to_string()}")

    plot_regime_overlay(prices, wf_result.regimes, is_synthetic,
                          os.path.join(FIG_DIR, "regime_overlay.png"))
    plot_transition_matrix(wf_result.final_model_transition_matrix,
                             os.path.join(FIG_DIR, "transition_matrix.png"))
    plot_walkforward_folds(wf_result.fold_results,
                             os.path.join(FIG_DIR, "walkforward_folds.png"))
    wf_result.final_model_transition_matrix.to_csv(
        os.path.join(TABLE_DIR, "transition_matrix.csv"))

    agreement = None
    if is_synthetic:
        agreement = plot_true_vs_predicted(prices, wf_result.regimes,
                              os.path.join(FIG_DIR, "synthetic_true_vs_predicted_regime.png"))

    # ---------- 4/5. PORTFOLIO OPTIMIZATION + BACKTEST ----------
    asset_returns = np.log(prices[ASSET_ORDER]).diff().dropna()

    dynamic = backtest_dynamic_regime_strategy(asset_returns, wf_result.regimes)
    sim_dates = dynamic["net_returns"].index

    static = backtest_static(asset_returns.loc[sim_dates[0]:], BACKTEST.static_weights)
    equal = backtest_static(asset_returns.loc[sim_dates[0]:], BACKTEST.equal_weights)

    # align all three to the same (dynamic strategy's) date range for a fair comparison
    static_net = static["net_returns"].reindex(sim_dates).fillna(0)
    static_gross = static["gross_returns"].reindex(sim_dates).fillna(0)
    equal_net = equal["net_returns"].reindex(sim_dates).fillna(0)
    equal_gross = equal["gross_returns"].reindex(sim_dates).fillna(0)

    plot_equity_curves({
        "Dynamic Regime Strategy": dynamic["net_returns"],
        "Static 60/40": static_net,
        "Equal Weight": equal_net,
    }, is_synthetic, os.path.join(FIG_DIR, "equity_curves_net_of_cost.png"))

    plot_regime_weights(dynamic["weights"], wf_result.regimes,
                          os.path.join(FIG_DIR, "dynamic_weights.png"))

    # ---------- 6. PERFORMANCE SUMMARY (with and without costs) ----------
    rows = []
    rows.append(performance_summary(dynamic["net_returns"], dynamic["weights"],
                                       "Dynamic Regime Strategy (net of cost)"))
    rows.append(performance_summary(dynamic["gross_returns"], dynamic["weights"],
                                       "Dynamic Regime Strategy (gross, no cost)"))
    rows.append(performance_summary(static_net, static["weights"].reindex(sim_dates),
                                       "Static 60/40 (net of cost)"))
    rows.append(performance_summary(static_gross, static["weights"].reindex(sim_dates),
                                       "Static 60/40 (gross, no cost)"))
    rows.append(performance_summary(equal_net, equal["weights"].reindex(sim_dates),
                                       "Equal Weight (net of cost)"))
    rows.append(performance_summary(equal_gross, equal["weights"].reindex(sim_dates),
                                       "Equal Weight (gross, no cost)"))

    summary_df = pd.DataFrame(rows).set_index("Strategy")
    summary_path = os.path.join(TABLE_DIR, "performance_summary.csv")
    summary_df.to_csv(summary_path)

    print("\n" + "=" * 80)
    print("PERFORMANCE SUMMARY" + ("  [SYNTHETIC DATA]" if is_synthetic else " [LIVE DATA]"))
    print("=" * 80)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 120):
        print(summary_df)
    if agreement is not None:
        print(f"\nSynthetic ground-truth regime agreement: {agreement:.1%}")
    print(f"\nAll figures written to: {FIG_DIR}")
    print(f"All tables written to:  {TABLE_DIR}")

    # ---------- fold-level transition matrices (for the "trained HMM" deliverable) ----------
    fold_rows = []
    for fr in wf_result.fold_results:
        fold_rows.append({
            "fold": fr.fold + 1,
            "train_start": fr.train_start, "train_end": fr.train_end,
            "test_start": fr.test_start, "test_end": fr.test_end,
            "n_train": fr.n_train, "n_test": fr.n_test,
        })
    pd.DataFrame(fold_rows).to_csv(os.path.join(TABLE_DIR, "walkforward_folds.csv"), index=False)
    wf_result.regimes.to_csv(os.path.join(TABLE_DIR, "oos_regime_labels.csv"), header=["regime"])

    return summary_df, wf_result, dynamic, is_synthetic


if __name__ == "__main__":
    main()
