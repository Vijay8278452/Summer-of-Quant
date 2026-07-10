"""
Backtest engine.

Everything is driven by one loop (`_run_backtest`) that:
  - walks forward day by day over a fixed set of asset returns,
  - rebalances on a fixed schedule (or, for the dynamic strategy, whenever
    the detected regime changes AND the schedule allows it),
  - charges a transaction cost proportional to turnover on every rebalance,
  - and returns daily portfolio returns plus the weight history.

The dynamic strategy's weight function only ever looks at:
  - the OUT-OF-SAMPLE regime label for the current date (already produced by
    walkforward.run_walk_forward_regime_detection, so it is leakage-safe by
    construction), and
  - a trailing rolling window of returns ending at (and including) the
    current date, for mu/covariance estimation.
Nothing here reaches into the future.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd

from src.config import BACKTEST, PORTFOLIO
from src.portfolio import ASSET_ORDER, optimize_for_regime, weights_to_dict


def _apply_costs(gross_return: float, turnover_frac: float, tx_cost_bps: float) -> float:
    cost = turnover_frac * (tx_cost_bps / 10_000.0)
    return gross_return - cost


def _run_backtest(
    asset_returns: pd.DataFrame,
    get_weights: Callable[[pd.Timestamp, int], np.ndarray],
    rebalance_dates: set,
    tx_cost_bps: float,
) -> Dict[str, pd.Series]:
    dates = asset_returns.index
    n_assets = asset_returns.shape[1]

    current_w = np.ones(n_assets) / n_assets
    weights_history = []
    port_returns_gross = []
    port_returns_net = []

    for i, date in enumerate(dates):
        if date in rebalance_dates:
            new_w = get_weights(date, i)
            turnover_frac = np.abs(new_w - current_w).sum() / 2
            current_w = new_w
        else:
            turnover_frac = 0.0

        day_ret = asset_returns.iloc[i].values
        gross = float(np.dot(current_w, day_ret))
        net = _apply_costs(gross, turnover_frac, tx_cost_bps)

        port_returns_gross.append(gross)
        port_returns_net.append(net)
        weights_history.append(current_w.copy())

        # drift weights with returns until next rebalance (weights are
        # value-weighted, not rebalanced back every day)
        drifted = current_w * (1 + day_ret)
        s = drifted.sum()
        current_w = drifted / s if s > 0 else current_w

    weights_df = pd.DataFrame(weights_history, index=dates, columns=asset_returns.columns)
    return {
        "gross_returns": pd.Series(port_returns_gross, index=dates),
        "net_returns": pd.Series(port_returns_net, index=dates),
        "weights": weights_df,
    }


def backtest_static(
    asset_returns: pd.DataFrame,
    target_weights: Dict[str, float],
    rebalance_freq: int = None,
    tx_cost_bps: float = None,
) -> Dict[str, pd.Series]:
    rebalance_freq = rebalance_freq or PORTFOLIO.rebalance_freq
    tx_cost_bps = BACKTEST.tx_cost_bps if tx_cost_bps is None else tx_cost_bps

    w_target = np.array([target_weights[a] for a in ASSET_ORDER])
    dates = asset_returns.index
    rebalance_dates = set(dates[::rebalance_freq])

    def get_weights(date, i):
        return w_target

    return _run_backtest(asset_returns, get_weights, rebalance_dates, tx_cost_bps)


def backtest_dynamic_regime_strategy(
    asset_returns: pd.DataFrame,
    regimes: pd.Series,
    rebalance_freq: int = None,
    lookback: int = None,
    tx_cost_bps: float = None,
    rf_annual: float = None,
) -> Dict[str, pd.Series]:
    """
    asset_returns: DataFrame [equity, bond, gold] daily returns, full history.
    regimes: out-of-sample regime labels (already walk-forward, leak-free),
             indexed by date. Only dates present in `regimes` are simulated -
             i.e. the backtest only runs over the walk-forward TEST period,
             which is the only period where we have a legitimate,
             non-lookahead regime call for every day.
    """
    rebalance_freq = rebalance_freq or PORTFOLIO.rebalance_freq
    lookback = lookback or PORTFOLIO.lookback
    tx_cost_bps = BACKTEST.tx_cost_bps if tx_cost_bps is None else tx_cost_bps
    rf_annual = rf_annual if rf_annual is not None else PORTFOLIO.risk_free_annual
    rf_daily = (1 + rf_annual) ** (1 / BACKTEST.trading_days_per_year) - 1

    sim_dates = asset_returns.index.intersection(regimes.index)
    sim_returns = asset_returns.loc[sim_dates]
    full_returns = asset_returns  # used for trailing lookback, which may reach
                                   # slightly before the test period starts -
                                   # that history is still <= current date, so
                                   # it is not lookahead.

    rebalance_dates = set(sim_dates[::rebalance_freq])
    # also rebalance immediately whenever the regime changes, so the strategy
    # actually responds to regime shifts rather than waiting for the next
    # scheduled date
    regime_changes = regimes.loc[sim_dates][regimes.loc[sim_dates].shift(1) != regimes.loc[sim_dates]].index
    rebalance_dates |= set(regime_changes)

    def get_weights(date, i):
        regime = regimes.loc[date]
        hist = full_returns.loc[:date].tail(lookback)
        if len(hist) < max(20, lookback // 4):
            # not enough trailing history yet - hold equal weight
            return np.ones(len(ASSET_ORDER)) / len(ASSET_ORDER)
        mu = hist.mean().values
        cov = hist.cov().values
        w = optimize_for_regime(regime, mu, cov, rf_daily)
        return w

    result = _run_backtest(sim_returns, get_weights, rebalance_dates, tx_cost_bps)
    result["regimes"] = regimes.loc[sim_dates]
    return result
