"""Performance metrics: Sharpe, Sortino, max drawdown, Calmar, turnover."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import BACKTEST, PORTFOLIO


def annualized_return(returns: pd.Series, periods_per_year: int = None) -> float:
    periods_per_year = periods_per_year or BACKTEST.trading_days_per_year
    growth = (1 + returns).prod()
    n = len(returns)
    if n == 0 or growth <= 0:
        return np.nan
    return growth ** (periods_per_year / n) - 1


def annualized_vol(returns: pd.Series, periods_per_year: int = None) -> float:
    periods_per_year = periods_per_year or BACKTEST.trading_days_per_year
    return returns.std() * np.sqrt(periods_per_year)


def sharpe_ratio(returns: pd.Series, rf_annual: float = None, periods_per_year: int = None) -> float:
    rf_annual = rf_annual if rf_annual is not None else PORTFOLIO.risk_free_annual
    periods_per_year = periods_per_year or BACKTEST.trading_days_per_year
    rf_period = (1 + rf_annual) ** (1 / periods_per_year) - 1
    excess = returns - rf_period
    if excess.std() == 0:
        return np.nan
    return (excess.mean() / excess.std()) * np.sqrt(periods_per_year)


def sortino_ratio(returns: pd.Series, rf_annual: float = None, periods_per_year: int = None) -> float:
    rf_annual = rf_annual if rf_annual is not None else PORTFOLIO.risk_free_annual
    periods_per_year = periods_per_year or BACKTEST.trading_days_per_year
    rf_period = (1 + rf_annual) ** (1 / periods_per_year) - 1
    excess = returns - rf_period
    downside = excess[excess < 0]
    dd_std = downside.std()
    if dd_std == 0 or np.isnan(dd_std):
        return np.nan
    return (excess.mean() / dd_std) * np.sqrt(periods_per_year)


def equity_curve(returns: pd.Series) -> pd.Series:
    return (1 + returns).cumprod()


def max_drawdown(returns: pd.Series) -> float:
    curve = equity_curve(returns)
    running_max = curve.cummax()
    dd = curve / running_max - 1
    return dd.min()


def drawdown_series(returns: pd.Series) -> pd.Series:
    curve = equity_curve(returns)
    running_max = curve.cummax()
    return curve / running_max - 1


def calmar_ratio(returns: pd.Series, periods_per_year: int = None) -> float:
    mdd = max_drawdown(returns)
    if mdd == 0 or np.isnan(mdd):
        return np.nan
    ar = annualized_return(returns, periods_per_year)
    return ar / abs(mdd)


def turnover(weights_history: pd.DataFrame) -> float:
    """Average one-way turnover per rebalance: sum(|w_t - w_{t-1}|) / 2, averaged."""
    diffs = weights_history.diff().abs().sum(axis=1) / 2
    return diffs.mean()


def performance_summary(returns: pd.Series, weights_history: pd.DataFrame = None,
                          label: str = "") -> dict:
    summary = {
        "Strategy": label,
        "Annualized Return": annualized_return(returns),
        "Annualized Vol": annualized_vol(returns),
        "Sharpe": sharpe_ratio(returns),
        "Sortino": sortino_ratio(returns),
        "Max Drawdown": max_drawdown(returns),
        "Calmar": calmar_ratio(returns),
    }
    if weights_history is not None:
        summary["Avg Turnover / Rebalance"] = turnover(weights_history)
    return summary
