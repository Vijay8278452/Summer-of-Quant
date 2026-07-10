"""
Data loading for RegimeShift.

load_market_data() is the real, live path: it pulls daily prices for the
equity / bond / gold ETFs plus India VIX from Yahoo Finance via yfinance,
aligns everything onto one index, and caches the result to disk so repeat
runs don't re-hit the network.

If yfinance/Yahoo is unreachable (no internet, rate-limited, firewalled
sandbox, etc.) this module raises DataUnavailableError rather than silently
returning something else. The orchestration script (run_pipeline.py) is what
decides whether to fall back to synthetic_data.py - that decision does not
belong inside the data loader.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import TICKERS, DATA


class DataUnavailableError(RuntimeError):
    """Raised when live market data cannot be fetched."""


def _cache_path(cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, "market_data.csv")


def load_market_data(
    start: str = DATA.start,
    end: str = DATA.end,
    use_cache: bool = True,
    cache_dir: str = DATA.cache_dir,
) -> pd.DataFrame:
    """
    Returns a DataFrame indexed by date with columns:
    equity, bond, gold (adjusted close prices) and vix (index level).

    Raises DataUnavailableError if the download fails or comes back empty.
    """
    cache_file = _cache_path(cache_dir)
    if use_cache and os.path.exists(cache_file):
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        if not df.empty:
            return df

    try:
        import yfinance as yf
    except ImportError as e:
        raise DataUnavailableError("yfinance is not installed") from e

    tickers = [TICKERS.equity, TICKERS.bond, TICKERS.gold, TICKERS.vix]

    try:
        raw = yf.download(
            tickers, start=start, end=end, progress=False, auto_adjust=True, threads=True
        )
    except Exception as e:  # network errors, rate limits, etc.
        raise DataUnavailableError(f"yfinance download failed: {e}") from e

    if raw is None or raw.empty:
        raise DataUnavailableError("yfinance returned an empty dataframe")

    close = raw["Close"].copy()
    close.columns.name = None

    rename = {
        TICKERS.equity: "equity",
        TICKERS.bond: "bond",
        TICKERS.gold: "gold",
        TICKERS.vix: "vix",
    }
    close = close.rename(columns=rename)
    needed = ["equity", "bond", "gold", "vix"]
    missing = [c for c in needed if c not in close.columns]
    if missing:
        raise DataUnavailableError(f"missing expected columns after download: {missing}")

    df = close[needed].sort_index()
    df = df.dropna(how="all")
    # Forward-fill small gaps (holidays that differ across instruments), then
    # drop any remaining rows where an asset genuinely has no price yet.
    df = df.ffill().dropna()

    if len(df) < 500:
        raise DataUnavailableError(
            f"only {len(df)} aligned rows came back - too little history to trust"
        )

    df.to_csv(cache_file)
    return df


def check_network_available(timeout: float = 5.0) -> bool:
    """Quick probe so callers can decide whether to even attempt a live pull."""
    import urllib.request

    try:
        urllib.request.urlopen("https://query1.finance.yahoo.com", timeout=timeout)
        return True
    except Exception:
        return False
