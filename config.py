"""
Central configuration for the RegimeShift project.

Every tunable knob lives here so the rest of the codebase never hardcodes
a magic number. Change things here, not in the middle of a function.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TickerConfig:
    """
    Yahoo Finance tickers for the three asset classes plus India VIX.

    Notes on choices (see README for the full rationale):
    - EQUITY: NIFTYBEES.NS, an investable Nifty 50 ETF (long history since 2002),
      used instead of the raw ^NSEI index so the backtest reflects something you
      could actually buy.
    - GOLD: GOLDBEES.NS, the standard Indian gold ETF (since 2007).
    - BOND: LIQUIDBEES.NS, a AAA overnight/liquid fund used as the defensive,
      low-duration sleeve (since 2003, so it covers 2008, 2020 and 2022). If you
      want real interest-rate duration risk instead of a cash-like proxy, swap
      this for GILT5YBEES.NS, a 5-year G-Sec ETF - just note it only started
      trading in April 2021, so your backtest window would shrink a lot.
    - VIX: ^INDIAVIX, NSE's implied-volatility index, used as an extra feature,
      not as a tradeable asset.
    """
    equity: str = "NIFTYBEES.NS"
    bond: str = "LIQUIDBEES.NS"
    gold: str = "GOLDBEES.NS"
    vix: str = "^INDIAVIX"

    @property
    def asset_map(self) -> Dict[str, str]:
        return {"equity": self.equity, "bond": self.bond, "gold": self.gold}


@dataclass
class DataConfig:
    start: str = "2011-01-01"
    end: str = "2026-06-30"
    cache_dir: str = "data"


@dataclass
class FeatureConfig:
    momentum_windows: List[int] = field(default_factory=lambda: [5, 21, 63, 126])
    vol_windows: List[int] = field(default_factory=lambda: [5, 21, 63])
    zscore_min_periods: int = 126  # expanding-window warmup before z-scores are trusted


@dataclass
class HMMConfig:
    n_states: int = 3
    covariance_type: str = "diag"
    n_iter: int = 300
    random_state: int = 42
    feature_cols: List[str] = field(
        default_factory=lambda: ["mom_21d_z", "mom_63d_z", "vol_21d_z", "vix_z"]
    )


@dataclass
class WalkForwardConfig:
    min_train_size: int = 756   # ~3 trading years before the first fold is tested
    test_size: int = 63         # ~1 trading quarter per fold
    refit_every: int = 63       # re-fit the HMM this often (== test_size -> refit every fold)


@dataclass
class PortfolioConfig:
    lookback: int = 126             # trailing window (days) used to estimate mu / covariance
    rebalance_freq: int = 21        # rebalance roughly monthly
    max_weight: float = 0.85        # per-asset cap, keeps corner solutions from dominating
    min_weight: float = 0.0         # long-only
    risk_free_annual: float = 0.065  # approx. Indian T-bill / repo-linked short rate
    bear_return_floor_scale: float = 0.5  # Bear regime target return = this * trailing mean return


@dataclass
class BacktestConfig:
    tx_cost_bps: float = 7.5        # midpoint of the 5-10 bps range requested
    trading_days_per_year: int = 252
    static_weights: Dict[str, float] = field(
        default_factory=lambda: {"equity": 0.6, "bond": 0.4, "gold": 0.0}
    )
    equal_weights: Dict[str, float] = field(
        default_factory=lambda: {"equity": 1 / 3, "bond": 1 / 3, "gold": 1 / 3}
    )


TICKERS = TickerConfig()
DATA = DataConfig()
FEATURES = FeatureConfig()
HMM = HMMConfig()
WALKFORWARD = WalkForwardConfig()
PORTFOLIO = PortfolioConfig()
BACKTEST = BacktestConfig()

REGIME_NAMES = ["Bull", "Bear", "Crisis"]
REGIME_COLORS = {"Bull": "#2ecc71", "Bear": "#e67e22", "Crisis": "#e74c3c"}

RANDOM_SEED = 42
