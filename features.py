"""
Feature engineering for the regime classifier.

Everything here follows one rule, repeated from the project guide:
at time t, a feature may only use information dated <= t. Rolling windows
are safe by construction. Z-scoring is the dangerous part, which is why
`expanding_zscore` (used for the full-history convenience path) exists
alongside `zscore_with_train_stats` (used inside walk-forward folds, see
walkforward.py) - the walk-forward path is the one that actually matters
for anything reported as a result; the expanding-window version is a
convenience for exploratory notebook use only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURES


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices).diff()


def momentum_features(price: pd.Series, windows=None) -> pd.DataFrame:
    windows = windows or FEATURES.momentum_windows
    out = {}
    for w in windows:
        out[f"mom_{w}d"] = price.pct_change(w)
    return pd.DataFrame(out, index=price.index)


def volatility_features(ret: pd.Series, windows=None, annualize: bool = True) -> pd.DataFrame:
    windows = windows or FEATURES.vol_windows
    scale = np.sqrt(252) if annualize else 1.0
    out = {}
    for w in windows:
        out[f"vol_{w}d"] = ret.rolling(w).std() * scale
    return pd.DataFrame(out, index=ret.index)


def expanding_zscore(series: pd.Series, min_periods: int = None) -> pd.Series:
    """
    Full-history expanding z-score: at time t uses only data up to t.
    Safe from lookahead bias, but NOT the same as a proper walk-forward
    train/test split (it still lets a fold "see" the same fitting logic
    applied to data that, in a walk-forward evaluation, would belong to a
    different fold's test set). Use only for exploration/plots, not for
    anything backtested.
    """
    min_periods = min_periods or FEATURES.zscore_min_periods
    mu = series.expanding(min_periods=min_periods).mean()
    sigma = series.expanding(min_periods=min_periods).std()
    return (series - mu) / sigma


def zscore_with_train_stats(series: pd.Series, train_mu: float, train_sigma: float) -> pd.Series:
    """The walk-forward-safe primitive: apply externally-supplied (train-only) stats."""
    if train_sigma == 0 or np.isnan(train_sigma):
        return series * np.nan
    return (series - train_mu) / train_sigma


def build_raw_feature_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Builds the full (not-yet-z-scored) feature set from a price/vix
    DataFrame with columns [equity, bond, gold, vix].

    Returns a DataFrame with momentum + volatility features on the equity
    leg (the asset whose regime we actually care about detecting) plus the
    vix level itself. Bond/gold are used later for portfolio construction,
    not as HMM inputs, since the whole point is "what regime is the equity
    market in", not "what regime is gold in".
    """
    equity = prices["equity"]
    ret = log_returns(equity)

    mom = momentum_features(equity)
    vol = volatility_features(ret)

    feat = pd.concat([mom, vol], axis=1)
    feat["log_ret"] = ret
    feat["vix"] = prices["vix"]
    feat["vix_chg_5d"] = prices["vix"].pct_change(5)

    return feat


FEATURE_RAW_COLS_FOR_HMM = {
    # maps the z-scored column name (as referenced in HMMConfig.feature_cols)
    # back to the raw column it is derived from
    "mom_21d_z": "mom_21d",
    "mom_63d_z": "mom_63d",
    "vol_21d_z": "vol_21d",
    "vix_z": "vix",
}
