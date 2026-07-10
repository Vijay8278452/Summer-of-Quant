"""
Synthetic regime-switching market generator.

This exists for ONE reason: this project needs to be validated in sandboxed
environments that cannot reach Yahoo Finance / NSE. It is not a substitute
for running the pipeline on real data, and every output produced from it is
labeled SYNTHETIC throughout the codebase, notebook and report.

The approach is a standard technique in the regime-detection literature: you
simulate a market whose TRUE hidden regime sequence is known (because you
generated it), run your detector on the OBSERVABLE prices only, and check
whether it recovers the ground truth. It is a genuinely useful sanity check,
just not a claim about real Nifty/gold/bond performance.

Design:
- A 3-state Markov chain (Bull, Bear, Crisis) with realistic persistence
  (regimes last weeks to months, not days).
- Each state has its own mean/vol/correlation for three assets (equity,
  bond, gold) chosen to be directionally sensible:
    Bull:   equity up, low vol, bond flat, gold flat, equities/bonds ~0 corr
    Bear:   equity down (mild), vol elevated, bonds mildly positive (flight
            to quality), gold mildly positive
    Crisis: equity sharply down, vol very high, bonds spike (flight to
            quality strengthens), gold spikes, equity/bond correlation
            flips negative
- A VIX-like series is derived from the same hidden state (elevated in
  Bear/Crisis, low in Bull) plus its own noise, mimicking how India VIX
  tracks but doesn't perfectly equal realized volatility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGIME_ORDER = ["Bull", "Bear", "Crisis"]

# Rows/cols ordered Bull, Bear, Crisis. High persistence, occasional switches.
TRANSITION_MATRIX = np.array([
    [0.985, 0.012, 0.003],
    [0.030, 0.955, 0.015],
    [0.020, 0.080, 0.900],
])

# Daily mean log-return per state, per asset [equity, bond, gold]
MEANS = {
    "Bull":   np.array([0.00075, 0.00012, 0.00010]),
    "Bear":   np.array([-0.00035, 0.00025, 0.00030]),
    "Crisis": np.array([-0.00220, 0.00060, 0.00120]),
}

# Daily vol per state, per asset
VOLS = {
    "Bull":   np.array([0.0075, 0.0018, 0.0060]),
    "Bear":   np.array([0.0130, 0.0025, 0.0080]),
    "Crisis": np.array([0.0280, 0.0045, 0.0140]),
}

# Correlation matrices per state [equity, bond, gold]
CORR = {
    "Bull":   np.array([[1.00, 0.05, 0.02],
                          [0.05, 1.00, 0.05],
                          [0.02, 0.05, 1.00]]),
    "Bear":   np.array([[1.00, -0.20, 0.15],
                          [-0.20, 1.00, 0.10],
                          [0.15, 0.10, 1.00]]),
    "Crisis": np.array([[1.00, -0.45, 0.30],
                          [-0.45, 1.00, 0.05],
                          [0.30, 0.05, 1.00]]),
}


def _cov_from_corr(vol: np.ndarray, corr: np.ndarray) -> np.ndarray:
    d = np.diag(vol)
    return d @ corr @ d


def simulate_regime_switching_market(
    n_days: int = 3500,
    start_date: str = "2013-01-01",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Returns a DataFrame indexed by business-day dates with columns:
    equity, bond, gold (price levels starting at 100) and vix (level),
    plus a hidden 'true_regime' column (ground truth, NOT to be used as a
    model input - only for validating the HMM's recovered labels).
    """
    rng = np.random.default_rng(seed)

    state_idx = {name: i for i, name in enumerate(REGIME_ORDER)}
    covs = {name: _cov_from_corr(VOLS[name], CORR[name]) for name in REGIME_ORDER}

    states = np.zeros(n_days, dtype=int)
    states[0] = state_idx["Bull"]
    for t in range(1, n_days):
        probs = TRANSITION_MATRIX[states[t - 1]]
        states[t] = rng.choice(3, p=probs)

    returns = np.zeros((n_days, 3))
    for t in range(n_days):
        regime = REGIME_ORDER[states[t]]
        returns[t] = rng.multivariate_normal(MEANS[regime], covs[regime])

    prices = 100 * np.exp(np.cumsum(returns, axis=0))

    # VIX-like series: base level driven by regime, plus its own AR(1) noise,
    # loosely anchored to realized vol so it behaves like a real vol index.
    base_level = {"Bull": 13.0, "Bear": 19.0, "Crisis": 32.0}
    vix = np.zeros(n_days)
    vix[0] = base_level["Bull"]
    for t in range(1, n_days):
        regime = REGIME_ORDER[states[t]]
        target = base_level[regime]
        vix[t] = vix[t - 1] + 0.15 * (target - vix[t - 1]) + rng.normal(0, 0.6)
    vix = np.clip(vix, 8, 90)

    dates = pd.bdate_range(start=start_date, periods=n_days)

    df = pd.DataFrame(
        {
            "equity": prices[:, 0],
            "bond": prices[:, 1],
            "gold": prices[:, 2],
            "vix": vix,
            "true_regime": pd.Categorical(
                [REGIME_ORDER[s] for s in states], categories=REGIME_ORDER
            ),
        },
        index=dates,
    )
    df.index.name = "Date"
    return df
