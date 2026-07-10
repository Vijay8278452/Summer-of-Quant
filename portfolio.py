"""
Convex portfolio optimization, regime-conditioned.

Three long-only, fully-invested (weights sum to 1, no shorting) objectives,
each solved with cvxpy:

- Bull   -> maximize Sharpe ratio (tangency portfolio). Reformulated as the
            standard convex QCQP (Cornuejols & Tutuncu): this is the classic
            trick for turning the non-convex Sharpe ratio into a solvable
            convex problem when a risk-free rate is available.
- Bear   -> minimize variance subject to a minimum-return floor (defensive,
            but not pure capital preservation - still wants some return).
- Crisis -> minimize variance outright (pure capital preservation).

mu and Sigma are always estimated from a trailing rolling window ending at
the rebalance date - never from the full sample - so this stays consistent
with the walk-forward, no-lookahead discipline used for the HMM.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import cvxpy as cp

from src.config import PORTFOLIO

ASSET_ORDER = ["equity", "bond", "gold"]


def _clip_and_renormalize(w: np.ndarray, min_w: float, max_w: float) -> np.ndarray:
    w = np.clip(w, min_w, max_w)
    s = w.sum()
    if s <= 0:
        return np.ones_like(w) / len(w)
    return w / s


def max_sharpe_weights(mu: np.ndarray, cov: np.ndarray, rf_daily: float) -> np.ndarray:
    n = len(mu)
    excess = mu - rf_daily

    if np.all(excess <= 0):
        # No asset beats the risk-free rate on a trailing basis - fall back
        # to min-variance rather than handing back a degenerate solution.
        return min_variance_weights(cov)

    # Cornuejols & Tutuncu (2007) reformulation of long-only max-Sharpe as a
    # convex QCQP: maximize the (unnormalized) excess return of y subject to
    # keeping y inside the unit ellipsoid defined by the covariance matrix.
    # Because the feasible region is bounded (the ellipsoid) and the
    # objective is linear, this has a well-defined optimum; the recovered
    # portfolio w = y / sum(y) is exactly the long-only tangency portfolio.
    y = cp.Variable(n, nonneg=True)
    kappa = cp.Variable(nonneg=True)

    constraints = [
        cp.quad_form(y, cp.psd_wrap(cov)) <= 1,
        cp.sum(y) == kappa,
    ]
    prob = cp.Problem(cp.Maximize(excess @ y), constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
        if y.value is None or kappa.value is None or kappa.value <= 1e-8:
            raise ValueError("degenerate solve")
        w = np.asarray(y.value).flatten() / kappa.value
    except Exception:
        # Numerically fragile in rare corner cases (near-singular cov,
        # all-negative excess returns) - fall back to min-variance.
        return min_variance_weights(cov)

    w = _clip_and_renormalize(w, PORTFOLIO.min_weight, PORTFOLIO.max_weight)
    return w


def min_variance_weights(cov: np.ndarray, return_floor: float = None, mu: np.ndarray = None) -> np.ndarray:
    n = cov.shape[0]
    w = cp.Variable(n, nonneg=True)
    constraints = [cp.sum(w) == 1, w <= PORTFOLIO.max_weight]
    if return_floor is not None and mu is not None:
        constraints.append(mu @ w >= return_floor)

    prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
        if w.value is None:
            raise ValueError("no solution")
        w_val = np.asarray(w.value).flatten()
    except Exception:
        if return_floor is not None:
            # infeasible return floor - relax by dropping the constraint
            return min_variance_weights(cov, return_floor=None, mu=None)
        w_val = np.ones(n) / n

    return _clip_and_renormalize(w_val, PORTFOLIO.min_weight, PORTFOLIO.max_weight)


def optimize_for_regime(
    regime: str, mu: np.ndarray, cov: np.ndarray, rf_daily: float
) -> np.ndarray:
    """mu, cov are daily-frequency trailing estimates, asset order = ASSET_ORDER."""
    cov = cov + np.eye(len(mu)) * 1e-10  # tiny ridge for numerical stability

    if regime == "Bull":
        return max_sharpe_weights(mu, cov, rf_daily)
    elif regime == "Bear":
        floor = PORTFOLIO.bear_return_floor_scale * max(mu.mean(), 0)
        return min_variance_weights(cov, return_floor=floor, mu=mu)
    elif regime == "Crisis":
        return min_variance_weights(cov)
    else:
        raise ValueError(f"unknown regime: {regime}")


def weights_to_dict(w: np.ndarray) -> Dict[str, float]:
    return {a: float(x) for a, x in zip(ASSET_ORDER, w)}
