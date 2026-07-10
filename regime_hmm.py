"""
HMM-based regime classifier.

Thin, well-documented wrapper around hmmlearn.GaussianHMM. All the
leakage-sensitive plumbing (when to fit, on what data) lives in
walkforward.py - this module only knows how to fit/predict/label given
whatever matrix it's handed, and trusts the caller to have already made
sure that matrix respects time ordering.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hmmlearn import hmm

from src.config import HMM, REGIME_NAMES


def fit_hmm(X: np.ndarray, n_states: int = None, covariance_type: str = None,
            n_iter: int = None, random_state: int = None,
            n_restarts: int = 8) -> hmm.GaussianHMM:
    """
    EM is a local-optimization algorithm: a single random initialization can
    (and, empirically on this project's short expanding-training-window
    folds, sometimes does) converge to a poor local optimum where a rare
    regime like Crisis gets absorbed into another state. The standard fix is
    the one used here: fit several times from different random
    initializations and keep the model with the highest training-set
    log-likelihood. This is the HMM analogue of sklearn's KMeans n_init.
    """
    n_states = n_states or HMM.n_states
    covariance_type = covariance_type or HMM.covariance_type
    n_iter = n_iter or HMM.n_iter
    base_seed = random_state if random_state is not None else HMM.random_state

    best_model, best_score = None, -np.inf
    for attempt in range(n_restarts):
        seed = base_seed + attempt * 1000 + 1
        model = hmm.GaussianHMM(
            n_components=n_states,
            covariance_type=covariance_type,
            n_iter=n_iter,
            random_state=seed,
            init_params="stmc",
        )
        try:
            model.fit(X)
            score = model.score(X)
        except Exception:
            continue
        if np.isfinite(score) and score > best_score:
            best_model, best_score = model, score

    if best_model is None:
        # last resort: one plain fit, let it raise if this also fails
        best_model = hmm.GaussianHMM(
            n_components=n_states, covariance_type=covariance_type,
            n_iter=n_iter, random_state=base_seed,
        )
        best_model.fit(X)
    return best_model


def predict_states(model: hmm.GaussianHMM, X: np.ndarray) -> np.ndarray:
    """Viterbi-decoded most likely state sequence."""
    return model.predict(X)


def label_states_by_volatility(
    model: hmm.GaussianHMM, vol_feature_idx: int
) -> dict:
    """
    hmmlearn state indices (0..k-1) are arbitrary - the model has no notion
    of "Bull" or "Crisis". We map them post-hoc using each state's fitted
    mean on the volatility feature: highest average vol -> Crisis, lowest ->
    Bull, the rest -> Bear (only meaningful for n_states == 3, which is what
    this project uses throughout).

    vol_feature_idx: the column index (within the HMM's feature matrix) that
    corresponds to a volatility feature, e.g. vol_21d_z.
    """
    means = model.means_[:, vol_feature_idx]
    order = np.argsort(means)  # ascending vol
    if len(order) != 3:
        raise ValueError("label_states_by_volatility assumes exactly 3 states")
    label_map = {order[0]: "Bull", order[1]: "Bear", order[2]: "Crisis"}
    return label_map


def transition_matrix_df(model: hmm.GaussianHMM, label_map: dict) -> pd.DataFrame:
    names = [label_map[i] for i in range(model.n_components)]
    tm = pd.DataFrame(model.transmat_, index=names, columns=names)
    # Reorder to a canonical Bull/Bear/Crisis order for readability
    order = [n for n in REGIME_NAMES if n in tm.index]
    return tm.loc[order, order]


def state_summary(model: hmm.GaussianHMM, feature_cols: list, label_map: dict) -> pd.DataFrame:
    """Mean feature values per (labeled) hidden state - useful for the report's
    'what does each regime actually look like' table."""
    rows = []
    for i in range(model.n_components):
        row = {"state_index": i, "regime": label_map[i]}
        row.update({col: model.means_[i, j] for j, col in enumerate(feature_cols)})
        rows.append(row)
    df = pd.DataFrame(rows).set_index("regime")
    order = [n for n in REGIME_NAMES if n in df.index]
    return df.loc[order]
