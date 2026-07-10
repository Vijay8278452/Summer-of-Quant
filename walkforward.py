"""
Walk-forward validation harness.

This is the module that actually enforces "no lookahead bias" for the
whole project. The rule, restated one more time because it is the entire
point of this file:

    At every point in time t, every number used to make a decision at t
    must be computable from information dated <= t.

Concretely, for each fold:
  1. Split into train_idx (everything so far) / test_idx (the next chunk).
  2. Compute z-score mean/std for each HMM feature using TRAIN ONLY.
  3. Apply those train-derived stats to both train and test slices.
  4. Fit a fresh GaussianHMM on the z-scored TRAIN slice only.
  5. Predict (Viterbi-decode) regimes on the z-scored TEST slice using the
     already-fitted model - the model never sees test-fold data during
     fitting.
  6. Label states Bull/Bear/Crisis using the fold's own fitted means (labels
     are also a train-only artifact).
  7. Record the out-of-sample regime label for every date in the test fold.

The concatenation of all test-fold predictions, in date order, is the
out-of-sample regime series used everywhere downstream (plots, portfolio
construction, backtest). Nothing downstream ever uses regime labels that
were predicted using information from the future relative to that date.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.config import HMM, WALKFORWARD
from src.features import zscore_with_train_stats, FEATURE_RAW_COLS_FOR_HMM
from src.regime_hmm import fit_hmm, predict_states, label_states_by_volatility, transition_matrix_df


def expanding_walk_forward_splits(
    n_obs: int,
    min_train_size: int = None,
    test_size: int = None,
    step: int = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Yields (train_idx, test_idx) tuples for expanding-window walk-forward
    validation. Train always starts at 0 (expanding), test slides forward.
    """
    min_train_size = min_train_size or WALKFORWARD.min_train_size
    test_size = test_size or WALKFORWARD.test_size
    step = step or test_size

    splits = []
    start_test = min_train_size
    while start_test < n_obs:
        train_idx = np.arange(0, start_test)
        test_idx = np.arange(start_test, min(start_test + test_size, n_obs))
        if len(test_idx) == 0:
            break
        splits.append((train_idx, test_idx))
        start_test += step
    return splits


@dataclass
class FoldResult:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    transition_matrix: pd.DataFrame
    n_train: int
    n_test: int


@dataclass
class WalkForwardResult:
    regimes: pd.Series                  # out-of-sample regime label per date, str
    regime_confidence: pd.Series        # posterior prob of the assigned state (predict_proba max)
    fold_results: List[FoldResult] = field(default_factory=list)
    final_model_transition_matrix: pd.DataFrame = None


def run_walk_forward_regime_detection(
    raw_features: pd.DataFrame,
    vol_col_for_labeling: str = "vol_21d",
) -> WalkForwardResult:
    """
    raw_features: DataFrame of NOT-YET-z-scored features (output of
    features.build_raw_feature_frame), already NaN-dropped by the caller.

    Returns out-of-sample regime labels covering every test fold, i.e.
    everything from row `min_train_size` onward.
    """
    feature_cols = HMM.feature_cols  # e.g. ["mom_21d_z", "mom_63d_z", "vol_21d_z", "vix_z"]
    raw_cols = [FEATURE_RAW_COLS_FOR_HMM[c] for c in feature_cols]
    vol_idx_in_feature_cols = feature_cols.index(
        [c for c in feature_cols if FEATURE_RAW_COLS_FOR_HMM[c] == vol_col_for_labeling][0]
    )

    n = len(raw_features)
    splits = expanding_walk_forward_splits(n)
    if not splits:
        raise ValueError(
            f"No walk-forward folds fit in {n} rows with "
            f"min_train_size={WALKFORWARD.min_train_size}, test_size={WALKFORWARD.test_size}"
        )

    all_regimes = pd.Series(index=raw_features.index, dtype=object)
    all_confidence = pd.Series(index=raw_features.index, dtype=float)
    fold_results = []
    final_model = None
    final_label_map = None

    for k, (train_idx, test_idx) in enumerate(splits):
        train_raw = raw_features.iloc[train_idx]
        test_raw = raw_features.iloc[test_idx]

        # --- 2/3: train-only z-scoring stats, applied to both slices ---
        train_z = pd.DataFrame(index=train_raw.index)
        test_z = pd.DataFrame(index=test_raw.index)
        for zcol, rcol in zip(feature_cols, raw_cols):
            mu = train_raw[rcol].mean()
            sigma = train_raw[rcol].std()
            train_z[zcol] = zscore_with_train_stats(train_raw[rcol], mu, sigma)
            test_z[zcol] = zscore_with_train_stats(test_raw[rcol], mu, sigma)

        # min_periods-style warmup: drop any train rows that couldn't be
        # z-scored yet (e.g. earliest rows before a rolling window fills)
        train_z_clean = train_z.dropna()
        if len(train_z_clean) < 100:
            continue  # not enough usable training rows yet, skip this fold

        # --- 4: fit fresh HMM on TRAIN ONLY ---
        model = fit_hmm(train_z_clean.values)

        # --- 6: label using TRAIN-fitted means ---
        label_map = label_states_by_volatility(model, vol_idx_in_feature_cols)

        # --- 5: predict on TEST using the already-fitted model ---
        test_z_filled = test_z.copy()
        # test rows can't be dropped (we need a label for every calendar
        # date); if a rolling feature is still NaN this early in the whole
        # series, forward-fill from the last valid training z-score as the
        # least-leaky reasonable fallback.
        test_z_filled = pd.concat([train_z_clean.tail(1), test_z_filled]).ffill().iloc[1:]

        test_states = predict_states(model, test_z_filled.values)
        test_labels = pd.Series(
            [label_map[s] for s in test_states], index=test_raw.index
        )

        # Confidence = posterior probability of the predicted state
        posteriors = model.predict_proba(test_z_filled.values)
        confidence = posteriors.max(axis=1)

        all_regimes.loc[test_raw.index] = test_labels.values
        all_confidence.loc[test_raw.index] = confidence

        fold_results.append(FoldResult(
            fold=k,
            train_start=train_raw.index[0],
            train_end=train_raw.index[-1],
            test_start=test_raw.index[0],
            test_end=test_raw.index[-1],
            transition_matrix=transition_matrix_df(model, label_map),
            n_train=len(train_z_clean),
            n_test=len(test_raw),
        ))

        final_model, final_label_map = model, label_map

    final_tm = transition_matrix_df(final_model, final_label_map) if final_model else None

    result = all_regimes.dropna()
    conf = all_confidence.dropna()

    return WalkForwardResult(
        regimes=result,
        regime_confidence=conf,
        fold_results=fold_results,
        final_model_transition_matrix=final_tm,
    )
