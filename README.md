# RegimeShift: Macro-Aware Tactical Asset Allocation Engine

**Summer of Quant 2026 - Advanced Track**

A system that detects the hidden "mood" of the market (Bull / Bear / Crisis) using a
Hidden Markov Model, and rebalances a three-asset portfolio (equity, bonds, gold) to match,
using convex portfolio optimization solved with `cvxpy`. Everything is validated with
walk-forward, expanding-window testing so the model never gets to peek at the future.

---

## 1. What this actually does

1. **Data** - daily prices for a Nifty 50 ETF, a liquid/defensive fund, a gold ETF, and
   India VIX, pulled with `yfinance`.
2. **Features** - rolling momentum (5/21/63/126d) and rolling volatility (5/21/63d) on the
   equity leg, plus VIX level and its 5-day change.
3. **Regime detection** - a 3-state Gaussian HMM (`hmmlearn`), refit inside every
   walk-forward fold on train-only data, predicting out-of-sample regimes for the next
   fold. States are labeled Bull/Bear/Crisis after fitting, by ranking each state's fitted
   volatility mean.
4. **Portfolio optimization** - `cvxpy` solves a different convex problem depending on the
   currently-detected regime: maximize Sharpe ratio in Bull, minimize variance with a
   return floor in Bear, minimize variance outright in Crisis.
5. **Backtest** - the dynamic strategy vs a static 60/40 and an equal-weight benchmark,
   with a 7.5 bps transaction cost on turnover, shown both gross and net of that cost.

## 2. Repository layout

```
regimeshift/
├── README.md                          <- you are here
├── requirements.txt
├── run_pipeline.py                    <- CLI entry point, runs everything top to bottom
├── src/
│   ├── config.py                      <- every tunable parameter, in one place
│   ├── data_loader.py                 <- live yfinance pull + local caching
│   ├── synthetic_data.py              <- regime-switching market generator (validation only)
│   ├── features.py                    <- momentum/vol features, leak-safe z-scoring
│   ├── regime_hmm.py                  <- GaussianHMM fit/predict/label wrapper
│   ├── walkforward.py                 <- the no-lookahead walk-forward harness
│   ├── portfolio.py                   <- cvxpy: max-Sharpe / min-variance per regime
│   ├── backtest.py                    <- turnover-aware backtest engine
│   └── metrics.py                     <- Sharpe, Sortino, max drawdown, Calmar, turnover
├── notebooks/
│   └── RegimeShift_Full_Pipeline.ipynb   <- the single notebook deliverable, pre-executed
├── outputs/
│   ├── figures/                       <- every plot below, as PNGs
│   └── tables/                        <- performance_summary.csv, transition_matrix.csv, etc.
├── report/
│   └── RegimeShift_MidTerm_Report.pdf <- write-up, LaTeX source included
└── data/                              <- cached price data lands here (gitignored)
```

## 3. Running it yourself

```bash
git clone <this repo>
cd regimeshift
pip install -r requirements.txt
python run_pipeline.py
```

That's it. `run_pipeline.py` tries a live `yfinance` pull first; if it succeeds you get a
real backtest. Every figure and table gets written to `outputs/`.

**If you're offline, or Yahoo rate-limits you:** the script automatically falls back to
`src/synthetic_data.py`, a hand-built regime-switching market with a known ground-truth
regime sequence, and every output from that path is labeled `SYNTHETIC` in its filename
and title. This is what the numbers in this repo's committed `outputs/` folder were
generated from - **see the honesty note in Section 6 before you read too much into them.**

To force one path or the other:

```bash
python run_pipeline.py --synthetic     # skip the live pull entirely
python run_pipeline.py --no-cache      # ignore data/market_data.csv, re-download
```

To explore interactively instead of just running the script:

```bash
jupyter notebook notebooks/RegimeShift_Full_Pipeline.ipynb
```

## 4. Key design decisions (the "why", not just the "what")

**Why these three tickers?** `NIFTYBEES.NS`, `LIQUIDBEES.NS` and `GOLDBEES.NS` are all
investable ETFs with long trading histories on the NSE, rather than raw indices - the
backtest reflects something you could actually buy, not a theoretical index level. The
bond leg is a liquid/overnight fund rather than a long-duration gilt ETF on purpose: the
obvious duration alternative, `GILT5YBEES.NS`, only started trading in April 2021, which
would have cut the whole backtest down to about five years and excluded the 2020 crash
entirely. If you want real interest-rate duration exposure instead of a cash-like
defensive sleeve, that ticker is a one-line swap in `src/config.py`.

**Why 3 HMM states?** Bull/Bear/Crisis is the framing given in the problem statement, and
three states is also close to the practical ceiling for what a Gaussian HMM can reliably
separate from a handful of daily-frequency features without severely overfitting. More
states were tried informally during development and didn't produce cleanly interpretable
or stable regimes.

**Why these four features for the HMM (21d and 63d momentum, 21d volatility, VIX
z-score)?** Momentum captures direction, volatility and VIX capture stress - between them
they cover both axes needed to distinguish "going down calmly" (Bear) from "going down
violently" (Crisis), which a volatility-only feature set cannot do on its own.

**Why 8 random restarts for every HMM fit?** EM is a local-optimization algorithm. On the
short, expanding training windows used early in the walk-forward loop, a single random
initialization sometimes converges to a degenerate fit where the rare Crisis regime gets
absorbed into Bear. Fitting 8 times from different initializations and keeping the one
with the highest training-set log-likelihood (the same idea as `n_init` in scikit-learn's
KMeans) took the synthetic validation agreement rate from 43% to 70% - see
`outputs/figures/synthetic_true_vs_predicted_regime.png`. This was found and fixed during
development, not assumed - see Section 6.

**Why maximize Sharpe via a QCQP instead of just maximizing return?** A pure
maximize-return objective under a long-only, sum-to-one constraint always corners into a
single asset. The Cornuejols & Tutuncu (2007) reformulation turns the (non-convex) Sharpe
ratio maximization into a convex quadratically-constrained problem that `cvxpy` can solve
exactly, without needing to grid-search or approximate.

**Why rebalance on regime change, not only on a fixed schedule?** A fixed monthly
schedule alone would leave the portfolio holding a Bull-regime allocation for weeks after
a Crisis regime was already detected. The backtest rebalances on the regular schedule
*and* immediately whenever the detected regime flips, which is also exactly why
transaction costs bite the dynamic strategy harder than the static benchmarks - see
Section 5.

## 5. Results (from the committed, synthetic-data run)

Full numbers: `outputs/tables/performance_summary.csv`. Headlines, over roughly 2016-05 to
2026-06 (2,618 out-of-sample trading days, 42 walk-forward folds):

| Strategy | Ann. Return | Ann. Vol | Sharpe | Sortino | Max DD | Calmar |
|---|---|---|---|---|---|---|
| Dynamic Regime Strategy (net of cost) | 7.49% | 6.05% | 0.18 | 0.25 | -10.8% | 0.69 |
| Dynamic Regime Strategy (gross) | 7.84% | 6.05% | 0.24 | 0.32 | -10.6% | 0.74 |
| Static 60/40 (net of cost) | 8.55% | 11.05% | 0.23 | 0.35 | -19.8% | 0.43 |
| Equal Weight (net of cost) | 7.18% | 7.80% | 0.12 | 0.19 | -8.5% | 0.84 |

Three things stand out and all three are exactly what the project brief predicted would
happen, which is a good sign the mechanics are working as intended rather than by luck:

1. **The dynamic strategy's drawdown and volatility sit well below the static 60/40
   benchmark.** That is the entire point of shifting to a minimum-variance objective in
   Bear/Crisis regimes, and it shows up clearly (-10.8% vs -19.8% max drawdown).
2. **Its Sharpe ratio does not automatically beat the benchmarks.** De-risking ahead of
   downturns gives up some upside during calm periods too, which shows up as a much
   better Calmar ratio (0.69-0.74 vs 0.43) without necessarily winning on Sharpe.
3. **Transaction costs bite the dynamic strategy noticeably harder** - turnover of 1.8%
   per rebalance versus about 0.3% for the static benchmarks, and a Sharpe ratio that
   drops from 0.24 gross to 0.18 net (a ~23% relative hit), versus almost no change for
   the benchmarks. This is the concrete version of the brief's warning that "frequent
   regime flips can quietly destroy returns once costs are included."

Out-of-sample regime distribution across the full period: **Bull 1,183 days (45%), Bear
770 days (29%), Crisis 665 days (25%).** Transition matrix from the final walk-forward
fold:

|        | Bull  | Bear  | Crisis |
|--------|-------|-------|--------|
| Bull   | 0.985 | 0.013 | 0.002  |
| Bear   | 0.016 | 0.970 | 0.013  |
| Crisis | 0.011 | 0.022 | 0.967  |

High diagonal values are expected and desired here - real market regimes persist for
weeks to months, not days, so a well-fit HMM should show strong self-transition
probabilities.

## 6. An honest note on the data behind these numbers

**The committed results in this repo were generated from synthetic data, not real NSE
prices.** This project was built and tested in a sandboxed environment with no route to
Yahoo Finance or NSE, so live data could not be pulled during development. Rather than
fabricate realistic-looking market numbers, `src/synthetic_data.py` simulates a market
with a *known* hidden Bull/Bear/Crisis sequence (a 3-state Markov chain with realistic
persistence, and per-regime means/volatilities/correlations chosen to be directionally
sensible - equity down and correlations flipping negative with bonds in Crisis, and so
on), and the whole pipeline is run against that.

This has one genuine benefit: because the ground truth is known, `run_pipeline.py`
reports how often the out-of-sample HMM regime call matches the true simulated regime
(70.0% in the committed run, see
`outputs/figures/synthetic_true_vs_predicted_regime.png`) - a check that is normally
impossible to do on real markets, where nobody knows the "true" regime.

It is **not** a claim about how this strategy would have performed on the real Nifty 50,
and it should not be read as one. Every synthetic figure and table is labeled
`SYNTHETIC` in its filename and its title for exactly this reason. Run
`python run_pipeline.py` with a real internet connection and the same code path will
pull live data and produce a real backtest with no code changes required - only the data
source changes, nothing about the methodology does.

## 7. Known limitations / what would need to change for production use

- **HMM state count is fixed at 3.** A proper implementation would compare 2-5 states via
  BIC/AIC rather than assuming 3 is correct just because the brief names three regimes.
- **Portfolio mu/covariance are simple trailing-window estimates**, not shrinkage
  estimators (e.g. Ledoit-Wolf) or Bayesian priors, which would be the natural next step
  given how noisy short-window sample covariance is known to be.
- **Costs are modeled as a flat bps-of-turnover charge.** Real Indian ETF trading also
  involves bid-ask spread, STT, and market impact on size, none of which are modeled here.
- **Only one random seed's worth of synthetic validation is reported.** A more rigorous
  validation would run the synthetic generator across many seeds and report a distribution
  of agreement rates, not a single number.
- **The Bear regime's return floor (`bear_return_floor_scale` in config.py) is a
  judgment call**, not fit to data - it exists so Bear doesn't collapse into an identical
  objective to Crisis, but the specific scale factor (0.5) was chosen for reasonableness,
  not optimized.

## 8. Tech stack

Python 3.9+, `hmmlearn`, `cvxpy`, `yfinance`, `pandas`, `numpy`, `scipy`, `matplotlib`,
`jupyter`. See `requirements.txt` for pinned versions.

## 9. Roadmap (Weeks 6-10, per the project plan)

This mid-term deliverable covers the full pipeline end to end at a first-pass level of
polish. Planned next steps: BIC-based state-count selection, shrinkage covariance
estimation, a proper multi-seed synthetic validation study, live NSE Bhavcopy
integration alongside the yfinance path, and a head-to-head live-data backtest to replace
the synthetic-data numbers above once run outside a network-restricted environment.
