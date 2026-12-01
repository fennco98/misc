"""Tools for answering: "is this backtest real, or did I just find noise?"

  SealedTestSet          chronological train | embargo | test split; test data is only
                         revealed once, after parameters are frozen.
  walk_forward           re-fit on an expanding window, trade the next block, repeat.
  cscv_pbo               Probability of Backtest Overfitting (Bailey, Borwein,
                         Lopez de Prado & Zhu 2015) via combinatorially symmetric CV.
  deflated_sharpe        Sharpe ratio corrected for the number of things you tried and
                         for fat tails (Bailey & Lopez de Prado 2014).
  min_backtest_length    How many years of data N trials need before a given Sharpe
                         is distinguishable from the best-of-N luck.
  shift_permutation_test Is the TIMING real? Compare against the same positions slid
                         in time (keeps exposure + turnover, destroys timing).
  stationary_bootstrap   Confidence intervals that respect autocorrelation.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from .backtest import BARS_PER_YEAR, sharpe

EULER_GAMMA = 0.5772156649


# ============================================================================ split
class SealedTestSet:
    """Chronological split with an embargo gap; the test window stays sealed.

    warmup  : first bars reserved so every indicator (max lookback) is defined;
              no strategy is scored there.
    embargo : bars dropped between train and test so a position opened at the end
              of train cannot leak its P&L into the test score.
    """

    def __init__(self, index: pd.DatetimeIndex, warmup: int, train_frac: float, embargo: int):
        n = len(index)
        usable = n - warmup
        n_train = int(usable * train_frac)
        self.index = index
        self.train = index[warmup: warmup + n_train]
        self.test_ = index[warmup + n_train + embargo:]
        self.embargo = index[warmup + n_train: warmup + n_train + embargo]
        self._revealed = False
        self.log: list[str] = []

    @property
    def test(self) -> pd.DatetimeIndex:
        if not self._revealed:
            raise PermissionError("Test set is sealed - choose parameters on train first, then reveal().")
        return self.test_

    def reveal(self, reason: str) -> pd.DatetimeIndex:
        self.log.append(reason)
        self._revealed = True
        return self.test_

    def describe(self) -> dict:
        f = lambda ix: [str(ix[0]), str(ix[-1]), len(ix)] if len(ix) else [None, None, 0]
        return {"train": f(self.train), "embargo": f(self.embargo), "test": f(self.test_)}


def best_config(returns: pd.DataFrame, window: pd.DatetimeIndex) -> str:
    """Column with the highest Sharpe inside `window` (the only data it may look at)."""
    sub = returns.loc[window]
    scores = {c: sharpe(sub[c]) for c in sub.columns}
    return max(scores, key=scores.get)


# ============================================================================ walk-forward
def walk_forward(positions: pd.DataFrame, close: pd.Series, start: int, first_train: int,
                 step: int, run_fn) -> tuple[pd.Series, pd.Series, list]:
    """Anchored walk-forward.  At each step choose the config with the best Sharpe on
    ALL data from `start` up to now, hold its positions for the next `step` bars.
    Returns OOS net returns, the stitched position and the choices made."""
    idx = close.index
    net = {c: run_fn(positions[c], close) for c in positions.columns}
    net = pd.DataFrame(net)
    stitched = pd.Series(0.0, index=idx)
    choices = []
    t = start + first_train
    while t < len(idx):
        win = idx[start:t]
        best = best_config(net, win)
        seg = idx[t: t + step]
        stitched.loc[seg] = positions[best].loc[seg]
        choices.append((str(seg[0]), best))
        t += step
    oos_idx = idx[start + first_train:]
    # re-run on the stitched position so switching costs are charged
    oos = run_fn(stitched, close).loc[oos_idx]
    return oos, stitched.loc[oos_idx], choices


# ============================================================================ PBO / CSCV
def cscv_pbo(R: pd.DataFrame, n_blocks: int = 16) -> dict:
    """Probability of Backtest Overfitting.

    Split time into S blocks.  For every way of choosing S/2 blocks as "in-sample",
    pick the best config in-sample and look up where it ranks out-of-sample.
    PBO = share of splits where the in-sample winner is below the OOS median.
    PBO ~ 0.5 means selection is a coin flip; > 0.5 means it is actively harmful.
    """
    X = R.to_numpy()
    T, N = X.shape
    T = T - T % n_blocks
    X = X[:T]
    blocks = X.reshape(n_blocks, T // n_blocks, N)
    s1, s2, cnt = blocks.sum(1), (blocks ** 2).sum(1), np.full(n_blocks, T // n_blocks)

    def sr(mask):
        n = cnt[mask].sum()
        m = s1[mask].sum(0) / n
        v = s2[mask].sum(0) / n - m ** 2
        return np.where(v > 0, m / np.sqrt(np.maximum(v, 1e-30)), 0) * np.sqrt(BARS_PER_YEAR)

    logits, is_best, oos_best, oos_median = [], [], [], []
    for combo in combinations(range(n_blocks), n_blocks // 2):
        m = np.zeros(n_blocks, bool)
        m[list(combo)] = True
        is_sr, oos_sr = sr(m), sr(~m)
        k = int(np.argmax(is_sr))
        rank = stats.rankdata(oos_sr)[k] / (N + 1)
        logits.append(np.log(rank / (1 - rank)))
        is_best.append(is_sr[k])
        oos_best.append(oos_sr[k])
        oos_median.append(np.median(oos_sr))
    logits = np.array(logits)
    is_best, oos_best = np.array(is_best), np.array(oos_best)
    slope, intercept, r, *_ = stats.linregress(is_best, oos_best)
    return {
        "pbo": float((logits <= 0).mean()),
        "n_splits": len(logits),
        "n_blocks": n_blocks,
        "n_configs": N,
        "logits": logits,
        "is_best": is_best,
        "oos_best": oos_best,
        "prob_oos_loss": float((oos_best < 0).mean()),
        "degradation_slope": float(slope),
        "degradation_intercept": float(intercept),
        "mean_is_best": float(is_best.mean()),
        "mean_oos_best": float(oos_best.mean()),
        "mean_oos_median": float(np.mean(oos_median)),
    }


# ============================================================================ Deflated Sharpe
def expected_max_z(n_trials: float) -> float:
    """E[max of N standard normals] (approximation used by Bailey & Lopez de Prado)."""
    n = float(n_trials)
    if n <= 1:
        return 0.0
    return float((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n)
                 + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * np.e)))


def effective_trials(R: pd.DataFrame) -> tuple[float, float]:
    """N_eff = rho + (1 - rho) * N  using the mean pairwise correlation of trial returns."""
    C = R.loc[:, R.std() > 0].corr().to_numpy()
    n = C.shape[0]
    rho = (C.sum() - n) / (n * (n - 1))
    return float(rho + (1 - rho) * n), float(rho)


def deflated_sharpe(r: pd.Series, trial_srs_per_bar: np.ndarray, n_trials: float) -> dict:
    """Probability that the true Sharpe > 0 after accounting for selection among n_trials."""
    r = np.asarray(r, float)
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=False)
    sr0 = np.std(trial_srs_per_bar, ddof=1) * expected_max_z(n_trials)
    denom = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    dsr = stats.norm.cdf((sr - sr0) * np.sqrt(T - 1) / denom)
    psr = stats.norm.cdf(sr * np.sqrt(T - 1) / denom)   # same, but pretending you tried once
    ann = np.sqrt(BARS_PER_YEAR)
    return {"sharpe_ann": float(sr * ann), "sr0_ann": float(sr0 * ann), "psr": float(psr),
            "dsr": float(dsr), "skew": float(skew), "kurtosis": float(kurt), "n_obs": T,
            "n_trials": float(n_trials)}


def min_backtest_length(n_trials: float, target_sharpe_ann: float) -> float:
    """Years of data needed so the best of N skill-less strategies is not expected to
    show an annualised Sharpe of `target_sharpe_ann` purely by luck."""
    return float((expected_max_z(n_trials) / target_sharpe_ann) ** 2)


# ============================================================================ permutation + bootstrap
def shift_permutation_test(held: np.ndarray, ret: np.ndarray, cost: np.ndarray,
                           min_shift: int = 7) -> dict:
    """Slide the position series in time (circularly) and recompute Sharpe.

    Exposure, turnover and therefore costs are identical in every shifted copy;
    only the alignment between WHEN you are in and WHAT the market did changes.
    p = share of shifts that do at least as well as the real timing.
    """
    n = len(ret)
    real = sharpe(held * ret - cost)
    null = np.array([sharpe(np.roll(held, k) * ret - np.roll(cost, k))
                     for k in range(min_shift, n - min_shift)])
    p = (1 + (null >= real).sum()) / (1 + len(null))
    return {"sharpe": float(real), "p_value": float(p), "null": null}


def stationary_bootstrap_idx(n: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.empty(n, dtype=int)
    i = rng.integers(n)
    for t in range(n):
        idx[t] = i
        i = rng.integers(n) if rng.random() < 1 / mean_block else (i + 1) % n
    return idx


def bootstrap_sharpe_ci(r: np.ndarray, bench: np.ndarray, reps: int = 2000, mean_block: int = 7,
                        seed: int = 0) -> dict:
    """95% CIs for Sharpe and for (Sharpe - benchmark Sharpe), resampling whole days."""
    rng = np.random.default_rng(seed)
    n = len(r)
    s, d = np.empty(reps), np.empty(reps)
    for k in range(reps):
        ix = stationary_bootstrap_idx(n, mean_block, rng)
        s[k] = sharpe(r[ix])
        d[k] = s[k] - sharpe(bench[ix])
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"sharpe_ci": q(s), "excess_ci": q(d), "p_excess_le_0": float((d <= 0).mean())}


def tail_dependence(r: pd.Series, ks=(1, 3, 5)) -> dict:
    """Sharpe after deleting the k best bars.  If it collapses, a couple of lucky
    hours carried the result."""
    order = r.sort_values(ascending=False).index
    return {f"drop_{k}": float(sharpe(r.drop(order[:k]))) for k in ks}


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def sharpe_se(n_bars: int, sr_ann: float = 0.0, periods: int = BARS_PER_YEAR) -> float:
    """Approximate standard error of an annualised Sharpe estimated from n_bars."""
    sr = sr_ann / np.sqrt(periods)
    return float(np.sqrt((1 + 0.5 * sr ** 2) / n_bars) * np.sqrt(periods))
