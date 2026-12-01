"""A deliberately small, transparent backtester.

Conventions (the rules that keep a backtest honest):
  * position[t] is decided with information available at the CLOSE of bar t.
  * It earns the return of bar t+1  ->  pnl[t+1] = position[t] * ret[t+1].
    (So a signal can never trade on the bar that created it: no look-ahead.)
  * Every change in position pays `cost_bps` per unit traded (one-way), which
    stands in for half the bid/ask spread + slippage + fees.
  * Positions are long/flat in [0, 1] (no leverage, no shorting a fresh IPO
    whose borrow is scarce and expensive).
  * Bars are 1 hour, so the shortest possible holding period is 1 hour.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BARS_PER_DAY = 7            # 09:30, 10:30 ... 15:30 (last bar is 30 min)
BARS_PER_YEAR = 252 * BARS_PER_DAY
DEFAULT_COST_BPS = 5.0


def bar_returns(close: pd.Series) -> pd.Series:
    return close.pct_change().fillna(0.0)


def run(position: pd.Series, close: pd.Series, cost_bps: float = DEFAULT_COST_BPS) -> pd.Series:
    """Net per-bar strategy returns."""
    pos = position.reindex(close.index).fillna(0.0).clip(0.0, 1.0)
    held = pos.shift(1).fillna(0.0)                 # position held DURING bar t
    trades = held.diff().abs().fillna(held.abs())   # units traded at the start of bar t
    return held * bar_returns(close) - trades * cost_bps / 1e4


@dataclass
class Metrics:
    total_return: float
    ann_return: float
    ann_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    exposure: float
    n_trades: int
    avg_hold_hours: float

    def as_dict(self) -> dict:
        return {k: (None if (isinstance(v, float) and not np.isfinite(v)) else
                    round(float(v), 4) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}


def sharpe(r: pd.Series | np.ndarray, periods: int = BARS_PER_YEAR) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else 0.0


def metrics(r: pd.Series, position: pd.Series | None = None,
            periods: int = BARS_PER_YEAR) -> Metrics:
    r = r.astype(float)
    eq = (1 + r).cumprod()
    n = len(r)
    tot = float(eq.iloc[-1] - 1) if n else 0.0
    ann = float((1 + tot) ** (periods / n) - 1) if n and tot > -1 else -1.0
    vol = float(r.std(ddof=1) * np.sqrt(periods)) if n > 1 else 0.0
    downside = r[r < 0]
    dd_sd = float(np.sqrt((downside ** 2).sum() / max(n, 1)) * np.sqrt(periods))
    sortino = float(r.mean() * periods / dd_sd) if dd_sd > 0 else 0.0
    mdd = float((eq / eq.cummax() - 1).min()) if n else 0.0
    if position is not None:
        p = position.reindex(r.index).fillna(0.0)
        held = p.shift(1).fillna(0.0)
        exposure = float(held.mean())
        entries = int(((held > 0) & (held.shift(1).fillna(0) == 0)).sum())
        avg_hold = float((held > 0).sum() / entries) if entries else 0.0
    else:
        exposure, entries, avg_hold = 1.0, 1, float(n)
    return Metrics(tot, ann, vol, sharpe(r, periods), sortino, mdd, exposure, entries, avg_hold)


def equity(r: pd.Series) -> pd.Series:
    return (1 + r).cumprod()
