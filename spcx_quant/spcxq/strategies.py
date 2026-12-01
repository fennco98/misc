"""Simple, explainable strategy families.

Each family is a pure function  (bars, market_close, **params) -> target position
in [0, 1] at the close of every hourly bar, built ONLY from data up to that bar
(tests/test_no_lookahead.py proves this by truncating the data).

Every family carries the teaching notes shown in the report: the idea, why it
might work, and why it might fail.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import numpy as np
import pandas as pd

from .backtest import BARS_PER_YEAR


# ----------------------------------------------------------------------------- helpers
def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def _hysteresis(enter: np.ndarray, exit_: np.ndarray) -> np.ndarray:
    """Long/flat state machine: go long on `enter`, go flat on `exit_`, else keep state."""
    out = np.zeros(len(enter))
    state = 0.0
    for i in range(len(enter)):
        if state == 0.0 and enter[i]:
            state = 1.0
        elif state == 1.0 and exit_[i]:
            state = 0.0
        out[i] = state
    return out


def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


# NYSE/Nasdaq 13:00 early closes (known in advance from the exchange calendar).
EARLY_CLOSE = {"2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28",
               "2025-12-24", "2026-11-27", "2026-12-24"}


def bar_of_day(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """(position of bar within its session, True if it is the session's last bar).

    "Last bar" is decided from the CLOCK + exchange calendar, never by peeking at
    whether another bar follows (an earlier version did that and the look-ahead
    test in tests/test_core.py caught it).
    """
    dates = pd.Series(index.date, index=index)
    pos_in_day = dates.groupby(dates).cumcount().to_numpy()
    hhmm = index.strftime("%H:%M")
    day = index.strftime("%Y-%m-%d")
    early = np.isin(day, list(EARLY_CLOSE))
    is_last = np.where(early, hhmm == "11:30", hhmm == "15:30")
    return pos_in_day, is_last


# ----------------------------------------------------------------------------- families
def buy_hold(df, mkt):
    return pd.Series(1.0, index=df.index)


def sma_cross(df, mkt, fast, slow):
    c = df["Close"]
    return (_sma(c, fast) > _sma(c, slow)).astype(float).where(_sma(c, slow).notna(), 0.0)


def tsmom(df, mkt, lookback):
    c = df["Close"]
    past = c.shift(lookback)
    return (c > past).astype(float).where(past.notna(), 0.0)


def donchian(df, mkt, entry, exit):
    c = df["Close"]
    hi = df["High"].rolling(entry, min_periods=entry).max().shift(1)
    lo = df["Low"].rolling(exit, min_periods=exit).min().shift(1)
    pos = _hysteresis((c > hi).to_numpy(), (c < lo).to_numpy())
    return pd.Series(pos, index=df.index)


def rsi_reversion(df, mkt, period, buy_below, sell_above):
    r = rsi(df["Close"], period)
    pos = _hysteresis((r < buy_below).to_numpy(), (r > sell_above).to_numpy())
    return pd.Series(pos, index=df.index)


def zscore_reversion(df, mkt, lookback, entry_z):
    c = df["Close"]
    z = (c - _sma(c, lookback)) / c.rolling(lookback, min_periods=lookback).std()
    pos = _hysteresis((z < -entry_z).to_numpy(), (z > 0).to_numpy())
    return pd.Series(pos, index=df.index)


def vol_target(df, mkt, target_vol, lookback):
    r = df["Close"].pct_change()
    vol = r.rolling(lookback, min_periods=lookback).std() * np.sqrt(BARS_PER_YEAR)
    w = (target_vol / vol).clip(upper=1.0)
    w = (w * 10).round() / 10          # trade in 10% steps -> avoids paying costs on tiny tweaks
    return w.fillna(0.0)


def market_filter(df, mkt, sma):
    m = mkt.reindex(df.index).ffill()
    avg = _sma(mkt, sma).reindex(df.index).ffill()
    return (m > avg).astype(float).where(avg.notna(), 0.0)


def session(df, mkt, mode):
    pos_in_day, is_last = bar_of_day(df.index)
    if mode.startswith("overnight"):
        k = int(mode.split("_")[1])     # hold the overnight gap + first k-1 hours
        p = is_last | (pos_in_day < k - 1)
    elif mode == "intraday":
        p = ~is_last                    # flat over every overnight gap
    else:
        raise ValueError(mode)
    return pd.Series(p.astype(float), index=df.index)


# ----------------------------------------------------------------------------- registry
@dataclass
class Family:
    key: str
    name: str
    kind: str
    fn: Callable
    grid: dict
    idea: str
    works_when: str
    fails_when: str
    configs: list = field(init=False)

    def __post_init__(self):
        keys = list(self.grid)
        combos = [dict(zip(keys, v)) for v in product(*self.grid.values())] if keys else [{}]
        if self.key == "donchian":
            combos = [c for c in combos if c["exit"] < c["entry"]]
        if self.key == "sma_cross":
            combos = [c for c in combos if c["fast"] < c["slow"]]
        self.configs = combos

    def label(self, params: dict) -> str:
        return self.key + ("(" + ",".join(f"{v}" for v in params.values()) + ")" if params else "")

    def position(self, df, mkt, params):
        return self.fn(df, mkt, **params)


FAMILIES: list[Family] = [
    Family("buy_hold", "Buy & hold", "benchmark", buy_hold, {},
           "Own it all the time. Every other strategy must beat this after costs to justify itself.",
           "The asset drifts upward; you capture all of it with zero trading cost.",
           "Large drawdowns - a fresh IPO can fall 40%+ from its highs."),
    Family("sma_cross", "Moving-average crossover", "trend", sma_cross,
           {"fast": [5, 10, 20, 35], "slow": [50, 70, 105, 140]},
           "Long when the fast average of price (hours) is above the slow average; flat otherwise.",
           "Prices trend: moves persist because news diffuses slowly and flows chase performance.",
           "Choppy, range-bound markets: you buy late, sell late, and pay costs on every whipsaw."),
    Family("tsmom", "Time-series momentum", "trend", tsmom,
           {"lookback": [21, 35, 70, 105, 140]},
           "Long if price is higher than it was N hours ago. The most-studied trend rule in finance.",
           "Same as above; well documented over 1-12 month horizons across asset classes.",
           "Short histories and sharp V-shaped reversals; evidence is weakest at very short horizons."),
    Family("donchian", "Breakout (Donchian channel)", "trend", donchian,
           {"entry": [21, 35, 70, 105], "exit": [7, 14, 35]},
           "Buy when price closes above its highest high of the last N hours; sell below the lowest low of M hours.",
           "Breakouts to new highs attract momentum buyers and signal new information.",
           "False breakouts. Most breakouts fail; profits come from the rare big run."),
    Family("rsi_reversion", "RSI mean reversion", "reversion", rsi_reversion,
           {"period": [7, 14, 21], "buy_below": [20, 25, 30, 35], "sell_above": [50, 65]},
           "Buy when the RSI says the stock is 'oversold'; sell once it recovers.",
           "Short-term overreaction: liquidity-driven selloffs bounce as market makers get paid to absorb flow.",
           "Falling knives. In a downtrend 'oversold' becomes more oversold."),
    Family("zscore_reversion", "Bollinger z-score reversion", "reversion", zscore_reversion,
           {"lookback": [35, 70, 140], "entry_z": [1.5, 2.0, 2.5]},
           "Buy when price is k standard deviations below its moving average; exit back at the average.",
           "Same overreaction logic, measured in units of recent volatility.",
           "Regime breaks: a news-driven drop is not a temporary deviation."),
    Family("vol_target", "Volatility targeting", "risk", vol_target,
           {"target_vol": [0.4, 0.6, 0.8, 1.0], "lookback": [35, 70, 140]},
           "Always long, but scale size down when recent volatility is high (weight = target / realised vol).",
           "Volatility clusters and is predictable; high-vol periods tend to have poor return per unit risk.",
           "It is mostly a risk tool, not a return engine: it cuts drawdowns AND upside."),
    Family("market_filter", "Market regime filter", "regime", market_filter,
           {"sma": [35, 70, 140, 280]},
           "Only hold SPCX while the Nasdaq-100 (QQQ) is above its own moving average.",
           "A high-beta growth stock rarely rallies in a falling tape; the market's trend has a longer, cleaner history.",
           "Idiosyncratic moves (launch results, contracts, lockups) dominate a newly listed stock."),
    Family("session", "Overnight vs intraday", "calendar", session,
           {"mode": ["overnight_1", "overnight_2", "overnight_3", "intraday"]},
           "Hold only across the overnight gap (close -> next morning), or only during the trading day.",
           "A documented anomaly: much of US equity returns historically accrue overnight.",
           "Trades every day: roughly 2 x costs per day eats a small edge alive."),
]
FAMILY_BY_KEY = {f.key: f for f in FAMILIES}
N_TRIALS = sum(len(f.configs) for f in FAMILIES)
