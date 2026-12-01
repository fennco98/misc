"""Data loading with an on-disk CSV cache so every run is reproducible.

The cache in ../data is committed to the repo: re-running the research reproduces
the same numbers.  Pass refresh=True (or `python -m spcxq.run --refresh`) to pull
new bars from Yahoo Finance.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TZ = "America/New_York"

TARGET = "SPCX"
MARKET = "QQQ"

# Recent IPOs with hourly bars from day one -> "age-matched" comparison set for SPCX.
IPO_PEERS = ["CRWV", "CRCL", "CHYM", "FIG", "BLSH", "KLAR", "CBRS", "SAIL",
             "VG", "ETOR", "GEMI", "FIGR", "MNTN", "AIRO"]
# Older IPOs used only in the (daily) lockup event study.
LOCKUP_EXTRA = ["ARM", "CART", "BIRK"]
# High-volatility thematic / growth names (space + momentum favourites).
THEME_PEERS = ["RKLB", "ASTS", "LUNR", "PL", "TSLA", "PLTR", "HOOD", "COIN", "NVDA"]


def _path(ticker: str, interval: str) -> Path:
    return DATA_DIR / f"{ticker}_{interval}.csv"


def _download(ticker: str, interval: str) -> pd.DataFrame:
    import yfinance as yf

    period = "730d" if interval == "1h" else "max"
    df = yf.download(ticker, interval=interval, period=period, progress=False,
                     auto_adjust=True, threads=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    idx = pd.DatetimeIndex(df.index)
    if interval == "1h":
        idx = idx.tz_convert(TZ) if idx.tz is not None else idx.tz_localize("UTC").tz_convert(TZ)
    else:
        idx = idx.tz_localize(None) if idx.tz is not None else idx
    df.index = idx
    df.index.name = "ts"
    return df


def load(ticker: str, interval: str = "1h", refresh: bool = False) -> pd.DataFrame:
    """Return OHLCV bars, using the CSV cache unless refresh=True."""
    p = _path(ticker, interval)
    if refresh or not p.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df = _download(ticker, interval)
        if df.empty:
            raise ValueError(f"no data for {ticker} {interval}")
        df.to_csv(p)
    df = pd.read_csv(p, index_col=0)
    if interval == "1h":
        df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    else:
        df.index = pd.to_datetime(df.index)
    df.index.name = "ts"
    return df.astype(float)


def fingerprint(df: pd.DataFrame) -> str:
    """Short hash of the close series -> lets the report prove which data it used."""
    return hashlib.sha256(df["Close"].round(6).to_numpy().tobytes()).hexdigest()[:12]


def refresh_all() -> None:
    for t in [TARGET, MARKET] + IPO_PEERS + THEME_PEERS:
        load(t, "1h", refresh=True)
    for t in [TARGET, MARKET] + IPO_PEERS + LOCKUP_EXTRA:
        load(t, "1d", refresh=True)


# ============================================================================ deep-dive universes
# Long-history indices (price only; see report caveats on dividends / T-bills).
INDICES = ["^GSPC", "^IXIC", "^NDX", "QQQ", "SPY"]

# Growth / high-beta stocks with daily history.  Deliberately includes names that
# collapsed (SPCE, PTON, BYND, LCID, UPST ...) to soften survivorship bias - but
# stocks that were delisted entirely are still missing (see report caveats).
GROWTH = ["AAPL", "AMZN", "NVDA", "TSLA", "NFLX", "META", "GOOGL", "MSFT", "AMD", "CRM", "ADBE",
          "SHOP", "XYZ", "ROKU", "TWLO", "MU", "AVGO", "INTU", "NOW", "PANW", "ISRG", "MELI", "BIDU",
          "BABA", "ZM", "SNOW", "PLTR", "COIN", "UBER", "ABNB", "DDOG", "CRWD", "NET", "MDB", "OKTA",
          "ETSY", "SNAP", "PINS", "LYFT", "SPOT", "TTD", "ENPH", "RKLB", "SPCE", "PTON", "BYND", "LCID",
          "RIVN", "UPST", "AFRM", "CVNA", "DOCU", "HOOD", "U", "FSLR", "SEDG", "W", "ZS", "TEAM", "WDAY"]

# IPOs (traditional, with lock-ups) and direct listings (no lock-up = placebo group).
IPO_HISTORY = ["SHOP", "ETSY", "XYZ", "TWLO", "SNAP", "ROKU", "MDB", "OKTA", "DOCU", "DBX", "ZS", "PINS",
               "ZM", "LYFT", "UBER", "CRWD", "DDOG", "BYND", "PTON", "CHWY", "NET", "SNOW", "ABNB", "DASH",
               "U", "AI", "LMND", "AFRM", "HOOD", "RIVN", "DUOL", "BMBL", "CPNG", "TOST", "GTLB", "RBRK",
               "RDDT", "ALAB", "ARM", "CART", "BIRK", "KVUE", "CAVA", "VIK", "LINE", "TEM",
               "CRWV", "CRCL", "CHYM", "FIG", "BLSH", "KLAR", "SAIL", "VG", "ETOR", "GEMI", "FIGR", "MNTN",
               "AIRO", "CBRS"]
DIRECT_LISTINGS = ["SPOT", "ASAN", "RBLX", "COIN"]

EARN_DIR = DATA_DIR / "earnings"


def load_earnings(ticker: str, refresh: bool = False) -> pd.DataFrame:
    """Earnings announcement timestamps (America/New_York) + EPS estimate/actual/surprise."""
    p = EARN_DIR / f"{ticker}.csv"
    if refresh or not p.exists():
        import yfinance as yf
        EARN_DIR.mkdir(parents=True, exist_ok=True)
        e = yf.Ticker(ticker).get_earnings_dates(limit=60)
        if e is None or e.empty:
            raise ValueError(f"no earnings dates for {ticker}")
        e = e.reset_index()
        e.columns = ["ts", "eps_est", "eps_act", "surprise_pct"][: len(e.columns)]
        e.to_csv(p, index=False)
    e = pd.read_csv(p)
    e["ts"] = pd.to_datetime(e["ts"], utc=True).dt.tz_convert(TZ)
    return e


def refresh_deep() -> None:
    import time
    bad = []
    for t in sorted(set(INDICES + GROWTH + IPO_HISTORY + DIRECT_LISTINGS)):
        try:
            load(t, "1d", refresh=True)
        except Exception as ex:          # noqa: BLE001 - report and continue
            bad.append((t, str(ex)[:60]))
    for t in GROWTH + [TARGET]:
        try:
            load_earnings(t, refresh=True)
            time.sleep(0.3)
        except Exception as ex:          # noqa: BLE001
            bad.append((t, "earnings: " + str(ex)[:60]))
    print("failed:", bad)
