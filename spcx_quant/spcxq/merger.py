"""Tesla merger watch: is the market already pricing SPCX and TSLA as one company?

    python -m spcxq.merger --refresh   # pull fresh daily bars into data/merger/
    python -m spcxq.merger             # use that cache -> results/merger.json

Uses its own cache (data/merger/) so the frozen research snapshot in data/ is untouched.

What it measures
  * Stock-specific co-movement: correlation of SPCX and TSLA returns AFTER removing
    each stock's Nasdaq-100 (QQQ) exposure.  Two stocks that merely share the market
    show ~0; a market that prices them as one future company pushes it towards 1.
  * The market-implied exchange ratio TSLA / SPCX.  Once a definitive agreement fixes a
    ratio k (SPCX shares per TSLA share), the gap between k x SPCX and TSLA is the
    deal spread: what the market charges for the risk of the deal failing.
  * Abnormal returns on each merger-news session.

When a deal is announced, fill in DEAL below (date, ratio, acquirer).  Pre-registered
hypotheses H4/H5 (preregistration/addendum_2026-12-02_tesla_merger.json) are scored by
spcxq.forward_test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import data

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "merger"
OUT = ROOT / "results" / "merger.json"
TICKERS = ["SPCX", "TSLA", "QQQ"]

# Filled in when a definitive agreement is announced, e.g.
# DEAL = {"date": "2027-01-15", "ratio": 2.95, "acquirer": "SPCX"}  (SPCX shares per TSLA share)
DEAL: dict | None = None

# Merger news.  'session' = first trading session that could react.  Dates from news
# searches (sources listed in the report); verify against primary reporting.
NEWS = [
    {"session": "2026-11-18", "label": "Musk at DealBook: SpaceX and Tesla 'probably' better together"},
    {"session": "2026-11-27", "label": "Report: deal could be announced as soon as December (Black Friday)"},
    {"session": "2026-11-30", "label": "WSJ (Sun Nov 29): near an all-stock merger, terms incl. ratio open"},
]
UPCOMING = [
    {"date": "2026-12-03", "label": "Tesla annual meeting (merger not on the ballot)"},
    {"date": "2026-12-08", "label": "SPCX main lock-up expiry: H3 now confounded by merger news"},
]


def load(t: str, refresh: bool = False) -> pd.DataFrame:
    p = CACHE / f"{t}_1d.csv"
    if refresh or not p.exists():
        import yfinance as yf
        CACHE.mkdir(parents=True, exist_ok=True)
        d = yf.download(t, interval="1d", period="2y", progress=False, auto_adjust=True, threads=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d.index = pd.DatetimeIndex(d.index).tz_localize(None)
        today = pd.Timestamp.now(tz=data.TZ)
        if today.hour < 16:                       # drop an unfinished session
            d = d[d.index < pd.Timestamp(today.date())]
        d[["Open", "High", "Low", "Close", "Volume"]].dropna().to_csv(p)
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    return d.astype(float)


def residuals(r: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Strip each stock's QQQ exposure (full-sample beta)."""
    out, betas = {}, {}
    for t in ("SPCX", "TSLA"):
        b = float(np.cov(r[t], r["QQQ"])[0, 1] / r["QQQ"].var())
        betas[t] = round(b, 3)
        out[t] = r[t] - b * r["QQQ"]
    return pd.DataFrame(out), betas


def corr_ci(x: pd.Series, y: pd.Series) -> dict:
    n = len(x)
    c = float(np.corrcoef(x, y)[0, 1])
    z, se = np.arctanh(c), 1 / np.sqrt(max(n - 3, 1))
    return {"n": n, "corr": round(c, 3), "ci": [round(float(np.tanh(z - 1.96 * se)), 3),
                                               round(float(np.tanh(z + 1.96 * se)), 3)]}


def analyse(refresh: bool = False) -> dict:
    px = pd.DataFrame({t: load(t, refresh)["Close"] for t in TICKERS}).dropna()
    r = px.pct_change().dropna()
    res, betas = residuals(r)
    sd = res.std()

    periods = [("Jun–Sep", "2026-06-12", "2026-09-30"), ("October", "2026-10-01", "2026-10-31"),
               ("November", "2026-11-01", "2026-11-30"), ("Since Dec 1", "2026-12-01", None)]
    by_period = []
    for lab, a, b in periods:
        x = res.loc[a:b]
        if len(x) >= 5:
            by_period.append({"label": lab, **corr_ci(x["SPCX"], x["TSLA"]),
                              "raw": round(float(r.loc[a:b, "SPCX"].corr(r.loc[a:b, "TSLA"])), 3)})

    roll = res["SPCX"].rolling(20).corr(res["TSLA"])
    # How much of a TSLA-specific move shows up in SPCX (regression slope), early vs late
    slope = {}
    for lab, a, b in [("Jun–Sep", "2026-06-12", "2026-09-30"), ("Oct–now", "2026-10-01", None)]:
        x = res.loc[a:b]
        s = stats.linregress(x["TSLA"], x["SPCX"])
        slope[lab] = {"slope": round(float(s.slope), 3), "p": round(float(s.pvalue), 4), "n": len(x)}

    news = []
    for e in NEWS:
        d = pd.Timestamp(e["session"])
        if d not in r.index:
            continue
        news.append({**e, "spcx": round(float(r.at[d, "SPCX"]), 4), "tsla": round(float(r.at[d, "TSLA"]), 4),
                     "qqq": round(float(r.at[d, "QQQ"]), 4),
                     "ar_spcx": round(float(res.at[d, "SPCX"]), 4), "ar_tsla": round(float(res.at[d, "TSLA"]), 4),
                     "z_spcx": round(float(res.at[d, "SPCX"] / sd["SPCX"]), 2),
                     "z_tsla": round(float(res.at[d, "TSLA"] / sd["TSLA"]), 2)})

    ratio = (px["TSLA"] / px["SPCX"]).loc["2026-06-12":]
    out = {
        "generated": pd.Timestamp.now(tz=data.TZ).strftime("%Y-%m-%d %H:%M %Z"),
        "last_session": str(px.index[-1].date()), "betas": betas,
        "resid_sd": {k: round(float(v), 4) for k, v in sd.items()},
        "by_period": by_period, "slope": slope,
        "rolling": {"dates": [d.strftime("%b %d") for d in roll.loc["2026-06-12":].index],
                    "iso": [d.strftime("%Y-%m-%d") for d in roll.loc["2026-06-12":].index],
                    "corr": [None if not np.isfinite(v) else round(float(v), 3) for v in roll.loc["2026-06-12":]],
                    "band": round(1.96 / np.sqrt(20), 3)},
        "ratio": {"dates": [d.strftime("%b %d") for d in ratio.index], "iso": [d.strftime("%Y-%m-%d") for d in ratio.index],
                  "v": [round(float(v), 4) for v in ratio], "last": round(float(ratio.iloc[-1]), 4),
                  "vol_ann": round(float(np.log(ratio).diff().std() * np.sqrt(252)), 3)},
        "news": news, "upcoming": UPCOMING, "deal": DEAL,
        "prices": {"spcx": round(float(px["SPCX"].iloc[-1]), 2), "tsla": round(float(px["TSLA"].iloc[-1]), 2)},
    }
    if DEAL:
        k = DEAL["ratio"]
        spread = (k * px["SPCX"] / px["TSLA"] - 1).loc[DEAL["date"]:]
        out["spread"] = {"dates": [d.strftime("%b %d") for d in spread.index], "v": [round(float(v), 4) for v in spread]}
    return out


def main(refresh: bool = False):
    res = analyse(refresh)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("last_session", "betas", "by_period", "slope", "news")}, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    main(ap.parse_args().refresh)
