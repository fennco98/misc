"""Score the frozen pre-registered hypotheses on data that arrived AFTER registration.

    python -m spcxq.forward_test            # cached data
    python -m spcxq.forward_test --refresh  # pull new bars first (do this monthly)

It refuses to run if preregistration/spcx_forward_tests_v1.json no longer matches the
SHA-256 recorded at registration: editing a hypothesis after seeing data is the
exact mistake pre-registration exists to prevent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt
from . import data
from .deep import close, zscore_trades
from .strategies import zscore_reversion

ROOT = Path(__file__).resolve().parent.parent
REG = ROOT / "preregistration" / "spcx_forward_tests_v1.json"
SUMS = ROOT / "preregistration" / "SHA256SUMS"
COST = 5.0


ADD = ROOT / "preregistration" / "addendum_2026-12-02_tesla_merger.json"


def verify() -> dict:
    """Every file listed in SHA256SUMS must still hash to its recorded value."""
    for line in SUMS.read_text().splitlines():
        recorded, name = line.split()
        f = ROOT / name if (ROOT / name).exists() else ROOT / "preregistration" / Path(name).name
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        if digest != recorded:
            raise SystemExit(f"{f.name} was modified after registration ({digest} != {recorded}). "
                             "Register a new file with a new window instead.")
    return json.loads(REG.read_text())


def week_cluster_p(x: np.ndarray, weeks: np.ndarray, reps=2000, seed=0) -> float:
    rng = np.random.default_rng(seed)
    keys, inv = np.unique(weeks, return_inverse=True)
    s, c = np.bincount(inv, weights=x), np.bincount(inv)
    bs = np.array([s[p].sum() / c[p].sum() for p in (rng.integers(0, len(keys), len(keys)) for _ in range(reps))])
    return float((bs <= 0).mean())


def h1(start, end) -> dict:
    q = close("QQQ").pct_change()
    rows = []
    for t in data.GROWTH:
        px = close(t)
        r = px.pct_change()
        m = q.reindex(px.index).fillna(0)
        beta = (r.rolling(252, min_periods=120).cov(m) / m.rolling(252, min_periods=120).var()).clip(0.3, 3).shift(1)
        ar = (r - beta.fillna(1) * m).fillna(0).cumsum().to_numpy()
        idx = px.index
        for i, j, _ in zscore_trades(px):
            if start <= idx[i] <= end:
                rows.append({"t": t, "entry": idx[i], "exit": idx[j], "car": ar[j] - ar[i] - 2 * COST / 1e4})
    if len(rows) < 5:
        return {"status": "waiting", "closed_trades": len(rows)}
    T = pd.DataFrame(rows)
    p = week_cluster_p(T["car"].to_numpy(), T["entry"].dt.strftime("%G-%V").to_numpy())
    return {"status": "PASS" if p < 0.05 and T["car"].mean() > 0 else "not passed (yet)",
            "closed_trades": len(T), "mean_car": round(float(T["car"].mean()), 4), "p_one_sided": round(p, 4)}


def h1b(start, end) -> dict:
    s = data.load("SPCX", "1h")
    q = data.load("QQQ", "1h")["Close"]
    pos = zscore_reversion(s, q, 140, 2.0)
    held = pos.shift(1).fillna(0)
    r = bt.run(pos, s["Close"], COST)
    w = (r.index >= start.tz_localize(data.TZ)) & (r.index <= (end + pd.Timedelta(days=1)).tz_localize(data.TZ))
    entries = int(((held > 0) & (held.shift(1) == 0))[w].sum())
    if w.sum() < 7:
        return {"status": "waiting", "bars": int(w.sum())}
    bh = s["Close"].pct_change().fillna(0)[w]
    return {"status": "descriptive", "bars": int(w.sum()), "entries": entries,
            "sharpe": round(bt.sharpe(r[w]), 2), "bh_sharpe": round(bt.sharpe(bh), 2)}


def h2(start, end) -> dict:
    from .deep import filter_backtest, tbill_daily
    cash, qqq = tbill_daily(), close("QQQ")
    imp = []
    for t in data.GROWTH + ["SPCX"]:
        px = close(t)
        rf, _ = filter_backtest(px, qqq, 200, cash)
        rb = px.pct_change().fillna(0)
        rf, rb = rf.loc[start:end], rb.loc[start:end]
        if len(rb) < 5:
            return {"status": "waiting", "days": len(rb)}
        dd = lambda x: float((bt.equity(x) / bt.equity(x).cummax() - 1).min())
        imp.append((t, dd(rf) - dd(rb)))
    med = float(np.median([v for t, v in imp if t != "SPCX"]))
    return {"status": "PASS" if med > 0 else "not passed (yet)", "days": len(rb),
            "median_dd_improvement": round(med, 4), "spcx_dd_improvement": round(dict(imp)["SPCX"], 4)}


def h3() -> dict:
    d = data.load("SPCX", "1d")
    q = close("QQQ")
    day0 = pd.Timestamp("2026-12-08")
    if day0 not in d.index or d.index.get_loc(day0) + 5 >= len(d):
        return {"status": "waiting for day +5 after 2026-12-08"}
    r, m = d["Close"].pct_change(), q.pct_change().reindex(d.index)
    est = slice(None, "2026-11-30")
    beta = float(np.cov(r.loc[est].dropna(), m.loc[est].reindex(r.loc[est].dropna().index))[0, 1] / m.loc[est].var())
    ar = r - beta * m
    sd = float(ar.loc[est].std())
    i = d.index.get_loc(day0)
    car = float(ar.iloc[i - 5: i + 6].sum())
    vol = float(d["Volume"].iloc[i: i + 3].mean() / d["Volume"].iloc[i - 40: i - 10].median())
    ok = abs(car) < 2 * sd * np.sqrt(11) and vol > 1.5
    out = {"status": "PASS (prediction held)" if ok else "prediction failed", "car": round(car, 4),
           "threshold": round(2 * sd * np.sqrt(11), 4), "volume_ratio": round(vol, 2)}
    # Addendum 1: descriptive version that also strips TSLA-specific moves
    from .merger import DEAL
    t = close("TSLA").pct_change().reindex(d.index)
    bt_ = float(np.cov(t.loc[est].dropna(), m.loc[est].reindex(t.loc[est].dropna().index))[0, 1] / m.loc[est].var())
    rt = t - bt_ * m
    w = slice("2026-10-01", "2026-11-30")
    k = float(np.polyfit(rt.loc[w].dropna(), ar.loc[w].reindex(rt.loc[w].dropna().index), 1)[0])
    out["car_ex_tsla"] = round(float((ar - k * rt).iloc[i - 5: i + 6].sum()), 4)
    if DEAL and pd.Timestamp("2026-12-01") <= pd.Timestamp(DEAL["date"]) <= pd.Timestamp("2026-12-15"):
        out["status"] = "uninterpretable (merger agreement announced Dec 1-15; see addendum 1)"
    return out


def _merger_resid():
    from .merger import load as mload
    px = pd.DataFrame({t: mload(t)["Close"] for t in ("SPCX", "TSLA", "QQQ")}).dropna()
    r = px.pct_change().dropna()
    est = r.loc["2026-06-12":"2026-11-30"]
    res = {}
    for t in ("SPCX", "TSLA"):
        b = float(np.cov(est[t], est["QQQ"])[0, 1] / est["QQQ"].var())
        res[t] = r[t] - b * r["QQQ"]
    return pd.DataFrame(res)


def h4() -> dict:
    from .merger import DEAL
    if not DEAL:
        return {"status": "waiting (no definitive agreement)"}
    res = _merger_resid()
    d0 = res.index[res.index >= pd.Timestamp(DEAL["date"])]
    if len(d0) < 2:
        return {"status": "waiting for session +1"}
    i = res.index.get_loc(d0[0])
    a_s, a_t = float(res["SPCX"].iloc[i: i + 2].sum()), float(res["TSLA"].iloc[i: i + 2].sum())
    want = (-1, 1) if DEAL.get("acquirer", "SPCX") == "SPCX" else (1, -1)
    ok = np.sign(a_s) == want[0] and np.sign(a_t) == want[1]
    return {"status": "PASS (signs as predicted)" if ok else "prediction failed",
            "ar_spcx_2d": round(a_s, 4), "ar_tsla_2d": round(a_t, 4)}


def h5() -> dict:
    from .merger import DEAL
    res = _merger_resid().loc["2026-12-01":"2027-05-31"]
    if DEAL:
        res = res.loc[: pd.Timestamp(DEAL["date"]) - pd.Timedelta(days=1)]
    n = len(res)
    if n < 20:
        return {"status": "waiting", "sessions": n}
    c = float(np.corrcoef(res["SPCX"], res["TSLA"])[0, 1])
    z, se = np.arctanh(c), 1 / np.sqrt(n - 3)
    return {"status": "PASS" if c > 0.3 else "not passed", "sessions": n, "corr": round(c, 3),
            "ci": [round(float(np.tanh(z - 1.96 * se)), 3), round(float(np.tanh(z + 1.96 * se)), 3)]}


def main(refresh=False):
    reg = verify()
    if refresh:
        for t in data.GROWTH + ["SPCX", "QQQ", "^IRX"]:
            data.load(t, "1d", refresh=True)
        data.load("SPCX", "1h", refresh=True)
        data.load("QQQ", "1h", refresh=True)
        from .merger import load as mload
        for t in ("SPCX", "TSLA", "QQQ"):
            mload(t, refresh=True)
    start, end = (pd.Timestamp(reg["window"][k]) for k in ("start", "end"))
    res = {"registration": reg["id"], "sha256_ok": True, "window": reg["window"],
           "H1": h1(start, end), "H1b": h1b(start, end), "H2": h2(start, end), "H3": h3(),
           "H4": h4(), "H5": h5()}
    print(json.dumps(res, indent=1, default=str))
    (ROOT / "results" / "forward_test.json").write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    main(ap.parse_args().refresh)
