"""Deep dives on the three ideas the first study flagged as worth pursuing.

    python -m spcxq.deep          # writes results/deep.json (uses cached data)

A. MARKET TREND FILTER  - hold a stock only while the market index is above its
   N-day moving average.  Tested on ~100 years of index data and on ~60 growth
   stocks since 2010, with the right unit of evidence (one shared timing signal,
   so one time series, not 60 independent samples).
B. MEAN REVERSION AFTER SHARP DROPS - the SPCX z-score rule translated to daily bars
   and run on every growth stock since 2010; placebo-controlled; regime split;
   power analysis for "judge it on the next 6 months"; frozen pre-registration.
C. EVENTS - lock-up expiries (60 IPOs + direct-listing placebo), earnings (60 stocks x
   ~12 years), index inclusion (SPCX's own Nasdaq-100 fast entry), and every SPCX
   event since listing (Starship flights, earnings, lock-up tranches).

All signals are evaluated at a daily close and traded at the next close (or later):
nothing here needs sub-hourly execution.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import backtest as bt
from . import data
from .validation import holm

OUT = Path(__file__).resolve().parent.parent / "results" / "deep.json"
D = 252
COST = 5.0
RNG = np.random.default_rng(7)


# ============================================================================ helpers
def r4(x, nd=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if np.isfinite(x) else None


def arr(a, nd=4):
    return [r4(x, nd) for x in np.asarray(a, float)]


def close(t: str) -> pd.Series:
    return data.load(t, "1d")["Close"]


def metrics(r: pd.Series) -> dict:
    m = bt.metrics(r, periods=D)
    return {"sharpe": r4(m.sharpe, 3), "cagr": r4(m.ann_return), "vol": r4(m.ann_vol),
            "maxdd": r4(m.max_drawdown), "total": r4(m.total_return)}


def stationary_idx(n: int, mean_block: int, rng) -> np.ndarray:
    """Vectorised stationary-bootstrap index (Politis & Romano 1994)."""
    k = int(n / mean_block * 3) + 10
    lens = rng.geometric(1 / mean_block, size=k)
    starts = rng.integers(0, n, size=k)
    idx = np.concatenate([(s + np.arange(l)) % n for s, l in zip(starts, lens)])
    while len(idx) < n:
        idx = np.concatenate([idx, (rng.integers(n) + np.arange(rng.geometric(1 / mean_block))) % n])
    return idx[:n]


def boot_sharpe_diff(a: np.ndarray, b: np.ndarray, reps=1000, block=63) -> dict:
    """CI for Sharpe(a) - Sharpe(b), resampling whole quarters so bear markets stay intact."""
    n = len(a)
    out = np.empty(reps)
    for k in range(reps):
        ix = stationary_idx(n, block, RNG)
        out[k] = bt.sharpe(a[ix], D) - bt.sharpe(b[ix], D)
    return {"diff": r4(bt.sharpe(a, D) - bt.sharpe(b, D), 3), "ci": arr(np.percentile(out, [2.5, 97.5]), 3),
            "p_le_0": r4((out <= 0).mean(), 3)}


def cluster_boot_mean(x: np.ndarray, clusters: np.ndarray, reps=2000) -> dict:
    """Mean with a CI that resamples whole clusters (e.g. calendar months), because events
    that happen in the same crash are not independent evidence."""
    x = np.asarray(x, float)
    keys, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=x)
    cnts = np.bincount(inv)
    g = len(keys)
    bs = np.empty(reps)
    for k in range(reps):
        pick = RNG.integers(0, g, g)
        bs[k] = sums[pick].sum() / cnts[pick].sum()
    return {"mean": r4(x.mean(), 5), "ci": arr(np.percentile(bs, [2.5, 97.5]), 5),
            "p_le_0": r4((bs <= 0).mean(), 4), "n": int(len(x)), "clusters": int(g),
            "naive_t": r4(stats.ttest_1samp(x, 0).statistic, 2)}


def tbill_daily() -> pd.Series:
    """13-week T-bill yield (^IRX, %) -> daily return earned when a strategy sits in cash."""
    y = close("^IRX") / 100
    return (y / D).rename("cash")


def filter_backtest(px: pd.Series, sig_px: pd.Series, n: int, cash: pd.Series | None = None,
                    cost=COST) -> tuple[pd.Series, pd.Series]:
    """Long px while sig_px > its n-day SMA (decided at close t, earns day t+1); cash otherwise."""
    sig = sig_px.reindex(px.index).ffill()
    sma = sig_px.rolling(n, min_periods=n).mean().reindex(px.index).ffill()
    pos = (sig > sma).astype(float).where(sma.notna(), np.nan)
    r = bt.run(pos.fillna(0), px, cost)
    if cash is not None:
        held = pos.shift(1).fillna(0)
        r = r + (1 - held) * cash.reindex(px.index).ffill().fillna(0)
    return r, pos


# ============================================================================ A. market filter
def part_a() -> dict:
    out = {}
    cash = tbill_daily()
    # --- A1: indices, ~100 years, price-only, no cash (omissions roughly cancel; see report)
    idx = {}
    for t, start in [("^GSPC", "1928-01-01"), ("^IXIC", "1972-01-01"), ("^NDX", "1986-06-01")]:
        px = close(t)
        rows = {}
        for n in [50, 100, 150, 200, 250]:
            r, pos = filter_backtest(px, px, n)
            r = r.loc[start:]
            bh = px.pct_change().fillna(0).loc[start:]
            held = pos.shift(1).loc[start:]
            switches = held.diff().abs().sum() / (len(held) / D)
            rows[n] = {"filter": metrics(r), "bh": metrics(bh), "time_in": r4(held.mean(), 3),
                       "switches_per_year": r4(switches, 2)}
        # equity (month-end) for n=200
        r200, pos200 = filter_backtest(px, px, 200)
        r200 = r200.loc[start:]
        bh = px.pct_change().fillna(0).loc[start:]
        eqf, eqb = bt.equity(r200).resample("ME").last(), bt.equity(bh).resample("ME").last()
        # decades
        dec = []
        for d0 in range(int(start[:4]) // 10 * 10, 2030, 10):
            a, b = r200.loc[f"{d0}":f"{d0 + 9}"], bh.loc[f"{d0}":f"{d0 + 9}"]
            if len(a) < 400:
                continue
            ma, mb = metrics(a), metrics(b)
            dec.append({"decade": f"{d0}s", "sr_f": ma["sharpe"], "sr_b": mb["sharpe"], "dd_f": ma["maxdd"],
                        "dd_b": mb["maxdd"], "cagr_f": ma["cagr"], "cagr_b": mb["cagr"]})
        # out-of-sample relative to the rule's publication
        oos = {}
        for lab, s0 in [("since_siegel_1994", "1995-01-01"), ("since_faber_2007", "2007-06-01")]:
            a, b = r200.loc[s0:], bh.loc[s0:]
            oos[lab] = {"filter": metrics(a), "bh": metrics(b),
                        "boot": boot_sharpe_diff(a.to_numpy(), b.to_numpy(), reps=600)}
        full_boot = boot_sharpe_diff(r200.to_numpy(), bh.to_numpy(), reps=600)
        idx[t] = {"grid": rows, "dates": [d.strftime("%Y-%m") for d in eqf.index],
                  "eq_f": arr(np.log10(eqf.to_numpy()), 3), "eq_b": arr(np.log10(eqb.to_numpy()), 3),
                  "decades": dec, "oos": oos, "boot": full_boot, "start": start}
    out["indices"] = idx

    # --- A2: growth universe since 2010, QQQ filter vs own filter vs buy & hold (total return + T-bills)
    qqq = close("QQQ")
    start = "2010-01-01"
    per, R_bh, R_f, R_own = [], {}, {}, {}
    for t in data.GROWTH:
        px = close(t)
        px = px.loc[px.index >= pd.Timestamp(start) - pd.Timedelta(days=400)]
        if len(px) < 260 + 200:
            continue
        first = px.index[200]                       # need 200 days for its own SMA
        rf, _ = filter_backtest(px, qqq, 200, cash)
        ro, _ = filter_backtest(px, px, 200, cash)
        rb = px.pct_change().fillna(0)
        sl = slice(max(first, pd.Timestamp(start)), None)
        rf, ro, rb = rf.loc[sl], ro.loc[sl], rb.loc[sl]
        rq = qqq.pct_change().reindex(rb.index).fillna(0)
        beta = float(np.cov(rb, rq)[0, 1] / rq.var())
        mf, mo, mb = metrics(rf), metrics(ro), metrics(rb)
        per.append({"t": t, "start": str(rb.index[0].date()), "beta": r4(beta, 2), "bh": mb, "qqq_f": mf,
                    "own_f": mo, "d_sr": r4(mf["sharpe"] - mb["sharpe"], 3), "d_sr_own": r4(mo["sharpe"] - mb["sharpe"], 3),
                    "d_dd": r4(mf["maxdd"] - mb["maxdd"], 3)})
        R_bh[t], R_f[t], R_own[t] = rb, rf, ro
    P = pd.DataFrame(per)
    slope, icpt, rr, p_slope, _ = stats.linregress(P["beta"], P["d_sr"])
    # The honest test: one equal-weight portfolio = one time series (the QQQ signal is shared)
    bh_p = pd.DataFrame(R_bh).mean(axis=1)
    f_p = pd.DataFrame(R_f).mean(axis=1)
    own_p = pd.DataFrame(R_own).mean(axis=1)
    naive_t = stats.ttest_1samp(P["d_sr"], 0)
    eq = pd.DataFrame({"bh": bt.equity(bh_p), "f": bt.equity(f_p), "own": bt.equity(own_p)}).resample("ME").last()
    grid = []
    for n in [50, 100, 150, 200, 250]:
        rs = {t: filter_backtest(close(t).loc[R_bh[t].index[0] - pd.Timedelta(days=400):], qqq, n, cash)[0].loc[R_bh[t].index]
              for t in R_bh}
        fp = pd.DataFrame(rs).mean(axis=1)
        grid.append({"n": n, "d_sr_port": r4(bt.sharpe(fp, D) - bt.sharpe(bh_p, D), 3),
                     "d_sr_ndx": r4(idx["^NDX"]["grid"][n]["filter"]["sharpe"] - idx["^NDX"]["grid"][n]["bh"]["sharpe"], 3),
                     "d_sr_spx": r4(idx["^GSPC"]["grid"][n]["filter"]["sharpe"] - idx["^GSPC"]["grid"][n]["bh"]["sharpe"], 3)})
    out["universe"] = {
        "n": len(P), "rows": P.to_dict("records"),
        "wins_sr": int((P["d_sr"] > 0).sum()), "wins_dd": int((P["d_dd"] > 0).sum()),
        "median_d_sr": r4(P["d_sr"].median(), 3), "median_d_sr_own": r4(P["d_sr_own"].median(), 3),
        "median_dd_bh": r4(P["bh"].apply(lambda m: m["maxdd"]).median(), 3),
        "median_dd_f": r4(P["qqq_f"].apply(lambda m: m["maxdd"]).median(), 3),
        "beta_slope": r4(slope, 3), "beta_slope_p": r4(p_slope, 4), "beta_r": r4(rr, 3),
        "naive_t": r4(naive_t.statistic, 2), "naive_p": r4(naive_t.pvalue, 6),
        "port": {"bh": metrics(bh_p), "f": metrics(f_p), "own": metrics(own_p),
                 "boot": boot_sharpe_diff(f_p.to_numpy(), bh_p.to_numpy(), reps=800),
                 "boot_own": boot_sharpe_diff(own_p.to_numpy(), bh_p.to_numpy(), reps=800)},
        "eq": {"dates": [d.strftime("%Y-%m") for d in eq.index], "bh": arr(eq["bh"], 3), "f": arr(eq["f"], 3),
               "own": arr(eq["own"], 3)},
        "grid": grid, "start": str(bh_p.index[0].date()), "end": str(bh_p.index[-1].date()),
    }

    # --- A3: today's reading for SPCX
    q = qqq
    sma = q.rolling(200).mean()
    above = q > sma
    last_cross = above.ne(above.shift()).loc[lambda s: s].index[-1]
    spcx = close("SPCX")
    st = above.reindex(spcx.index)
    out["now"] = {"date": str(q.index[-1].date()), "qqq": r4(q.iloc[-1], 2), "sma200": r4(sma.iloc[-1], 2),
                  "dist": r4(q.iloc[-1] / sma.iloc[-1] - 1), "above": bool(above.iloc[-1]),
                  "since": str(last_cross.date()),
                  "spcx_days_in": int(st.sum()), "spcx_days": int(len(st)),
                  "spcx_path": {"dates": [d.strftime("%b %d") for d in spcx.index], "close": arr(spcx, 2),
                                "on": [int(x) for x in st.fillna(False)],
                                "qqq_gap": arr((q / sma - 1).reindex(spcx.index), 4)}}
    return out


# ============================================================================ B. mean reversion
def zscore_trades(px: pd.Series, lookback=20, entry=2.0) -> list[tuple]:
    z = (px - px.rolling(lookback).mean()) / px.rolling(lookback).std()
    zz = z.to_numpy()
    trades, i, n = [], 0, len(zz)
    while i < n:
        if np.isfinite(zz[i]) and zz[i] < -entry:
            j = i + 1
            while j < n and not (np.isfinite(zz[j]) and zz[j] > 0):
                j += 1
            if j >= n:
                break                    # open trade at the end: not counted
            trades.append((i, j, float(zz[i])))
            i = j + 1
        else:
            i += 1
    return trades


def part_b() -> dict:
    qqq = close("QQQ")
    q_sma = qqq.rolling(200).mean()
    rq = qqq.pct_change()
    rows = []
    for t in data.GROWTH:
        px = close(t)
        px = px.loc["2009-06-01":]
        if len(px) < 300:
            continue
        r = px.pct_change()
        rqa = rq.reindex(px.index).fillna(0)
        beta = (r.rolling(252, min_periods=120).cov(rqa) / rqa.rolling(252, min_periods=120).var()).clip(0.3, 3)
        ar = (r - beta.shift(1) * rqa).fillna(0)       # daily abnormal return, beta known at t-1
        arc = ar.cumsum().to_numpy()
        rc = np.log1p(r.fillna(0)).cumsum().to_numpy()
        idx = px.index
        valid = np.where(beta.notna().to_numpy())[0]
        trades = zscore_trades(px)
        for i, j, z0 in trades:
            if idx[i] < pd.Timestamp("2010-01-01") or not np.isfinite(beta.iloc[i]):
                continue
            hold = j - i
            # trade enters at close i, exits at close j: earns days i+1..j
            car = arc[j] - arc[i]
            ret = np.expm1(rc[j] - rc[i]) - 2 * COST / 1e4
            # placebo: same stock, same holding length, 20 random valid start days
            cand = valid[(valid > 260) & (valid < len(idx) - hold - 1)]
            pick = RNG.choice(cand, size=min(20, len(cand)), replace=False)
            plc = float(np.mean(arc[pick + hold] - arc[pick]))
            regime = bool(qqq.reindex([idx[i]]).iloc[0] > q_sma.reindex([idx[i]]).iloc[0])
            rows.append({"t": t, "d": idx[i], "hold": hold, "car": car - 2 * COST / 1e4, "ret": ret,
                         "placebo": plc, "z": z0, "up": regime})
    T = pd.DataFrame(rows)
    T["excess"] = T["car"] - T["placebo"]
    T["month"] = T["d"].dt.strftime("%Y-%m")
    T["year"] = T["d"].dt.year

    def summ(sub):
        return {"car": cluster_boot_mean(sub["car"].to_numpy(), sub["month"].to_numpy()),
                "excess": cluster_boot_mean(sub["excess"].to_numpy(), sub["month"].to_numpy()),
                "hit": r4((sub["car"] > 0).mean(), 3), "hold_med": r4(sub["hold"].median(), 1),
                "ret_mean": r4(sub["ret"].mean(), 4)}

    out = {"n_trades": len(T), "n_stocks": int(T["t"].nunique()), "all": summ(T),
           "early": summ(T[T["year"] <= 2017]), "late": summ(T[T["year"] >= 2018]),
           "up": summ(T[T["up"]]), "down": summ(T[~T["up"]]),
           "deep": summ(T[T["z"] < -2.5]), "shallow": summ(T[T["z"] >= -2.5])}
    by_year = []
    for y, g in T.groupby("year"):
        by_year.append({"y": int(y), "n": len(g), "car": r4(g["car"].mean(), 4), "excess": r4(g["excess"].mean(), 4)})
    out["by_year"] = by_year
    c, e = np.histogram(T["car"].clip(-0.4, 0.4), bins=32)
    out["hist"] = {"edges": arr(e, 3), "counts": c.tolist()}
    out["hold_hist"] = np.bincount(np.minimum(T["hold"], 40)).tolist()

    # --- power analysis: how long until "judge it on the next 6 months" can say anything?
    vol_u = np.median([close(t).pct_change().loc["2010":].std() * np.sqrt(D) for t in T["t"].unique()])
    vol_s = close("SPCX").pct_change().std() * np.sqrt(D)
    sd_u = float(T["car"].std())                       # per-trade abnormal-return st. dev., universe
    sd_s = sd_u * vol_s / vol_u                        # scaled to SPCX's volatility
    per_year_stock = len(T) / sum((close(t).loc["2010":].shape[0] / D) for t in T["t"].unique())
    spcx_per_year = 6.5                                # hourly rule fired 3 times in ~5.5 months
    n_stocks = int(T["t"].nunique())

    def power(eff, sd, n):
        if n < 2:
            return 0.05
        nc = eff / (sd / np.sqrt(n))
        return float(1 - stats.nct.cdf(stats.t.ppf(0.95, n - 1), n - 1, nc))

    curves = []
    for eff in (0.02, 0.05, 0.127):
        for who, sd, rate in (("SPCX only", sd_s, spcx_per_year), ("60-stock universe", sd_u, per_year_stock * n_stocks)):
            pts = [{"months": m, "trades": r4(rate * m / 12, 1), "power": r4(power(eff, sd, rate * m / 12), 3)}
                   for m in (3, 6, 12, 24, 36, 60, 120)]
            need = (stats.norm.ppf(0.95) + stats.norm.ppf(0.8)) ** 2 * (sd / eff) ** 2
            curves.append({"effect": eff, "who": who, "pts": pts, "trades_80": r4(need, 0),
                           "months_80": r4(need / rate * 12, 1)})
    out["power"] = {"vol_universe": r4(vol_u, 3), "vol_spcx": r4(vol_s, 3), "sd_trade_universe": r4(sd_u, 4),
                    "sd_trade_spcx": r4(sd_s, 4), "trades_per_stock_year": r4(per_year_stock, 2),
                    "spcx_trades_per_year": spcx_per_year, "curves": curves}
    out["universe_trades_6m"] = r4(per_year_stock * 0.5 * n_stocks, 0)
    return out


# ============================================================================ C. events
def abnormal(px: pd.Series, mkt: pd.Series, est: slice | None = None) -> tuple[pd.Series, float]:
    r = px.pct_change()
    m = mkt.pct_change().reindex(px.index)
    e = (r.iloc[est] if est is not None else r).dropna()
    me = m.reindex(e.index)
    beta = float(np.cov(e, me)[0, 1] / me.var()) if len(e) > 20 else 1.0
    return (r - beta * m), beta


def part_c_lockup() -> dict:
    qqq = close("QQQ")
    win = np.arange(-10, 11)

    def study(tickers, label):
        paths, rows, vols = [], [], []
        for t in tickers:
            d = data.load(t, "1d")
            if len(d) < 200:
                continue
            ipo = d.index[0]
            after = d.index[d.index >= ipo + pd.Timedelta(days=180)]
            if len(after) == 0:
                continue
            i0 = d.index.get_loc(after[0])
            if i0 + 10 >= len(d):
                continue
            ar, beta = abnormal(d["Close"], qqq, slice(20, 150))
            a = ar.iloc[i0 - 10: i0 + 11].to_numpy()
            car = np.cumsum(a) - np.cumsum(a)[9]
            v = d["Volume"]
            base = v.iloc[i0 - 40: i0 - 10].median()
            av = np.log((v.iloc[i0 - 10: i0 + 11] / base).to_numpy())
            paths.append(car)
            vols.append(av)
            rows.append({"t": t, "ipo": str(ipo.date()), "day0": str(after[0].date()), "beta": r4(beta, 2),
                         "car_m5_p5": r4(a[5:16].sum()), "car_0_p5": r4(a[10:16].sum()),
                         "car_m10_m1": r4(a[:10].sum()), "vol_0_2": r4(np.exp(av[10:13].mean()), 2),
                         "era": "2020+" if ipo.year >= 2020 else "pre-2020"})
        P, V = np.array(paths), np.array(vols)
        x = np.array([r["car_m5_p5"] for r in rows])
        se = P.std(0, ddof=1) / np.sqrt(len(P))
        res = {"label": label, "n": len(rows), "rows": rows, "days": win.tolist(),
               "mean": arr(P.mean(0)), "lo": arr(P.mean(0) - 1.96 * se), "hi": arr(P.mean(0) + 1.96 * se),
               "vol": arr(np.exp(V.mean(0)), 3), "mean_m5_p5": r4(x.mean()), "median_m5_p5": r4(np.median(x)),
               "p_m5_p5": r4(stats.ttest_1samp(x, 0).pvalue, 3) if len(x) > 2 else None,
               "neg_share": r4((x < 0).mean(), 3),
               "vol_spike": r4(np.exp(V[:, 10:13].mean()), 2)}
        for era in ("pre-2020", "2020+"):
            xe = np.array([r["car_m5_p5"] for r in rows if r["era"] == era])
            if len(xe) > 2:
                ve = np.array([r["vol_0_2"] for r in rows if r["era"] == era])
                pe = P[[r["era"] == era for r in rows]]
                res[era] = {"n": len(xe), "mean": r4(xe.mean()), "p": r4(stats.ttest_1samp(xe, 0).pvalue, 3),
                            "vol": r4(np.median(ve), 2), "path": arr(pe.mean(0))}
        return res

    return {"ipo": study(data.IPO_HISTORY, "IPOs"), "direct": study(data.DIRECT_LISTINGS, "Direct listings")}


def part_c_earnings() -> dict:
    qqq = close("QQQ")
    rq = qqq.pct_change()
    ev = []
    risk = []
    for t in data.GROWTH:
        try:
            E = data.load_earnings(t)
        except Exception:                               # noqa: BLE001
            continue
        px = close(t)
        r = px.pct_change()
        m = rq.reindex(px.index)
        beta = (r.rolling(252, min_periods=120).cov(m) / m.rolling(252, min_periods=120).var()).clip(0.3, 3).shift(1)
        ar = (r - beta.fillna(1.0) * m).dropna()
        idx = ar.index
        A = ar.to_numpy()
        is_e = np.zeros(len(idx), bool)
        for _, e in E.dropna(subset=["eps_act"]).iterrows():
            ts = e["ts"]
            day = pd.Timestamp(ts.date())
            # after-close (>=16:00) reports react the next session; else same day
            pos = idx.searchsorted(day + pd.Timedelta(days=1) if ts.hour >= 16 else day)
            if pos < 260 or pos + 22 >= len(idx):
                continue
            # 2-day reaction window [0,+1] is robust to occasional timestamp errors
            react = A[pos] + A[pos + 1]
            drift = A[pos + 2: pos + 22].sum()          # enter at close of day +1, hold 20 days
            pre = A[pos - 5: pos].sum()
            is_e[pos: pos + 2] = True
            ev.append({"t": t, "d": idx[pos], "react": react, "drift": drift, "pre": pre,
                       "surprise": float(e["surprise_pct"]) if pd.notna(e["surprise_pct"]) else np.nan})
        mine = [x["react"] for x in ev if x["t"] == t]
        if mine:
            two = A[260:-1] + A[261:]                       # every 2-day window
            mask = ~(is_e[260:-1] | is_e[261:])
            risk.append({"t": t, "ratio": float(np.mean(np.abs(mine)) / np.mean(np.abs(two[mask]))),
                         "base2d": float(np.mean(two[mask]))})
    X = pd.DataFrame(ev)
    X["q"] = X["d"].dt.to_period("Q").astype(str)
    X["year"] = X["d"].dt.year
    up, dn = X[X["react"] > 0], X[X["react"] <= 0]
    s_up, s_dn = X[X["surprise"] > 0], X[X["surprise"] <= 0]

    def ls(a, b):
        # long-short spread with quarter-clustered bootstrap
        qs = sorted(set(a["q"]) | set(b["q"]))
        ga = a.groupby("q")["drift"].agg(["sum", "count"]).reindex(qs).fillna(0)
        gb = b.groupby("q")["drift"].agg(["sum", "count"]).reindex(qs).fillna(0)
        bs = []
        for _ in range(2000):
            pk = RNG.integers(0, len(qs), len(qs))
            sa, ca = ga["sum"].to_numpy()[pk].sum(), ga["count"].to_numpy()[pk].sum()
            sb, cb = gb["sum"].to_numpy()[pk].sum(), gb["count"].to_numpy()[pk].sum()
            bs.append(sa / ca - sb / cb)
        bs = np.array(bs)
        return {"spread": r4(a["drift"].mean() - b["drift"].mean()), "ci": arr(np.percentile(bs, [2.5, 97.5])),
                "p_le_0": r4((bs <= 0).mean(), 4), "n_a": len(a), "n_b": len(b),
                "mean_a": r4(a["drift"].mean()), "mean_b": r4(b["drift"].mean())}

    # deciles of reaction -> mean drift (the picture)
    X["dec"] = pd.qcut(X["react"], 10, labels=False)
    dec = X.groupby("dec").agg(react=("react", "mean"), drift=("drift", "mean"), n=("drift", "size")).reset_index()
    out = {"n_events": len(X), "n_stocks": int(X["t"].nunique()),
           "first": str(X["d"].min().date()), "last": str(X["d"].max().date()),
           "react_sign": ls(up, dn), "surprise_sign": ls(s_up.dropna(subset=["surprise"]), s_dn.dropna(subset=["surprise"])),
           "react_sign_early": ls(up[up["year"] <= 2019], dn[dn["year"] <= 2019]),
           "react_sign_late": ls(up[up["year"] >= 2020], dn[dn["year"] >= 2020]),
           "deciles": [{"react": r4(a), "drift": r4(b), "n": int(c)} for a, b, c in dec[["react", "drift", "n"]].to_numpy()],
           "mean_react": cluster_boot_mean(X["react"].to_numpy(), X["q"].to_numpy()),
           "mean_pre": cluster_boot_mean(X["pre"].to_numpy(), X["q"].to_numpy()),
           "mean_react_early": cluster_boot_mean(X.loc[X["year"] <= 2019, "react"].to_numpy(), X.loc[X["year"] <= 2019, "q"].to_numpy()),
           "mean_react_late": cluster_boot_mean(X.loc[X["year"] >= 2020, "react"].to_numpy(), X.loc[X["year"] >= 2020, "q"].to_numpy()),
           "risk_ratio_median": r4(np.nanmedian([r["ratio"] for r in risk]), 2),
           "baseline_2d": r4(np.nanmean([r["base2d"] for r in risk]), 5),
           "abs_react_median": r4(X["react"].abs().median(), 4)}
    return out


# SPCX events since listing.  Dates from news searches (see report sources); 'when'
# is the session in which the market could first react.
SPCX_EVENTS = [
    {"date": "2026-06-29", "label": "Nasdaq-100 inclusion announced (Jun 26, after close)", "kind": "index"},
    {"date": "2026-07-07", "label": "Nasdaq-100 inclusion effective", "kind": "index"},
    {"date": "2026-07-16", "label": "Starship flight scrubbed", "kind": "launch"},
    {"date": "2026-07-24", "label": "Starship Flight 13 (partial: relight + booster issues)", "kind": "launch"},
    {"date": "2026-08-05", "label": "Q2 earnings (Aug 4, after close)", "kind": "earnings"},
    {"date": "2026-08-06", "label": "First lock-up tranche (up to 20%)", "kind": "lockup"},
    {"date": "2026-09-28", "label": "Starship Flight 14: first orbit", "kind": "launch"},
    {"date": "2026-10-21", "label": "Q3 earnings, first profit (Oct 20, after close) + post-Q3 lock-up tranche", "kind": "earnings"},
    {"date": "2026-11-16", "label": "Starship Flight 15: ship caught by tower (Nov 14, Saturday)", "kind": "launch"},
]
SPCX_UPCOMING = [
    {"date": "2026-12-08", "label": "Main 180-day lock-up expiry (reported ~798M shares)", "kind": "lockup"},
    {"date": "2027-02-09", "label": "Q4 2026 earnings (Yahoo calendar); starts staggered release for some holders", "kind": "earnings"},
    {"date": "2027-06-12", "label": "Elon Musk's 366-day lock-up ends", "kind": "lockup"},
    {"date": "2027-06-12", "label": "Earliest S&P 500 eligibility (12-month seasoning) - only if GAAP-profitable over 4 quarters", "kind": "index"},
]


def part_c_spcx() -> dict:
    spcx = data.load("SPCX", "1d")
    qqq = close("QQQ")
    ar, beta = abnormal(spcx["Close"], qqq)
    ar = ar.dropna()
    sd = ar.std()
    rows = []
    for e in SPCX_EVENTS:
        d = pd.Timestamp(e["date"])
        if d not in ar.index:
            continue
        i = ar.index.get_loc(d)
        rows.append({**e, "ar": r4(ar.iloc[i]), "z": r4(ar.iloc[i] / sd, 2),
                     "ar_2d": r4(ar.iloc[i: i + 2].sum()), "ret": r4(spcx["Close"].pct_change().loc[d]),
                     "qqq": r4(qqq.pct_change().loc[d])})
    # Nasdaq-100 inclusion window: announcement reaction to effective date
    a0, a1 = ar.index.get_loc(pd.Timestamp("2026-06-29")), ar.index.get_loc(pd.Timestamp("2026-07-07"))
    ndx = {"runup": r4(ar.iloc[a0: a1].sum()), "effective_day": r4(ar.iloc[a1]),
           "after5": r4(ar.iloc[a1 + 1: a1 + 6].sum()),
           "path": {"dates": [d.strftime("%b %d") for d in ar.index[a0 - 3: a1 + 8]],
                    "car": arr(np.cumsum(ar.iloc[a0 - 3: a1 + 8].to_numpy()) - ar.iloc[a0 - 3])}}
    return {"beta": r4(beta, 2), "ar_sd": r4(sd), "rows": rows, "ndx": ndx, "upcoming": SPCX_UPCOMING,
            "series": {"dates": [d.strftime("%b %d") for d in spcx.index], "iso": [d.strftime("%Y-%m-%d") for d in spcx.index],
                       "close": arr(spcx["Close"], 2)}}


# ============================================================================ main
def main():
    t0 = time.time()
    res = {"generated": pd.Timestamp.now(tz=data.TZ).strftime("%Y-%m-%d %H:%M %Z")}
    res["A"] = part_a(); print(f"[{time.time()-t0:5.1f}s] A market filter")
    res["B"] = part_b(); print(f"[{time.time()-t0:5.1f}s] B mean reversion")
    res["C"] = {"lockup": part_c_lockup(), "earnings": part_c_earnings(), "spcx": part_c_spcx()}
    print(f"[{time.time()-t0:5.1f}s] C events")
    prereg = Path(__file__).resolve().parent.parent / "preregistration"
    res["prereg"] = [json.loads(p.read_text()) | {"file": p.name} for p in sorted(prereg.glob("*.json"))] if prereg.exists() else []

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return r4(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (pd.Timestamp,)):
            return str(o.date())
        raise TypeError(type(o))
    OUT.write_text(json.dumps(res, default=default, indent=1))
    print("wrote", OUT)
    return res


if __name__ == "__main__":
    main()
