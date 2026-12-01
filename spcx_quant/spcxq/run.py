"""Run every experiment and write results/results.json (consumed by report/build_report.py).

    python -m spcxq.run            # uses cached data in ../data
    python -m spcxq.run --refresh  # pulls fresh bars from Yahoo first

Order of operations (it matters - this is the anti-overfitting protocol):
  1. Load data.  Describe SPCX (vol, beta, autocorrelation, intraday pattern).
  2. Split SPCX: warmup | TRAIN | embargo | TEST (test sealed).
  3. Per family, choose parameters on TRAIN only.  Freeze them.
  4. Reveal TEST once and score the frozen choices.  No re-tuning after this.
  5. Stress the choices: walk-forward, PBO (CSCV), deflated Sharpe, timing
     permutation test, block bootstrap, cost sensitivity, pure-noise replay.
  6. Out-of-asset checks: apply SPCX choices to 23 other stocks; repeat the whole
     train->test protocol on each of them to see which families generalise.
  7. Event study: what happened around the ~180-day IPO lock-up expiry of past IPOs.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import backtest as bt
from . import data
from . import validation as v
from .strategies import FAMILIES, FAMILY_BY_KEY, N_TRIALS, bar_of_day

OUT = Path(__file__).resolve().parent.parent / "results" / "results.json"

WARMUP = 140          # bars (= 20 trading days): longest SPCX-based lookback in any grid
TRAIN_FRAC = 0.60     # of the post-warmup bars
EMBARGO = 7           # bars (= 1 trading day) dropped between train and test
COST = bt.DEFAULT_COST_BPS
WF_FIRST, WF_STEP = 140, 70     # walk-forward: first fit on 20 days, re-fit every 10 days
N_NOISE = 300
AGE_MATCH = None      # set from SPCX length


# ----------------------------------------------------------------------------- helpers
def all_positions(df: pd.DataFrame, mkt: pd.Series) -> dict[str, pd.DataFrame]:
    out = {}
    for f in FAMILIES:
        out[f.key] = pd.DataFrame({f.label(p): f.position(df, mkt, p) for p in f.configs})
    return out


def all_returns(pos: dict[str, pd.DataFrame], close: pd.Series, cost=COST) -> dict[str, pd.DataFrame]:
    return {k: pd.DataFrame({c: bt.run(P[c], close, cost) for c in P.columns}) for k, P in pos.items()}


def flat(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(d.values(), axis=1)


def label_of(ts: pd.Timestamp) -> str:
    return ts.strftime("%b %d %H:%M")


def r4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def arr(a, nd=4):
    return [None if not np.isfinite(x) else round(float(x), nd) for x in np.asarray(a, float)]


def params_of(label: str) -> dict:
    fam = label.split("(")[0]
    f = FAMILY_BY_KEY[fam]
    for p in f.configs:
        if f.label(p) == label:
            return p
    return {}


# ----------------------------------------------------------------------------- 1. describe
def describe(spcx: pd.DataFrame, qqq: pd.DataFrame, spcx_d: pd.DataFrame) -> dict:
    r = spcx["Close"].pct_change().dropna()
    rq = qqq["Close"].pct_change().reindex(r.index).dropna()
    rr = r.reindex(rq.index)
    beta, alpha, corr, *_ = stats.linregress(rq, rr)
    n = len(r)
    acf_h = [float(r.autocorr(k)) for k in range(1, 15)]
    rd = spcx_d["Close"].pct_change().dropna()
    acf_d = [float(rd.autocorr(k)) for k in range(1, 6)]
    pos_in_day, _ = bar_of_day(spcx.index)
    rb = pd.Series(spcx["Close"].pct_change().to_numpy(), index=pos_in_day).dropna()
    vol_by_bar = rb.groupby(level=0).std() * 100
    labels = ["Overnight gap + 9:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    daily = spcx_d.copy()
    return {
        "first_bar": str(spcx.index[0]), "last_bar": str(spcx.index[-1]),
        "n_hourly": len(spcx), "n_daily": len(spcx_d),
        "ipo_price_ref": 135.0,
        "first_close": r4(spcx_d["Close"].iloc[0]), "last_close": r4(spcx_d["Close"].iloc[-1]),
        "high": r4(spcx_d["High"].max()), "low": r4(spcx_d["Low"].min()),
        "high_date": str(spcx_d["High"].idxmax().date()), "low_date": str(spcx_d["Low"].idxmin().date()),
        "ann_vol": r4(r.std() * np.sqrt(bt.BARS_PER_YEAR)),
        "qqq_ann_vol": r4(rq.std() * np.sqrt(bt.BARS_PER_YEAR)),
        "beta_qqq": r4(beta), "corr_qqq": r4(corr),
        "acf_hourly": arr(acf_h), "acf_hourly_band": r4(1.96 / np.sqrt(n)),
        "acf_daily": arr(acf_d), "acf_daily_band": r4(1.96 / np.sqrt(len(rd))),
        "vol_by_bar": {"labels": labels[: len(vol_by_bar)], "values": arr(vol_by_bar.values, 3)},
        "daily": {"dates": [d.strftime("%b %d") for d in daily.index], "close": arr(daily["Close"], 2),
                  "volume_m": arr(daily["Volume"] / 1e6, 1)},
        "fingerprint": data.fingerprint(spcx),
    }


# ----------------------------------------------------------------------------- 2-5. SPCX study
def spcx_study(spcx, qqq_close, rng) -> dict:
    close = spcx["Close"]
    pos = all_positions(spcx, qqq_close)
    rets = all_returns(pos, close)
    R = flat(rets)
    split = v.SealedTestSet(close.index, WARMUP, TRAIN_FRAC, EMBARGO)
    train = split.train

    # --- 3. choose on TRAIN only
    chosen = {f.key: v.best_config(rets[f.key], train) for f in FAMILIES}
    naive_best = v.best_config(R, train)          # "best of all 85" - the classic trap
    train_sr = R.loc[train].apply(bt.sharpe)

    # --- 4. reveal TEST once
    test = split.reveal("parameters frozen for all families + naive best-of-85")
    test_sr = R.loc[test].apply(bt.sharpe)
    bh_test = rets["buy_hold"]["buy_hold"].loc[test].to_numpy()

    fam_rows = []
    for f in FAMILIES:
        c = chosen[f.key]
        r_tr, r_te = rets[f.key][c].loc[train], rets[f.key][c].loc[test]
        p = pos[f.key][c]
        row = {"family": f.key, "name": f.name, "kind": f.kind, "config": c, "params": params_of(c),
               "n_configs": len(f.configs),
               "train": bt.metrics(r_tr, p).as_dict(), "test": bt.metrics(r_te, p).as_dict()}
        # spread of the family on train / test (how sensitive to parameter choice?)
        cols = rets[f.key].columns
        row["family_train_sr"] = arr(train_sr[cols].values, 3)
        row["family_test_sr"] = arr(test_sr[cols].values, 3)
        if f.key != "buy_hold":
            held = p.shift(1).fillna(0).loc[test].to_numpy()
            ret = bt.bar_returns(close).loc[test].to_numpy()
            costv = (p.shift(1).fillna(0).diff().abs().fillna(0) * COST / 1e4).loc[test].to_numpy()
            perm = v.shift_permutation_test(held, ret, costv)
            row["perm_p"] = r4(perm["p_value"])
            row["perm_null_hist"] = np.histogram(perm["null"], bins=24)
            boot = v.bootstrap_sharpe_ci(r_te.to_numpy(), bh_test, reps=2000, seed=1)
            row["boot"] = {k: (arr(x, 3) if isinstance(x, list) else r4(x)) for k, x in boot.items()}
        row["trades_test"] = trade_list(p, r_te)
        row["tail_test"] = {k: r4(x) for k, x in v.tail_dependence(r_te).items()}
        # cost sensitivity on test
        row["cost_curve"] = {str(cb): r4(bt.sharpe(bt.run(p, close, cb).loc[test])) for cb in [0, 2, 5, 10, 20, 40]}
        fam_rows.append(row)

    # deflated Sharpe on TEST: we looked at 9 test results (one per family)
    test_trial_srs = np.array([R.loc[test, r["config"]].mean() / R.loc[test, r["config"]].std()
                               for r in fam_rows if R.loc[test, r["config"]].std() > 0])
    for row in fam_rows:
        rt = R.loc[test, row["config"]]
        if rt.std() > 0:
            row["dsr_test"] = {k: r4(x) for k, x in v.deflated_sharpe(rt, test_trial_srs, len(FAMILIES)).items()}

    # --- PBO on the whole post-warmup sample, all 85 configs
    post = close.index[WARMUP:]
    Rp = R.loc[post]
    pbo = v.cscv_pbo(Rp, n_blocks=16)
    n_eff, rho = v.effective_trials(Rp)
    srs_bar = (Rp.mean() / Rp.std().replace(0, np.nan)).dropna().to_numpy()
    best_full = Rp.apply(bt.sharpe).idxmax()
    dsr_full = v.deflated_sharpe(Rp[best_full], srs_bar, N_TRIALS)
    dsr_full_eff = v.deflated_sharpe(Rp[best_full], srs_bar, n_eff)
    years = len(post) / bt.BARS_PER_YEAR
    fam_best = best_full.split("(")[0]
    best_full_info = {"config": best_full, "metrics": bt.metrics(Rp[best_full], pos[fam_best][best_full]).as_dict(),
                      "tail": {k: r4(x) for k, x in v.tail_dependence(Rp[best_full]).items()},
                      "trades": trade_list(pos[fam_best][best_full], Rp[best_full])}
    minbtl = {
        "years_available": r4(years),
        "best_full_sharpe": r4(bt.sharpe(Rp[best_full])),
        "years_needed_for_best": r4(v.min_backtest_length(N_TRIALS, max(bt.sharpe(Rp[best_full]), 0.1))),
        "curve": [{"n": n, "sr1": r4(v.min_backtest_length(n, 1.0)), "sr2": r4(v.min_backtest_length(n, 2.0)),
                   "sr05": r4(v.min_backtest_length(n, 0.5))} for n in [2, 5, 10, 20, 50, 85, 200, 500, 1000]],
    }

    # --- walk-forward per family
    wf = {}
    run_fn = lambda p_, c_: bt.run(p_, c_, COST)
    for f in FAMILIES:
        oos, stitched, choices = v.walk_forward(pos[f.key], close, WARMUP, WF_FIRST, WF_STEP, run_fn)
        wf[f.key] = {"metrics": bt.metrics(oos, stitched).as_dict(), "equity": arr(bt.equity(oos), 4),
                     "choices": choices, "n_switches": int(sum(1 for i in range(1, len(choices))
                                                              if choices[i][1] != choices[i - 1][1]))}
    wf_idx = close.index[WARMUP + WF_FIRST:]

    # --- equity / position series for charts (post-warmup)
    series = {"labels": [label_of(t) for t in post], "close": arr(close.loc[post], 2),
              "split": {"train_end": label_of(train[-1]), "test_start": label_of(split.test_[0])},
              "n_train": len(train), "n_test": len(split.test_), "wf_start": label_of(wf_idx[0])}
    for row in fam_rows:
        c = row["config"]
        series[row["family"]] = {"equity": arr(bt.equity(R.loc[post, c]), 4),
                                 "pos": arr(pos[row["family"]][c].loc[post], 2)}

    # --- IS vs OOS for every config + SMA heat maps
    scatter = [{"cfg": c, "fam": c.split("(")[0], "train": r4(train_sr[c]), "test": r4(test_sr[c])} for c in R.columns]
    rho_rank = stats.spearmanr(train_sr.values, test_sr.values).statistic
    heat = {"fast": FAMILY_BY_KEY["sma_cross"].grid["fast"], "slow": FAMILY_BY_KEY["sma_cross"].grid["slow"],
            "train": {}, "test": {}}
    for p in FAMILY_BY_KEY["sma_cross"].configs:
        lab = FAMILY_BY_KEY["sma_cross"].label(p)
        heat["train"][f"{p['fast']}_{p['slow']}"] = r4(train_sr[lab])
        heat["test"][f"{p['fast']}_{p['slow']}"] = r4(test_sr[lab])

    # naive best-of-85
    naive = {"config": naive_best, "train_sr": r4(train_sr[naive_best]), "test_sr": r4(test_sr[naive_best]),
             "bh_train_sr": r4(train_sr["buy_hold"]), "bh_test_sr": r4(test_sr["buy_hold"]),
             "test_rank": int((test_sr > test_sr[naive_best]).sum()) + 1}

    # --- 5b. pure-noise replay: shuffle returns (destroys any real timing structure),
    #          then run the exact same select-on-train / score-on-test pipeline.
    noise = noise_replay(spcx, qqq_close, split, rng)

    return {"split": split.describe(), "split_log": split.log, "families": fam_rows,
            "pbo": {k: (arr(x, 3) if isinstance(x, np.ndarray) else x) for k, x in pbo.items()},
            "n_eff": r4(n_eff), "avg_corr": r4(rho), "best_full": best_full, "best_full_info": best_full_info,
            "sr_se_train": r4(v.sharpe_se(len(train))), "sr_se_test": r4(v.sharpe_se(len(split.test_))),
            "dsr_full": {k: r4(x) for k, x in dsr_full.items()},
            "dsr_full_eff": {k: r4(x) for k, x in dsr_full_eff.items()},
            "minbtl": minbtl, "walk_forward": wf, "series": series, "scatter": scatter,
            "rank_corr": r4(rho_rank), "heat": heat, "naive": naive, "noise": noise}


def trade_list(position: pd.Series, r: pd.Series) -> list:
    held = position.shift(1).fillna(0).reindex(r.index).fillna(0)
    inpos = held > 0
    trades, start = [], None
    for ts, on in inpos.items():
        if on and start is None:
            start = ts
        if not on and start is not None:
            trades.append((start, ts))
            start = None
    if start is not None:
        trades.append((start, r.index[-1]))
    return [{"entry": label_of(a), "exit": label_of(b), "ret": r4((1 + r.loc[a:b]).prod() - 1),
             "hours": int(inpos.loc[a:b].sum())} for a, b in trades]


def noise_replay(spcx, qqq_close, split, rng) -> dict:
    close = spcx["Close"]
    ret = close.pct_change().fillna(0).to_numpy()
    rel = (spcx[["Open", "High", "Low"]].to_numpy().T / close.to_numpy()).T
    pos_in_day, _ = bar_of_day(spcx.index)
    first = pos_in_day == 0
    best_tr, best_te, bh_te = [], [], []
    for _ in range(N_NOISE):
        perm = np.arange(len(ret))
        for mask in (first, ~first):            # shuffle overnight bars among themselves
            ix = np.where(mask)[0]
            perm[ix] = rng.permutation(ix)
        r = ret[perm]
        r[0] = 0
        c = close.iloc[0] * np.cumprod(1 + r)
        syn = pd.DataFrame(rel[perm] * c[:, None], index=spcx.index, columns=["Open", "High", "Low"])
        syn["Close"] = c
        R = flat(all_returns(all_positions(syn, qqq_close), syn["Close"]))
        tr = R.loc[split.train].apply(bt.sharpe)
        b = tr.idxmax()
        best_tr.append(tr[b])
        best_te.append(bt.sharpe(R.loc[split.test_, b]))
        bh_te.append(bt.sharpe(R.loc[split.test_, "buy_hold"]))
    best_tr, best_te, bh_te = map(np.array, (best_tr, best_te, bh_te))
    return {"n": N_NOISE, "best_train": arr(best_tr, 3), "best_test": arr(best_te, 3),
            "excess_test": arr(best_te - bh_te, 3),
            "median_best_train": r4(np.median(best_tr)), "p90_best_train": r4(np.percentile(best_tr, 90)),
            "median_best_test": r4(np.median(best_te)), "median_excess_test": r4(np.median(best_te - bh_te))}


# ----------------------------------------------------------------------------- 6. other assets
def peer_study(spcx_choices: dict, qqq_close: pd.Series, n_match: int) -> dict:
    out = []
    groups = [("IPO cohort", t) for t in data.IPO_PEERS] + [("High-vol peers", t) for t in data.THEME_PEERS]
    for group, t in groups:
        df = data.load(t, "1h")
        if group == "IPO cohort":
            df = df.iloc[:n_match]                  # same age as SPCX: first ~4.5 months after listing
        close = df["Close"]
        pos = all_positions(df, qqq_close)
        rets = all_returns(pos, close)
        split = v.SealedTestSet(close.index, WARMUP, TRAIN_FRAC, EMBARGO)
        post = close.index[WARMUP:]
        own_choice = {f.key: v.best_config(rets[f.key], split.train) for f in FAMILIES}
        test = split.reveal("peer: params frozen")
        bh_full = bt.sharpe(rets["buy_hold"]["buy_hold"].loc[post])
        bh_test = bt.sharpe(rets["buy_hold"]["buy_hold"].loc[test])
        row = {"ticker": t, "group": group, "bars": len(df), "start": str(df.index[0].date()),
               "bh_full": r4(bh_full), "bh_test": r4(bh_test), "transfer": {}, "own_test_excess": {},
               "bh_ret": r4((close.loc[post].iloc[-1] / close.loc[post].iloc[0]) - 1)}
        for f in FAMILIES:
            if f.key == "buy_hold":
                continue
            c = spcx_choices[f.key]
            row["transfer"][f.key] = r4(bt.sharpe(rets[f.key][c].loc[post]) - bh_full)
            oc = own_choice[f.key]
            row["own_test_excess"][f.key] = r4(bt.sharpe(rets[f.key][oc].loc[test]) - bh_test)
        out.append(row)
    summary = {}
    for f in FAMILIES:
        if f.key == "buy_hold":
            continue
        for kind in ("transfer", "own_test_excess"):
            x = np.array([r[kind][f.key] for r in out], float)
            t_stat, p_t = stats.ttest_1samp(x, 0.0)
            wins = int((x > 0).sum())
            p_sign = stats.binomtest(wins, len(x), 0.5, alternative="greater").pvalue
            summary.setdefault(f.key, {})[kind] = {"mean": r4(x.mean()), "median": r4(np.median(x)),
                                                   "wins": wins, "n": len(x), "t": r4(t_stat),
                                                   "p_t": r4(p_t), "p_sign": r4(p_sign)}
    for kind in ("transfer", "own_test_excess"):
        adj = v.holm({k: summary[k][kind]["p_t"] for k in summary})
        for k in summary:
            summary[k][kind]["p_holm"] = r4(adj[k])
    return {"rows": out, "summary": summary}


def risk_check(qqq_close: pd.Series, n_match: int, target=0.4, lookback=140) -> dict:
    """Does volatility targeting reduce drawdowns out of sample?  Fixed settings
    (chosen on SPCX train), applied to SPCX + all 23 peers."""
    from .strategies import vol_target
    rows = []
    for t in [data.TARGET] + data.IPO_PEERS + data.THEME_PEERS:
        df = data.load(t, "1h")
        if t in data.IPO_PEERS:
            df = df.iloc[:n_match]
        c = df["Close"]
        post = c.index[WARMUP:]
        bh = bt.run(pd.Series(1.0, index=c.index), c).loc[post]
        vt = bt.run(vol_target(df, qqq_close, target, lookback), c).loc[post]
        mb, mv = bt.metrics(bh), bt.metrics(vt)
        rows.append({"ticker": t, "dd_bh": r4(mb.max_drawdown), "dd_vt": r4(mv.max_drawdown),
                     "sr_bh": r4(mb.sharpe), "sr_vt": r4(mv.sharpe), "vol_bh": r4(mb.ann_vol), "vol_vt": r4(mv.ann_vol)})
    dd_b = np.array([r["dd_bh"] for r in rows]); dd_v = np.array([r["dd_vt"] for r in rows])
    return {"rows": rows, "n": len(rows), "dd_smaller": int((dd_v > dd_b).sum()),
            "median_dd_bh": r4(np.median(dd_b)), "median_dd_vt": r4(np.median(dd_v)),
            "median_sr_diff": r4(np.median([r["sr_vt"] - r["sr_bh"] for r in rows]))}


# ----------------------------------------------------------------------------- 7. lock-up event study
def lockup_study() -> dict:
    qd = data.load(data.MARKET, "1d")["Close"].pct_change()
    win = range(-10, 11)
    paths, rows = [], []
    for t in data.IPO_PEERS + data.LOCKUP_EXTRA:
        d = data.load(t, "1d")
        ipo = d.index[0]
        target = ipo + pd.Timedelta(days=180)
        after = d.index[d.index >= target]
        if len(after) == 0:
            continue
        i0 = d.index.get_loc(after[0])
        if i0 - 10 < 1 or i0 + 10 >= len(d):
            continue
        ar = (d["Close"].pct_change() - qd.reindex(d.index)).iloc[i0 - 10: i0 + 11].to_numpy()
        car = np.cumsum(ar) - np.cumsum(ar)[9]     # anchored to 0 at day -1
        paths.append(car)
        rows.append({"ticker": t, "ipo": str(ipo.date()), "day0": str(after[0].date()),
                     "car_m5_p5": r4(ar[5:16].sum()), "car_m10_m1": r4(ar[:10].sum()),
                     "car_0_p10": r4(ar[10:].sum())})
    P = np.array(paths)
    mean, se = P.mean(0), P.std(0, ddof=1) / np.sqrt(len(P))
    x = np.array([r["car_m5_p5"] for r in rows])
    pre = np.array([r["car_m10_m1"] for r in rows])
    return {"days": list(win), "mean": arr(mean), "paths": [arr(p) for p in P], "lo": arr(mean - 1.96 * se), "hi": arr(mean + 1.96 * se),
            "rows": rows, "n": len(rows), "mean_m5_p5": r4(x.mean()), "p_m5_p5": r4(stats.ttest_1samp(x, 0).pvalue),
            "neg_share": r4((x < 0).mean()), "mean_pre": r4(pre.mean()), "p_pre": r4(stats.ttest_1samp(pre, 0).pvalue),
            "spcx_ipo": "2026-06-12", "spcx_day180": "2026-12-08"}


# ----------------------------------------------------------------------------- main
def main(refresh: bool = False) -> dict:
    t0 = time.time()
    if refresh:
        data.refresh_all()
    rng = np.random.default_rng(42)
    spcx = data.load(data.TARGET, "1h")
    spcx_d = data.load(data.TARGET, "1d")
    qqq = data.load(data.MARKET, "1h")
    qqq_close = qqq["Close"]
    res = {"generated": pd.Timestamp.now(tz=data.TZ).strftime("%Y-%m-%d %H:%M %Z"),
           "settings": {"warmup": WARMUP, "train_frac": TRAIN_FRAC, "embargo": EMBARGO, "cost_bps": COST,
                        "n_trials": N_TRIALS, "wf_first": WF_FIRST, "wf_step": WF_STEP,
                        "bars_per_year": bt.BARS_PER_YEAR},
           "families_meta": [{"key": f.key, "name": f.name, "kind": f.kind, "idea": f.idea,
                              "works_when": f.works_when, "fails_when": f.fails_when,
                              "grid": f.grid, "n": len(f.configs)} for f in FAMILIES]}
    res["describe"] = describe(spcx, qqq, spcx_d)
    print(f"[{time.time()-t0:5.1f}s] described");
    res["spcx"] = spcx_study(spcx, qqq_close, rng)
    print(f"[{time.time()-t0:5.1f}s] spcx study done")
    choices = {r["family"]: r["config"] for r in res["spcx"]["families"]}
    res["peers"] = peer_study(choices, qqq_close, len(spcx))
    print(f"[{time.time()-t0:5.1f}s] peers done")
    res["risk"] = risk_check(qqq_close, len(spcx))
    res["lockup"] = lockup_study()
    print(f"[{time.time()-t0:5.1f}s] lockup done")
    OUT.parent.mkdir(exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return r4(o)
        if isinstance(o, np.ndarray):
            return arr(o)
        if isinstance(o, tuple):
            return list(o)
        raise TypeError(type(o))
    OUT.write_text(json.dumps(res, default=default, indent=1))
    print(f"wrote {OUT}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    main(ap.parse_args().refresh)
