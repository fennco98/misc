"""Guards against the classic ways a backtest lies.  Run: python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from spcxq import backtest as bt
from spcxq import data
from spcxq import validation as v
from spcxq.strategies import FAMILIES


@pytest.fixture(scope="module")
def bars():
    return data.load("SPCX", "1h"), data.load("QQQ", "1h")["Close"]


def test_no_lookahead(bars):
    """Positions up to bar k must be identical whether or not the future exists."""
    df, mkt = bars
    k = 500
    cut = df.index[k - 1]
    for f in FAMILIES:
        for p in f.configs:
            full = f.position(df, mkt, p).iloc[:k]
            trunc = f.position(df.iloc[:k], mkt.loc[:cut], p)
            pd.testing.assert_series_equal(full, trunc, check_names=False,
                                           obj=f"{f.label(p)} uses future data")


def test_next_bar_execution_and_costs():
    idx = pd.date_range("2026-01-01", periods=5, freq="h")
    close = pd.Series([100, 110, 121, 121, 108.9], index=idx)
    pos = pd.Series([1, 1, 0, 0, 0], index=idx, dtype=float)  # long decided at bar 0 close
    r = bt.run(pos, close, cost_bps=10)
    # bar 0 earns nothing (signal formed at its close); bar 1 earns +10% minus entry cost
    assert r.iloc[0] == 0
    assert r.iloc[1] == pytest.approx(0.10 - 0.001)
    assert r.iloc[2] == pytest.approx(0.10)              # still held during bar 2
    assert r.iloc[3] == pytest.approx(-0.001)            # exit cost, no exposure
    assert r.iloc[4] == 0                                # flat through the -10% bar


def test_test_set_is_sealed():
    idx = pd.date_range("2026-01-01", periods=100, freq="h")
    s = v.SealedTestSet(idx, warmup=10, train_frac=0.6, embargo=2)
    with pytest.raises(PermissionError):
        _ = s.test
    t = s.reveal("unit test")
    assert t[0] > s.train[-1] and len(s.embargo) == 2
    assert len(set(s.train) & set(t)) == 0


def test_pbo_on_pure_noise_is_about_half():
    rng = np.random.default_rng(0)
    R = pd.DataFrame(rng.normal(0, 0.01, (1600, 40)))
    out = v.cscv_pbo(R, n_blocks=10)
    assert 0.3 < out["pbo"] < 0.7


def test_deflated_sharpe_penalises_best_of_many():
    rng = np.random.default_rng(1)
    R = rng.normal(0, 0.01, (700, 100))
    srs = R.mean(0) / R.std(0, ddof=1)
    best = R[:, np.argmax(srs)]
    d = v.deflated_sharpe(pd.Series(best), srs, 100)
    assert d["psr"] > d["dsr"]          # naive confidence is higher than the honest one
    assert d["dsr"] < 0.95


def test_holm():
    adj = v.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_deep_rules_have_no_lookahead():
    """The daily dip-buying rule and the market filter must not change their past
    decisions when future bars are appended."""
    from spcxq.deep import filter_backtest, zscore_trades
    px = data.load("NVDA", "1d")["Close"].loc["2015":"2020"]
    qqq = data.load("QQQ", "1d")["Close"]
    k = 900
    full = [t for t in zscore_trades(px) if t[1] < k]
    trunc = zscore_trades(px.iloc[:k])
    assert full == trunc
    _, pos_full = filter_backtest(px, qqq, 200)
    _, pos_trunc = filter_backtest(px.iloc[:k], qqq.loc[:px.index[k - 1]], 200)
    pd.testing.assert_series_equal(pos_full.iloc[:k], pos_trunc, check_names=False)


def test_preregistration_untouched():
    import hashlib
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "preregistration"
    lines = (root / "SHA256SUMS").read_text().splitlines()
    assert len(lines) >= 2                       # v1 + merger addendum
    for line in lines:
        recorded, name = line.split()
        assert hashlib.sha256((root / Path(name).name).read_bytes()).hexdigest() == recorded, name
