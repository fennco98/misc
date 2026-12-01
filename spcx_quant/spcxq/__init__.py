"""spcxq - teaching-oriented quant research toolkit for SPCX (SpaceX, Nasdaq, IPO 2026-06-12).

Everything here trades on bars of >= 1 hour.  Modules:
    data         download + cache price bars (Yahoo Finance via yfinance)
    backtest     vectorised long/flat backtester with next-bar execution and costs
    strategies   simple, explainable strategy families + their parameter grids
    validation   train/test discipline, walk-forward, PBO (CSCV), deflated Sharpe,
                 permutation and bootstrap tests, minimum backtest length
    run          orchestrates every experiment and writes results/results.json
"""
