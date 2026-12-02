# spcx_quant: a strategy lab for SPCX (SpaceX)

A small, readable research repo that models simple trading strategies on **SPCX**
(Space Exploration Technologies, Nasdaq, IPO 2026-06-12) and tests them the way a
professional would: sealed test sets, walk-forward, probability of backtest
overfitting, deflated Sharpe ratios, permutation tests, pure-noise replays and
out-of-asset checks.

All trading happens on **1-hour bars or slower**. Nothing here needs faster execution.

> Educational research, not investment advice.

## Headline findings (data through 2026-11-30)

| Question | Answer |
|---|---|
| Did any strategy's train-set edge survive the sealed test? | **No.** 7 of 8 families went from positive train Sharpe to negative test Sharpe. The rank correlation between train and test Sharpe across all 85 settings is **−0.58**. |
| Is the best train result better than luck? | **No.** Running the same pick-the-best-of-85 process on 300 shuffled-return copies of SPCX gives a *median* best train Sharpe of 3.30. The real best was 3.00. |
| Probability of backtest overfitting (CSCV, 12,870 splits) | **29%.** The in-sample champion keeps about 30% of its Sharpe out of sample (4.4 → 1.3). |
| How much data would 85 trials need? | About **6 years** before a Sharpe of 1 beats best-of-85 luck. SPCX has 0.39 years. |
| What about the strategy that did win on test? | z-score mean reversion made **2 trades** in the test window (two November dip-buys that bounced). It is a hypothesis, not evidence. |
| Do the families work on 23 other stocks? | None survives a Holm correction for testing 8 families. Best raw result: Donchian breakout, p = 0.04 raw, 0.31 corrected. |
| Most robust result | **Volatility targeting** cut maximum drawdown on 24 of 24 stocks (median −60% → −42%) at roughly the same Sharpe. It's a risk tool, not an alpha source. |
| Lock-up expiry (~day 180, ~2026-12-09 for SPCX) | 17 past IPOs show no reliable drop (mean CAR[−5,+5] = +3.3%, p = 0.31). |

The full walkthrough with interactive charts is **`report/index.html`**. Open it in a browser.

## Deep dives (`python -m spcxq.deep` → `report/deep.html`)

Follow-ups on the three ideas the first study flagged, each tested on far more data than SPCX has:

| Idea | Data | Finding | Verdict |
|---|---|---|---|
| **Market trend filter** (hold only while the index > its 200-day SMA) | S&P 500 since 1928, Nasdaq since 1972, 59 growth stocks since 2010 | Full history: S&P Sharpe 0.42 → 0.57, max drawdown −86% → −52%. Since Faber (2007): Sharpe +0.02 (95% CI −0.32 to +0.35), drawdown −57% → −22%. On growth stocks, the benefit rises with beta (slope +0.12 per unit of beta, p = 0.003). | Keep as a **drawdown control**, not a return source. As of 2026-12-01, QQQ is 2.2% below its 200-day average, so the filter is **OUT**. |
| **Buying sharp drops** (20-day z < −2, exit at z > 0) | 2,573 trades, 59 stocks, 2010–2026 | +0.10% abnormal per trade (95% CI −0.60% to +0.77%); +0.02% vs a random-entry placebo. 60% win rate, but a fat left tail. | **No edge.** Frozen in a pre-registration (below). |
| **Events** | 57 IPO lock-ups + 4 direct listings; 2,722 earnings reports; SPCX's own 9 events | Lock-up drop: −7.8% before 2020 (p = 0.01), +0.4% since. Post-earnings drift: +1.6% before 2020 (p = 0.006), gone since. Earnings-window premium: +1.3% → +0.2%. Earnings moves are 3.6× normal size. Starship flights all moved SPCX less than a normal day. | Size positions around events; **don't bet on direction**. |

Two method lessons:
- **Count signals, not stocks.** A market filter gives every stock the same in/out days. A t-test across 59 stocks says it significantly *hurts* (p = 0.02), but the correct one-portfolio test says no difference.
- **Published edges decay.** Every event effect was clear in 2015–2019 data and close to zero from 2020 on (cf. McLean & Pontiff, 2016).

## Tesla merger watch (`python -m spcxq.merger --refresh`)

Press reports (Nov 18–30, 2026) describe advanced talks on an all-stock SpaceX–Tesla merger. No deal is signed.
`spcxq/merger.py` keeps its own cache in `data/merger/`, so the research snapshot stays frozen, and tracks:
- **Stock-specific co-movement.** SPCX–TSLA correlation after removing each stock's QQQ beta: −0.08 (Jun–Sep, n = 75), +0.28 (Oct), +0.37 (Nov). From October on, about 58% of a Tesla-specific move shows up in SPCX (p = 0.046).
- **The market-implied exchange ratio** TSLA ÷ SPCX (3.00 on Nov 30). Once a deal fixes a ratio, set `DEAL` in `merger.py` and the module tracks the deal spread.
- **Merger-news sessions.** All three moved both stocks up by less than one normal day's noise, mostly with the market.

The Dec 2 addendum to the pre-registration flags the Dec 8 lock-up test (H3) as confounded and registers H4 (announcement-day signs) and H5 (co-movement stays above +0.3). v1 itself is unchanged; both files' hashes are in `SHA256SUMS`.

## Pre-registered forward test

`preregistration/spcx_forward_tests_v1.json` freezes four hypotheses (rules, universe, pass criteria) for the window
2026-12-01 → 2027-05-31, before any of that data exists. Its SHA-256 is in `preregistration/SHA256SUMS`, and
`python -m spcxq.forward_test --refresh` refuses to run if the file has been edited.

- **H1:** dip-buying on the 60-stock universe. This is the deciding test, because a 6-month read on SPCX alone has almost no statistical power.
- **H1b:** the SPCX hourly rule, descriptive only.
- **H2:** the QQQ filter reduces drawdowns.
- **H3:** the Dec 8 lock-up brings heavy volume but no significant price move.

Re-run it monthly. If you change a rule, create v2 with a new window instead of editing v1.


## Layout

```
spcx_quant/
  spcxq/
    data.py         download + CSV cache (Yahoo Finance via yfinance); ticker universe
    backtest.py     next-bar execution, costs, metrics (Sharpe, drawdown, trades...)
    strategies.py   8 strategy families + parameter grids + plain-English notes
    validation.py   SealedTestSet, walk-forward, CSCV/PBO, deflated Sharpe, MinBTL,
                    shift-permutation test, stationary bootstrap, Holm correction
    run.py          runs every experiment -> results/results.json
    deep.py         deep dives: market filter, dip-buying, events -> results/deep.json
    forward_test.py scores the frozen pre-registration on new data
    merger.py       Tesla merger watch -> results/merger.json
  report/
    template.html   the visual walkthrough (charts drawn from the results)
    build_report.py injects results into the template -> report/index.html
  preregistration/  frozen forward-test hypotheses + SHA256SUMS
  tests/test_core.py  look-ahead tests (hourly + daily rules), execution/cost, sealed set, stats, pre-registration hash
  data/             cached hourly + daily bars (committed so results reproduce exactly)
  results/          results.json + run log
```

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                 # 8 tests, including the no-look-ahead guards
python -m spcxq.run                 # ~2 min on cached data (300 noise replays dominate)
python report/build_report.py       # writes report/index.html
python -m spcxq.deep                # ~25 s: deep dives -> results/deep.json
python report/build_deep.py         # writes report/deep.html
python -m spcxq.merger --refresh    # Tesla merger watch (own cache in data/merger/)
python -m spcxq.forward_test        # score the pre-registered hypotheses (H1-H5)
python -m spcxq.run --refresh       # pull fresh bars from Yahoo first
```

## The strategies

| Family | Kind | Rule | Grid |
|---|---|---|---|
| Buy & hold | benchmark | always long | 1 |
| Moving-average crossover | trend | long while SMA(fast) > SMA(slow), in hours | 16 |
| Time-series momentum | trend | long if price > price N hours ago | 5 |
| Donchian breakout | trend | buy a close above the N-hour high, sell below the M-hour low | 10 |
| RSI reversion | reversion | buy RSI < x, sell RSI > y | 24 |
| Z-score reversion | reversion | buy k st. devs below the N-hour mean, sell at the mean | 9 |
| Volatility targeting | risk | weight = target vol / realised vol, capped at 1 | 12 |
| Market regime filter | regime | hold SPCX only while QQQ > its N-hour SMA | 4 |
| Overnight vs intraday | calendar | hold only across the overnight gap, or only intraday | 4 |

85 configurations in total. Every one counts as a "trial" in the overfitting statistics.

## The protocol (why the numbers can be trusted)

1. **No look-ahead.** A position decided at bar *t*'s close earns bar *t+1*'s return.
   `tests/test_core.py::test_no_lookahead` recomputes every configuration on truncated
   data and requires identical positions. It caught a real bug during development:
   the overnight strategy found "last bar of the day" by peeking at the next bar.
   It now uses the clock plus the exchange's early-close calendar.
2. **Costs.** 5 bp one-way on every change in position; the report shows 0 and 20 bp as well.
3. **Sealed split.** Warm-up 140 bars | train 60% | 1-day embargo | test 40%.
   `SealedTestSet.test` raises until `reveal()` is called, after every parameter is frozen.
4. **Walk-forward.** Re-fit every 10 trading days on all data so far, trade the next 10.
5. **PBO via CSCV** (Bailey, Borwein, López de Prado & Zhu, 2015).
6. **Deflated Sharpe ratio and minimum backtest length** (Bailey & López de Prado, 2014),
   with both the raw trial count and an effective count from trial correlations.
7. **Shift-permutation test.** The same positions slid in time keep exposure and costs
   but lose timing.
8. **Stationary block bootstrap** (1-day mean block) for Sharpe confidence intervals.
9. **Pure-noise replay.** Shuffle returns (overnight bars separately), rerun the whole
   pipeline 300×.
10. **Tail dependence and trade counts.** Sharpe after deleting the best 1/3/5 hours, and
    the full trade list for the winner.
11. **Out-of-asset.** 14 same-age IPOs plus 9 volatile peers, both "SPCX settings applied
    unchanged" and "each stock tuned on its own train". Holm-corrected across families.
12. **Lock-up event study.** Market-adjusted CAR around day 180 for 17 IPOs.

## Caveats

- 118 trading days is very little. A test-window Sharpe has a standard error of about ±2.6.
- Yahoo hourly bars are labelled by their start time (09:30 … 15:30; the last bar is 30 min).
- Lock-up day 0 is approximated as listing + 180 calendar days. Check the prospectus.
- Long/flat only. Shorting a fresh IPO is often expensive or impossible.
