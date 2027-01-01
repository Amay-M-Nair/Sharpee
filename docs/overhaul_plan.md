# Sharpee overhaul plan

This plan turns the nine-phase proposal of 26 December 2026 into subphases with tasks, a finish line for each, and a
gate at the end of each phase. Phase and subphase numbers match the proposal. Anything marked **(new)** is not in the
proposal and says why it was added. The question, the rules, the periods and the pass marks are in the
[specification](specification.md).

## Status

| Phase | Milestone | What it delivers | Subphases | Done |
|---|---|---|---|---|
| [0. Research design](#phase-0-research-design-and-scope) | | Clean start, specification, experiment log | 5 | 5 |
| [1. Data feasibility](#phase-1-data-acquisition-and-feasibility) | M1 | Decision on whether free data is good enough | 4 | 4 |
| [2. Data engineering](#phase-2-data-engineering-and-preprocessing) | M2 | Validated, versioned dataset | 5 | 5 |
| [3. Statistical foundation](#phase-3-statistical-foundation-and-rolling-pca) | M3 | Residuals and PCA report | 3 | 3 |
| [4. OU baseline](#phase-4-ou-model-and-classical-baseline) | M4 | Proof, or not, of mean reversion | 4 | 4 |
| [5. Portfolio and backtester](#phase-5-portfolio-construction-and-backtesting-engine) | M4 | Tested engine, first OU result | 5 | 5 |
| [6. Deep learning](#phase-6-deep-learning-models) | M5 | Frozen MLP and Transformer | 5 | 0 |
| [7. Evaluation](#phase-7-walk-forward-evaluation-and-robustness) | M6 | Research report, final test on 2026 | 6 | 0 |
| [8. Dashboard and paper trading](#phase-8-dashboard-and-paper-trading) | M6 | Dashboard, live paper record | 3 | 0 |

## What we already know

Four findings from version 1 change how the work should be done.

**1. Version 1 has not shown that residuals mean-revert.** Its report says 95% of OU fits revert, with a median
half-life of 8.6 days. The same code run on pure random noise gives almost the same numbers (checked 26 December 2026,
60,000 simulated 60-day windows):

| | Fits with 0 < b < 1 | Pass the speed filter | Median half-life |
|---|---|---|---|
| Version 1, real residuals | 95.4–95.6% | 78.5–79.1% | 8.5–8.6 days |
| Pure noise | 95.5% | 78.2% | 8.9 days |

A short window makes any series look as if it reverts. So Phase 4 has [compared every number with noise](../reports/mean_reversion.md).

**2. Trading at the next open will probably hurt OU.** Version 1 trades at the same close it uses for the signal. One
extra day of delay cut OU's Sharpe on 2020–2023 from 0.94 to 0.36 before costs, and from +0.15 to −0.44 after 5 bps. The
next open lies between those two cases. Phase 4 found the reason: what returns, returns in the first night.

**3. A 10–20 stock portfolio loses the PCA hedge unless we rebuild it.** The PCA mapping spreads each hedge over nearly
every stock. In a simulated 100-stock market, version 1 holds about 97 of them:

| Book | Factor risk per $1 held, per year |
|---|---|
| Full book, as in version 1 | 0.0% |
| 15 largest positions, simply kept | 8.7% on average, 22.6% at worst |
| 15 largest positions, hedged again among themselves | 0.0% |

Hedging again works, but the new weights only partly follow the original signal (correlation 0.55). So the small book
needs its own step (5.1), and the full book stays as a reference.

**4. The years 2020–2025 are no longer unseen, but 2026 is.** So it can be our own [final test](specification.md#periods), as long
as nobody looks at it early.

**What to reuse from version 1 (D1).** A sound part is copied over with its tests, corrected where version 1 was wrong, and has to
pass the checks of this plan like new code. Old results and tuned settings are not reused.

| Phase | What version 1 had | What the new build must do better | Code to reuse |
|---|---|---|---|
| 3 | Correlation PCA, 252 days, 5 factors | Compare settings and measure stability | Rolling PCA and residuals |
| 4 | OU rule | Prove mean reversion against noise | OU fit, s-score, trading rule, simulated markets |
| 5 | Trades at the signal's own close, about 97 stocks held | Fill at the next open, a 15-stock book, every cost separate | Full book, parts of the engine and its tests |
| 6 | Networks trained on Sharpe only | More MLP inputs, and forecast training to compare with | MLP, Transformer, Sharpe training, tuning |
| 7 | Test years 2020–2025 | New folds, more baselines | Walk-forward, most of the statistics |
| 8 | Dashboard | Data and PCA pages, paper trading | Parts of the dashboard |

## Decisions

D1 to D5 were settled on 26 December 2026, D6 and D7 a day later, D8 on 28 December, when D1 was also changed, D9 on
29 December, D10 on 30 December, D11 on 31 December, D12 to D14 on 1 January 2027, and D15 to D20 a day later. The [specification](specification.md)
holds the details, and it wins if the two differ.

| | Question | Decision | Why |
|---|---|---|---|
| D1 | Start from empty, or build on version 1? | A new build on the `overhaul` branch. Sound parts of version 1's code may be reused, one at a time. `main` keeps version 1 as the fallback, and is replaced only if the overhaul succeeds (D12) | The author's decision, changed on 28 December 2026. Before, no code was to be reused, but much of it still works and passes its tests. Ridge, gradient boosting and the temporal CNN are not rebuilt |
| D2 | What does "2016 onward" mean? | First trading decision in January 2016. Prices from October 2013 are used only as warm-up | Starting prices in 2016 loses the first 15 months to warm-up, or 27 months with a 504-day window |
| D3 | What is the unseen test? | 2026, opened once when everything is frozen (7.5), if a network can still succeed (D19). Then paper trading. The walk-forward on 2022–2025 is reported as reused years | See finding 4 |
| D4 | How large is the traded book? | 15 stocks, hedged again after selection, at most 10% each. The full book is reported beside it | See finding 3. Version 1's 2% limit would leave a 20-stock book at most 40% invested. Asked again on 1 January 2027, when the full book had lost less: to change it then would have been a choice by the result |
| D5 | Which 100 development stocks? | The list of 100 companies made on 26 December 2026 | Already chosen |
| D6 | Which stocks does each stage use? | The 100 development stocks only to build and debug. PCA, OU, both networks and the evaluation use the point-in-time universe. To learn, the networks also use the rest of the index (D18) | The author's decision. A model trained on survivors learns from companies that were known to do well |
| D7 | Which data sources? | Free ones only. Nothing in this plan needs a purchase | The author's decision: this is a personal project |
| D8 | Is OpenBB V5 used? | No. yfinance and Alpaca are called directly | The author's decision. For Yahoo, OpenBB only calls yfinance, and it has no connector for Alpaca. Its other free price sources, such as Cboe and Nasdaq, don't allow our use. It would also bring 117 packages instead of 22 |
| D9 | Which source is the main one? | Alpaca from 2016 on, for every company. yfinance gives the years before, and checks Alpaca's prices | The author's decision. Alpaca has all 706 companies of the index since 2016, and Yahoo lacks 128. If survivors came from one source and the others from another, their prices would differ in quality, and that alone could fake a result |
| D10 | What may the first 15 months be used for? | January 2016 to March 2017 is for training only. Everything that judges starts in April 2017 | The author's decision. Until then, only companies that still exist can be chosen, and mean reversion could look stronger than it was |
| D11 | How do we go on after Gate 4? | On to Phase 5, without a second return to 3.3. Gate 4 stays not passed | The author's decision, after the first return. The reason is not the setting but the time at which we can trade, so more settings would only be a search for luck. Phase 5 shows what is left after costs, and every idea that could still help needs its engine. Phase 6 needs a decision of its own |
| D12 | When has the overhaul succeeded? | When the study is finished and honest, so when Gate 7 is passed, whatever the answer is. Then it replaces version 1 on `main` | The author's decision. D1 had left it open. A well-tested "no profit" answers the question as well as a "yes" |
| D13 | Do we trade earlier, because the signal is over by the next opening? | No. The signal still needs the close, and the trade still follows at the next opening | The author's decision. A signal from before the close would need prices from during the day and a new study. And there is little to gain: version 1 traded at the very close of its signal, and OU's Sharpe ratio after costs was still only +0.15 in 2020–2023 and −1.65 in 2024–2025 |
| D14 | On which years is OU measured? | On 2020 and 2021, as before. As it is not trained, all open years from April 2017 on are shown beside them, and decide nothing | The author's decision, after the first result was known. Two years alone say little |
| D15 | Does Phase 6 start although Gate 4 is not passed? | Yes, with an [early stop](specification.md#what-the-study-can-conclude): if neither network ranks the returns after the next opening better than chance in 2020 and 2021, no test year is opened | The author's decision. Whether a network sees more than OU is the open half of the question. But version 1's Transformer saw less, and OU shows nothing in nearly five years. A signal as strong as that of OU in the first night would show in those two years |
| D16 | What does the failed Gate 4 mean for the verdicts? | OU has failed, because its signal is over before we can trade. Each network is judged by its own results after costs, and to lose less than OU is no success | The author's decision, before the first network was trained. The rules had no sentence for this case |
| D17 | What do the networks get to see? | What OU sees, and two things more: how each daily residual splits into night and day, and how unusual the volume of that day was. Both networks get the same | The author's decision. With the view of OU alone, they can hardly see more than OU. Gate 4 found the return in the night, and large stocks [return more after days with high volume](https://campbell.scholars.harvard.edu/publications/trading-volume-and-serial-correlation-stock-returns) |
| D18 | From which stocks do the networks learn? | From every index member of the day. They trade only the 100 | The author's decision, which changes D6 in this point. The signal is weak, and this gives almost five times as many examples. Companies that failed later are among them |
| D19 | Is 2026 opened in any case? | No. If every network has failed on 2022–2025, it stays closed | The author's decision. It could not change the verdict any more, and it is the only past year that no version has seen |
| D20 | What is left of Phase 8 if every strategy has failed? | The dashboard, without paper trading | The author's decision. Four weeks of trading something that failed would show nothing new |

## How we work

- One subphase at a time, in order. It is done when its *Done when* line is true.
- **Software decides every gate that has a number,** from a logged run and the pass marks in `configs/gates.yaml`
  (`sharpee gate`). The answer is in [`gates.md`](gates.md) before the next phase starts. A person adds what software can't judge.
- A failed gate sends us back to the phase it names, **at most twice**. After that we write up the negative result.
  Without a limit, the loops in the proposal become a search for a lucky setting.
- **All work is committed and pushed on the `overhaul` branch only.** `main` holds version 1, the fallback, and is not touched. The
  pull request stays a draft, and is merged only when the author decides that the overhaul has succeeded.
- **No download goes past 31 December 2025** until 7.5. Seeing 2026 early would spend the only unseen year.
- Raw prices are never committed. The repository is public, and the providers restrict sharing.

---

## Phase 0: Research design and scope

*Done. It settled what we are testing, and how it will be judged, before any result.*

- [x] **0.1 Clean start (new):** version 1 removed from this branch, versions pinned, and tests on GitHub at every push.
- [x] **0.2 Research specification:** [the question, the rules, the two datasets and every parameter](specification.md).
- [x] **0.3 Gate thresholds (new):** a pass mark for each gate, tried out on [simulated data](specification.md#gates).
- [x] **0.4 Settings:** every number is in `configs/` and checked when it is loaded. The code refuses any day after 2025.
- [x] **0.5 Experiment log (new):** every run gets a record that can't be changed or removed unnoticed.

**Gate 0** passed on 27 December 2026 ([answer](gates.md)).

## Phase 1: Data acquisition and feasibility

*Done. Free data is good enough.*

- [x] **1.1 Data sources:** [Alpaca and yfinance](data_sources.md) are connected, and the terms of every source are read.
  OpenBB is not used (D8).
- [x] **1.2 Small feasibility test:** [the proposal's seven questions for twelve stocks](../reports/feasibility.md). Alpaca has the
  companies that left the market, SVB included.
- [x] **1.3 Data fields:** [one form for all prices, and a permanent ID for each company](data_fields.md).
- [x] **1.4 Data decision:** [the whole index counted, day by day](../reports/coverage.md). Alpaca is the main source (D9).

**Gate 1** passed on 28 December 2026 ([answer](gates.md)).

## Phase 2: Data engineering and preprocessing

*Done. The [dataset](../reports/dataset.md) can be rebuilt exactly, and it catches its own errors.*

- [x] **2.1 Ingestion pipeline:** [every download](data_fields.md#downloads) is kept unchanged, and one altered byte is caught.
- [x] **2.2 Validation:** [rules and checks](data_checks.md) for all nine problems of the proposal. The open and the close are the
  official auctions.
- [x] **2.3 Storage:** [one command](data_fields.md#processed-data) builds the dataset, and builds it again with the same checksums.
- [x] **2.4 Corporate actions and delistings (new):** [total returns](data_checks.md#returns) that match Yahoo's adjusted close, and what
  the shares of every company that left [brought](data_checks.md#our-own-table).
- [x] **2.5 Full download (new):** the whole index, the [stocks of each month](data_fields.md#the-stocks-of-each-month), and a
  [written explanation](data_checks.md#checks) for every doubt that matters.

**Gate 2** passed on 29 December 2026 ([answer](gates.md)).

## Phase 3: Statistical foundation and rolling PCA

*Done. Three factors hold what stocks have in common, and they change slowly enough.*

- [x] **3.1 Returns:** [two tables](data_fields.md#the-returns-of-every-company) of all companies by day. One has what a signal may know, the
  other what a trade decided then earns.
- [x] **3.2 Rolling PCA:** the [factors and residuals](specification.md#factors-and-residuals) of each month, from a fit that has not seen its days.
- [x] **3.3 Compare PCA settings:** [eight settings and six measures](../reports/pca.md). Three factors instead of five, by a
  [rule](specification.md#choosing-the-pca-setting) that was fixed before.

**Gate 3** passed on 30 December 2026 ([answer](gates.md)).

## Phase 4: OU model and classical baseline

*Done, but Gate 4 is not passed. Residual prices return to their mean a little more than noise does, and that is over by the next open.*

- [x] **4.1 Residual price series:** the [fit](specification.md#the-ou-fit) of the last 60 residuals, corrected for the short window. Half-lives of
  10 and 20 days come out as 10 and 20, where version 1's fit gives 5.2 and 6.7.
- [x] **4.2 s-score:** the [published formula](specification.md#the-s-score). The correction is only for the half-lives that we report, because it
  would make the score worse.
- [x] **4.3 Trading signals:** the [trading rule](specification.md#the-trading-rule), with a [path worked by hand](../tests/test_ou.py).
- [x] **4.4 Is it real?** [The real market beside 100 noise runs](../reports/mean_reversion.md), and how well the signal ranks later returns.

**Gate 4** was not passed on 30 December 2026 ([answer](gates.md)).
**If no:** return to 3.3, at most twice. After that, Phase 5 still gets built, and Phase 6 starts only if you decide so
with this result in writing. After the first return, in which [none of 56 settings](../reports/pca_search.md) passed, the author went on to
Phase 5 (D11), and then to Phase 6 (D15).

## Phase 5: Portfolio construction and backtesting engine

*Done. The engine does not invent profit, and OU does not pay for its trading.*

- [x] **5.1 Portfolio construction:** [two books](specification.md#the-portfolio) from what a strategy wants, the full one and the small one with 15
  stocks. Both are hedged, inside every limit, and the same for every strategy.
- [x] **5.2 Execution:** [trades at the next opening](specification.md#how-a-book-is-traded), each one logged with its signal, its fill and its price.
- [x] **5.3 Costs:** [each kind on its own](specification.md#costs). An [account in shares and dollars](../tests/test_engine.py) comes to the same money
  in every scenario.
- [x] **5.4 Engine validation:** the proposal's eight points, each [tested](../tests/test_whole_chain.py) from raw prices to money.
- [x] **5.5 First OU result (new):** [2020 and 2021 beside 200 random portfolios](../reports/ou_baseline.md). Before costs, OU is as good as a middle
  one. After them, it loses 3.1% a year, and 4.2% in all open years since April 2017 (D14).

**Gate 5** passed on 31 December 2026 ([answer](gates.md)).

## Phase 6: Deep learning models

*Goal: find out whether a network sees something that OU misses. It starts although Gate 4 is not passed (D15).*

Both networks learn from every index member of the day (D18), and are tuned, frozen and judged on the 100 that we trade (D6). The development
stocks only show that the training code runs.

- [ ] **6.1 MLP** · `src/sharpee/models/mlp.py`
  - [ ] PyTorch: with the graphics card here, on which the Transformer learns much faster, and without it on GitHub.
  - [ ] Inputs, the same for both networks (D17): the night and the day part of the last 30 residuals, how unusual the volume of each day was,
    rolling volatility, the s-score and the OU parameters. Version 1 used only the residuals.
  - [ ] Output: one score per stock.
  - *Done when:* it earns money on the simulated market that reverts, and nothing on noise.
- [ ] **6.2 Transformer** · `src/sharpee/models/transformer.py`
  - [ ] Start with 30 days, 2 layers, 4 heads and size 64. Try 3 layers once, in tuning.
  - *Done when:* it passes the same two checks as the MLP.
- [ ] **6.3 Training objectives** · `src/sharpee/models/trainer.py`, `configs/training.yaml`
  - [ ] A first: predict the residual return after the next open.
  - [ ] B second: maximize Sharpe after costs.
  - [ ] Train B on the full book, because choosing 15 stocks has no useful gradient. So B itself learns from the 100. Judge A and B on both
    books.
  - *Done when:* A and B are compared on validation years, with the same portfolio, costs and seeds.
- [ ] **6.4 Safeguards**
  - [ ] Keep the splits in time order, with a gap at least as long as the input window.
  - [ ] Stop early on validation, use three seeds, and log gradients, loss, turnover and concentration.
  - [ ] Use a stock as a training example only on days when it was in the index.
  - *Done when:* a test shows that no input window crosses from one period into the next, and that no example comes from a
    day when its stock was outside the index.
- [ ] **6.5 Tune, then freeze (new)** · `configs/frozen/`
  - *Why added:* 7.1 says to freeze the parameters, and this is where it has to happen.
  - [ ] Try at most 8 settings per model, on fold 1 only. Choose by the average over seeds.
  - [ ] Commit the frozen settings with checksums.
  - *Done when:* a changed setting stops every later command.

**Gate 6: are the networks sound and frozen?** Pass mark in the [specification](specification.md#gates).
**If no:** simplify the model. Do not add settings beyond the limit.
**Then the early stop:** if neither frozen network finds anything that can still be traded in 2020 and 2021, no test year is opened, and only
the report (7.4) is left of Phase 7. The [rule](specification.md#what-the-study-can-conclude) is fixed.

## Phase 7: Walk-forward evaluation and robustness

*Goal: an honest answer, with its uncertainty.*

- [ ] **7.0 Publish the test plan (new)** · `docs/test_protocol.md`
  - *Why added:* rules written after the results can be bent to fit them. Version 1 did this well.
  - [ ] Name the strategy that counts as the main result, one main comparison for 2022–2025 and one for 2026. The verdicts are
    already in the specification.
  - [ ] State how small a difference the test can detect. In version 1, four years could detect a Sharpe difference of about
    1.3 between the Transformer and OU.
  - *Done when:* it is on GitHub before any test year is opened.
- [ ] **7.1 Walk-forward** · `src/sharpee/evaluation/walk_forward.py`
  - [ ] Run the four folds of the [specification](specification.md#periods), on the point-in-time set.
  - [ ] Run the development set as well, as a check and never as a result, to show how much its survivors flatter it.
  - *Done when:* one table shows every strategy, by year and for all years together.
- [ ] **7.2 Baselines** · `src/sharpee/strategies/`
  - [ ] Equal-weight, a market-neutral reference, random signals, OU, MLP and Transformer. Momentum is optional.
  - [ ] Define the market-neutral reference as a plain 5-day reversal, hedged the same way. It is the simplest version of
    our own idea.
  - *Done when:* all use the same portfolio, execution and cost code.
- [ ] **7.3 Metrics** · `src/sharpee/evaluation/metrics.py`
  - [ ] Sharpe, Sortino, drawdown, turnover, net return, beta, exposure, cost drag, concentration, PSR, DSR and
    block-bootstrap intervals.
  - [ ] Take the number of attempts for the DSR from the experiment log.
  - *Done when:* each metric matches an example by hand.
- [ ] **7.4 Robustness and report** · `reports/README.md`
  - [ ] Test the proposal's eight points: market regimes, higher costs, delays, PCA windows, number of factors, portfolio
    size (10, 15, 20 and full), seeds, and universe.
  - [ ] Show every variant, including those that look bad.
  - *Done when:* the report compares OU, MLP and Transformer, and each number points to a logged run.

- [ ] **7.5 Open 2026, once (new)** · `reports/final_test.md`
  - *Why added:* it is the only past year that no version of Sharpee has seen.
  - [ ] Only if at least one network can still succeed after 2022–2025 (D19).
  - [ ] Train the final fold and freeze it **before** any 2026 price is downloaded.
  - [ ] Check for look-ahead once more, then lift the date limit and download 2026 as a new snapshot.
  - [ ] Run every strategy once, on the point-in-time set only, and give each one its verdict from the specification.
  - *Done when:* the result is published, whatever it is.

**Gate 7: is the conclusion supported?** Pass mark in the [specification](specification.md#gates).
**If the models overfit:** the proposal's arrow goes back to Phase 6. That is allowed only while the test years are closed.
Once 7.1 has run, the result stands, and 7.5 is never repeated. Any later model is a new study, with new data.

## Phase 8: Dashboard and paper trading

*Goal: something people can open, and the only truly unseen test. If every strategy has failed, only the dashboard is built (D20).*

- [ ] **8.1 Dashboard** · `dashboard/app.py`
  - [ ] Five sections in Streamlit: Overview (equity, Sharpe, drawdown), Data (coverage, validation), PCA (eigenvalues,
    loadings, residuals), Strategies (OU, MLP and Transformer signals) and Portfolio (holdings, exposure, costs).
  - [ ] Show saved results only. Publish no raw prices.
  - *Done when:* a test checks that its numbers match the report.
- [ ] **8.2 Paper trading** · `src/sharpee/paper/`
  - [ ] Start after 7.5, because the models need recent prices as input.
  - [ ] After each close: download, validate, score, and save target weights **before** the next open.
  - [ ] Record the assumed fill, the real opening price, the costs and the slippage.
  - [ ] Mark a missed day as missed. Never fill it in later.
  - [ ] Commit each day's record, so that the timestamps prove it was not written afterwards.
  - *Done when:* 20 trading days in a row are recorded on time.
- [ ] **8.3 Live against expected (new)**
  - *Why added:* it is step 6 of the proposal's paper trading, and it needs a rule of its own.
  - [ ] Write down in advance the range of returns the backtest predicts.
  - [ ] Compare each month. One year can detect only a very large difference, so read it as a check, not as proof.
  - *Done when:* the dashboard shows the live record beside that range.

**Gate 8: does live trading match the backtest?** Pass mark in the [specification](specification.md#gates).

---

## Risks

| Risk | Response |
|---|---|
| There is no mean reversion beyond noise | Gate 4 finds out before any network is built. A clear "no" is a valid result |
| Next-open execution removes the profit | Measured in 4.4 and again in 5.5 |
| The small book follows the signal poorly | The full book is always shown beside it |
| Too many attempts on the same years | Limits in 3.3 and 6.5, the experiment log, and the DSR |
| The overhaul cannot be finished | Work goes back to version 1 on `main`, where only the first page got a note on 1 January 2027. Its data download needs one repair first: its index membership file was renamed on 21 December 2026 |
| 2026 is seen too early | The code refuses later dates until 7.5, and a test guards it |

## Sections 4 and 5 of the proposal

They were missing from the PDF, and the author sent them later, on 30 December 2026. Everything in them is done or planned.

**Section 4 is the folder structure.** Parts that are not built yet will get its names. These already have others:

| In the proposal | Here |
|---|---|
| `src/` | `src/sharpee/` |
| `statistics/returns.py` | `preprocessing/returns.py` |
| `statistics/rolling_pca.py`, `statistics/residuals.py` | `features/pca_residuals.py` |
| `strategies/ou.py` | The same for the trading rule. The fit is in `features/ou_fit.py`, because the networks use it too |
| `tracking/` | `registry.py` |
| `configs/ou.yaml` | `configs/strategies.yaml` |
| `experiments/` | `reports/runs/`, which holds the settings and results of each run |

**Section 5 is a checklist for [Phase 1](#phase-1-data-acquisition-and-feasibility).** All ten points are done.
