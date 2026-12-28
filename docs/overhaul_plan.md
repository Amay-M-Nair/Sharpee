# Sharpee overhaul plan

This plan turns the nine-phase proposal of 26 December 2026 into subphases with tasks, a finish line for each, and a
gate at the end of each phase. Phase and subphase numbers match the proposal. Anything marked **(new)** is not in the
proposal and says why it was added.

**Research question:** can statistical and deep learning models find mean-reverting opportunities in equity residuals,
and build a market-neutral portfolio with positive risk-adjusted returns after trading costs?

**The three rules**

1. No deep learning before the statistical baseline.
2. No performance claims from biased data.
3. No model gets special treatment in the backtester.

## Status

| Phase | Milestone | What it delivers | Subphases | Done |
|---|---|---|---|---|
| [0. Research design](#phase-0-research-design-and-scope) | | Clean start, specification, experiment log | 5 | 5 |
| [1. Data feasibility](#phase-1-data-acquisition-and-feasibility) | M1 | Decision on whether free data is good enough | 4 | 4 |
| [2. Data engineering](#phase-2-data-engineering-and-preprocessing) | M2 | Validated, versioned dataset | 5 | 0 |
| [3. Statistical foundation](#phase-3-statistical-foundation-and-rolling-pca) | M3 | Residuals and PCA report | 3 | 0 |
| [4. OU baseline](#phase-4-ou-model-and-classical-baseline) | M4 | Proof, or not, of mean reversion | 4 | 0 |
| [5. Portfolio and backtester](#phase-5-portfolio-construction-and-backtesting-engine) | M4 | Tested engine, first OU result | 5 | 0 |
| [6. Deep learning](#phase-6-deep-learning-models) | M5 | Frozen MLP and Transformer | 5 | 0 |
| [7. Evaluation](#phase-7-walk-forward-evaluation-and-robustness) | M6 | Research report, final test on 2026 | 6 | 0 |
| [8. Dashboard and paper trading](#phase-8-dashboard-and-paper-trading) | M6 | Dashboard, live paper record | 3 | 0 |

## What we already know

This is a new build that may reuse sound parts of version 1's code (D1). Four findings from version 1 change how the work
should be done.

**1. Version 1 has not shown that residuals mean-revert.** Its report says 95% of OU fits revert, with a median
half-life of 8.6 days. The same code run on pure random noise gives almost the same numbers (checked 26 December 2026,
60,000 simulated 60-day windows):

| | Fits with 0 < b < 1 | Pass the speed filter | Median half-life |
|---|---|---|---|
| Version 1, real residuals | 95.4–95.6% | 78.5–79.1% | 8.5–8.6 days |
| Pure noise | 95.5% | 78.2% | 8.9 days |

A short window makes any series look as if it reverts. The proposal's second challenge is therefore still open, and
Phase 4 has to compare every number with noise.

**2. Trading at the next open will probably hurt OU.** Version 1 trades at the same close it uses for the signal. One
extra day of delay cut OU's Sharpe on 2020–2023 from 0.94 to 0.36 before costs, and from +0.15 to −0.44 after 5 bps. The
next open lies between those two cases.

**3. A 10–20 stock portfolio loses the PCA hedge unless we rebuild it.** The PCA mapping spreads each hedge over nearly
every stock. In a simulated 100-stock market, version 1 holds about 97 of them:

| Book | Factor risk per $1 held, per year |
|---|---|
| Full book, as in version 1 | 0.0% |
| 15 largest positions, simply kept | 8.7% on average, 22.6% at worst |
| 15 largest positions, hedged again among themselves | 0.0% |

Hedging again works, but the new weights only partly follow the original signal (correlation 0.55). So the small book
needs its own step (5.1), and the full book stays as a reference.

**4. The years 2020–2025 are no longer unseen, but 2026 is.** Version 1 was tested on 2020–2025. It had also registered a
test on 2026, but work on it stopped on 26 December 2026, before that test could run. So 2026 can be our own final test, as long
as nobody looks at it early.

**What version 1 is used for.** Its lessons, and the parts of its code that are sound (D1). When a phase needs such a part, it
is copied over with its tests, corrected where version 1 was wrong, and has to pass the checks of this plan like new code. Old
results and tuned settings are not reused. Version 1 itself is no longer developed. It stays on `main` as the fallback if this
overhaul fails.

| Phase | What version 1 had | What the new build must do better | Code to reuse |
|---|---|---|---|
| 1–2 | Yahoo prices in dated snapshots | Raw prices, corporate actions, checksums, a second source, delisted companies | Only the monthly choice of stocks |
| 3 | Correlation PCA, 252 days, 5 factors | Compare settings and measure stability | Rolling PCA and residuals |
| 4 | OU rule | Prove mean reversion against noise | OU fit, s-score, trading rule, simulated markets |
| 5 | Trades at the signal's own close, about 97 stocks held | Fill at the next open, a 15-stock book, every cost separate | Full book, parts of the engine and its tests |
| 6 | Networks trained on Sharpe only | More MLP inputs, and forecast training to compare with | MLP, Transformer, Sharpe training, tuning |
| 7 | Test years 2020–2025 | New folds, more baselines | Walk-forward, most of the statistics |
| 8 | Dashboard | Data and PCA pages, paper trading | Parts of the dashboard |

## Decisions

D1 to D5 were settled on 26 December 2026, D6 and D7 a day later, D8 on 28 December, when D1 was also changed, and D9 on
29 December. The [specification](specification.md) holds the details, and it wins if the two differ.

| | Question | Decision | Why |
|---|---|---|---|
| D1 | Start from empty, or build on version 1? | A new build on the `overhaul` branch. Sound parts of version 1's code may be reused, one at a time. `main` keeps version 1 as the fallback, and is replaced only if the overhaul succeeds | The author's decision, changed on 28 December 2026. Before, no code was to be reused, but much of it still works and passes its tests. Ridge, gradient boosting and the temporal CNN are not rebuilt |
| D2 | What does "2016 onward" mean? | First trading decision in January 2016. Prices from October 2013 are used only as warm-up | Starting prices in 2016 loses the first 15 months to warm-up, or 27 months with a 504-day window |
| D3 | What is the unseen test? | 2026, opened once when everything is frozen (7.5). Then paper trading. The walk-forward on 2022–2025 is reported as reused years | See finding 4 |
| D4 | How large is the traded book? | 15 stocks, hedged again after selection, at most 10% each. The full book is reported beside it | See finding 3. Version 1's 2% limit would leave a 20-stock book at most 40% invested |
| D5 | Which 100 development stocks? | The list of 100 companies made on 26 December 2026 | Already chosen. It is added to the repository in 0.2 |
| D6 | Which stocks does each stage use? | The 100 development stocks only to build and debug. PCA, OU, both networks and the evaluation use the point-in-time universe | The author's decision. A model trained on survivors learns from companies that were known to do well |
| D7 | Which data sources? | Free ones only. Nothing in this plan needs a purchase | The author's decision: this is a personal project. Before D9, yfinance was to be the main source |
| D8 | Is OpenBB V5 used? | No. yfinance and Alpaca are called directly | The author's decision. For Yahoo, OpenBB only calls yfinance, and it has no connector for Alpaca. Its other free price sources, such as Cboe and Nasdaq, don't allow our use. It would also bring 117 packages instead of 22 |
| D9 | Which source is the main one? | Alpaca from 2016 on, for every company. yfinance gives the years before, and checks Alpaca's prices | The author's decision. Alpaca has all 706 companies of the index since 2016, and Yahoo lacks 128. If survivors came from one source and the others from another, their prices would differ in quality, and that alone could fake a result |

**Proposed folds.** Tuning uses fold 1 only.

| Fold | Train | Validate | Test | Training days (D2) | If prices start in 2016 |
|---|---|---|---|---|---|
| 1 | 2016–2019 | 2020–2021 | 2022 | 946 | 634 |
| 2 | 2016–2020 | 2021–2022 | 2023 | 1,199 | 887 |
| 3 | 2016–2021 | 2022–2023 | 2024 | 1,451 | 1,139 |
| 4 | 2016–2022 | 2023–2024 | 2025 | 1,702 | 1,390 |
| **Final test, once** | 2016–2023 | 2024–2025 | **2026** | 1,952 | 1,640 |

Training days are counted after a 60-day gap at the end of the training period, which is the longest input any model
sees. Validation ends with the same gap.

## How we work

- One subphase at a time, in order. A subphase is done when its *Done when* line is true.
- A phase ends at its gate. The answer is written in [`docs/gates.md`](gates.md) before the next phase starts, and a test
  checks that.
- **Software decides every gate that has a number.** Each phase adds its part of a `sharpee gate` command, which measures the
  result, compares it with `configs/gates.yaml` and writes the answer. What needs a person is written beside it. It refuses
  runs on the development set.
- **The development stocks are for building and debugging only.** Everything that estimates, trains, chooses or judges uses the
  point-in-time universe (D6).
- A failed gate sends us back to the phase it names, **at most twice**. After that we write up the negative result.
  Without a limit, the loops in the proposal become a search for a lucky setting.
- **All work is committed and pushed on the `overhaul` branch only. `main` is not touched.** It holds version 1, the fallback.
  The pull request stays a draft, and is merged only when the author decides that the overhaul has succeeded.
- **No download goes past 31 December 2025** until 7.5. Seeing 2026 early would spend the only unseen year.
- Raw prices are never committed. The repository is public, and the providers restrict sharing.

---

## Phase 0: Research design and scope

*Goal: decide what we are testing, and how it will be judged, before seeing any result.*

- [x] **0.1 Clean start (new)** · `pyproject.toml`, `src/`, `tests/`, `.github/workflows/`
  - *Why added:* a build from the start needs an empty branch and a tested skeleton before the first line of research.
  - [x] Remove version 1's code, settings, reports and dashboard from the `overhaul` branch only.
  - [x] Create the new folder structure, and pin the package versions.
  - [x] Run the tests and the linter on GitHub at every push.
  - *Done when:* a fresh clone installs with one command, the checks pass, and `main` is unchanged.
- [x] **0.2 Research specification** · `docs/specification.md`
  - [x] Write down the question, the three rules and the scope: US stocks, daily data, SPY as benchmark, no live money.
  - [x] Record D1 to D5, and add the list of 100 development stocks.
  - [x] Define two separate datasets: the 100 surviving **development** stocks, and the **point-in-time** set, the 100
    most traded S&P 500 members, chosen again each month, including companies that later left.
  - [x] Fix which of the two each stage uses (D6).
  - *Done when:* every parameter in the proposal's Phase 0 table has a final value.
- [x] **0.3 Gate thresholds (new)** · `docs/specification.md`, `scripts/calibrate_gates.py`
  - *Why added:* the proposal has gates but no numbers. A pass mark chosen after the result is not a test.
  - [x] Set a pass mark for each gate, and the wording for each possible result.
  - [x] Check on simulated data that noise fails, and that a real effect can pass.
  - *Done when:* each gate has a number or a yes/no rule, committed before Phase 1 starts.
- [x] **0.4 Settings** · `configs/`, `src/sharpee/config.py`
  - [x] One file per topic: data, PCA, strategies, portfolio, costs, evaluation and gates. Check every value when it is loaded.
  - [x] Set the cost levels.
  - [x] Refuse any date after 31 December 2025 until 7.5. The limit is in the code, so no settings file can lift it.
  - [x] Keep the settings and the specification the same, with a test.
  - *Done when:* a wrong or unknown setting stops the program with a clear message.
- [x] **0.5 Experiment log (new)** · `src/sharpee/registry.py`, `reports/runs/`
  - *Why added:* it appears in the proposal's architecture but in no phase. The Deflated Sharpe Ratio in 7.3 needs a
    count of every attempt, including OU's.
  - [x] Give each run a number and save its settings, seed, code version, dataset version, dates and results. Runs that fail
    or never finish are recorded too.
  - [x] Never overwrite a run, and notice any record that was changed or removed. `sharpee runs` checks this on GitHub at
    every push.
  - [x] Commit the records, so that the log survives this computer. Large tables stay local, with their checksums logged.
  - [x] Put the number of its run on every report, and check with a test that the specification's calibration tables equal
    the run they name.
  - [x] Record the universe of each run, and refuse to tune or to report results on the development set (D6).
  - *Done when:* a saved run opens again with the same numbers.

**Gate 0: is it clear what counts as success and as failure?** Pass mark in the [specification](specification.md#gates).
**Passed on 27 December 2026**, with two fixes ([answer](gates.md)).

## Phase 1: Data acquisition and feasibility

*Goal: find out whether free data is good enough. This is the biggest risk.*

- [x] **1.1 Data sources** · [`docs/data_sources.md`](data_sources.md), `src/sharpee/ingestion/`
  - [x] Write one interface that every provider implements, so that a provider can be replaced without touching PCA,
    OU or the models. It tells "this source has nothing" apart from "the request failed".
  - [x] Connect yfinance and Alpaca. `sharpee sources` tests both.
  - [x] Read the terms of a source before using it: may we store the data, and train models on it?
  - [x] Keep keys in a git-ignored `.env`.
  - [x] Decide whether OpenBB V5 is used: **no** (D8). yfinance and Alpaca are called directly.
  - *Done when:* each source has a page entry with its use, limits, adjustment method and storage terms.
- [x] **1.2 Small feasibility test** · `scripts/feasibility.py`, [`reports/feasibility.md`](../reports/feasibility.md)
  - [x] Open a free Alpaca account and put its key into `.env` (**you** do this, [here is how](data_sources.md#alpaca)).
  - [x] Write one test for every source. It compares the answers with company filings and official notices, and records
    what it could not test.
  - [x] Download AAPL, NVDA, JPM, XOM, PFE and SPY.
  - [x] Use two companies that left instead of one: Twitter (bought for cash in 2022) and SVB Financial (failed in 2023).
    They need different final returns.
  - [x] Add Meta, which changed its ticker from FB in 2022.
  - [x] Answer the proposal's seven questions for every stock and provider, in one table.
  - [x] Test Alpaca first, on companies that left: Twitter, SVB, Signature Bank, Celgene and Time Warner. **SVB decides:** no
    other free source has it, and Gate 1 does not pass without it. Alpaca has all five.
  - [x] Check that Alpaca's answers include the last day asked for, and that FB until 2021 is Facebook.
  - *Done when:* the table has no empty cell.
- [x] **1.3 Data fields** · [`docs/data_fields.md`](data_fields.md), `configs/index_members.csv`
  - [x] Fix the schema: date, raw open, high, low, close and volume, adjusted close, dividends, splits, security ID.
  - [x] Keep raw prices and corporate actions in separate tables.
  - [x] Give each company a permanent ID, because tickers are reused. Yahoo's `CPWR` is no longer Compuware.
  - [x] Turn Yahoo's prices back into prices as traded, for the $5 minimum. Splits from 2026 are already in them, but asking
    for those would open closed days. Comparing one open day with Alpaca gives the same factor.
  - *Done when:* the feasibility sample is stored in this schema.
- [x] **1.4 Data decision** · [`docs/gates.md`](gates.md), [`reports/coverage.md`](../reports/coverage.md)
  - [x] Ask Alpaca for each ticker of a company on its own, because it does not know every ticker change (1.3).
  - [x] Count how many member-days have prices, per year from 2016, for the whole index.
  - [x] Name every missing company and the reason.
  - [x] Let software answer Gate 1, with `sharpee gate 1`.
  - [x] Decide which source is the main one from 2016 on: **Alpaca** (D9). Every stock comes from the same source, whether it
    survived or not, and its terms allow personal use. Yahoo's ask for permission first. But
    [Alpaca's closing prices](data_sources.md#alpaca) are wrong on a few days, and it has none before 2016.
  - *Done when:* the coverage report and the decision are written.

**Gate 1: can free sources provide the required coverage?** Pass mark in the [specification](specification.md#gates).
**Passed on 28 December 2026** ([answer](gates.md)).

## Phase 2: Data engineering and preprocessing

*Goal: a dataset that can be rebuilt exactly, and that catches its own errors.*

- [ ] **2.1 Ingestion pipeline** · `src/sharpee/ingestion/`
  - [ ] Save each download in a new folder with its own ID. Never overwrite one.
  - [ ] Store a checksum per file and check it on opening.
  - [ ] Call `require_open` before every download, so that no provider can deliver 2026 early.
  - [ ] Send data that fails validation to a quarantine folder with an error report.
  - *Done when:* a second download leaves the first unchanged, and one altered byte is caught.
- [ ] **2.2 Validation** · `src/sharpee/validation/`
  - [ ] Check for all nine problems in the proposal: duplicates, missing sessions, invalid prices, jumps, wrong splits,
    odd volume, ticker changes, delistings and calendar differences.
  - [ ] Compare Yahoo with Alpaca from 2016, with extra care on opening prices, because we trade at the open, and on closing
    prices, because a wrong one looks like mean reversion.
  - [ ] Write a rule for days on which they disagree. Alpaca's minute prices show who is right, and they exist for companies that
    Yahoo lacks as well (1.4).
  - [ ] Look for prices that jump and come back the next day, such as Nordstrom's on 26 March 2018.
  - [ ] Never count a day without volume as a price.
  - [ ] Write a rule for days with unreliable opening prices before any strategy runs. On 24 January 2023, an error at the New
    York Stock Exchange skipped many opening auctions, and sources differ by up to 12% on that day's open.
  - [ ] Never fill a missing price with the previous close.
  - [ ] Apply the $5 minimum to the price **as traded that day**. Version 1 used the adjusted price, so a later split could
    remove a stock from the past.
  - *Done when:* each check catches an error planted on purpose.
- [ ] **2.3 Storage** · `data/`
  - [ ] Use the proposal's layout: `raw/<provider>/`, `processed/`, `reference/` and `manifests/`.
  - [ ] Record the source, date, adjustment method, symbol map and date range in each manifest.
  - [ ] Extend `.gitignore` to every folder with prices. Manifests hold no prices and may be committed.
  - *Done when:* one command rebuilds the processed data from a snapshot with identical checksums.
- [ ] **2.4 Corporate actions and delistings (new)** · `src/sharpee/preprocessing/`
  - *Why added:* it is a box in the proposal's pipeline without tasks, and Rule 2 depends on it.
  - [ ] Build total returns from raw prices, splits, dividends and spin-offs, and compare them with the provider's adjusted
    close. Alpaca's own is wrong for some spin-offs, and it lists takeovers only since about 2020.
  - [ ] Work out by hand what no list has right: Howmet's spin-off of 2020 is missing at Yahoo, TEGNA's of 2017 is wrong at
    Alpaca, and Johnson Controls' holders got shares and cash when it merged with Tyco in 2016.
  - [ ] Give every company that left a final return: the cash price for a takeover, the real last price for a failure. If
    it is unknown, use −30% and test −100%.
  - *Done when:* NVIDIA's splits, one spin-off, Twitter and SVB match a calculation by hand.
- [ ] **2.5 Full download (new)** · `reports/coverage.md`
  - *Why added:* the proposal forbids the full download before Gate 1 but never schedules it.
  - [ ] Download the 100 development stocks and SPY, then every index member since October 2013.
  - [ ] Build the point-in-time set month by month, using only what was known on the day of the choice.
  - [ ] Let the loader hand over the name of the universe with the prices, so that a run cannot be logged under the wrong one.
  - *Done when:* changing a future price changes nothing in any past universe.

**Gate 2: can the dataset be trusted and rebuilt?** Pass mark in the [specification](specification.md#gates).
**If no:** stay in Phase 2.

## Phase 3: Statistical foundation and rolling PCA

*Goal: remove what stocks have in common, and know how stable that removal is.*

- [ ] **3.1 Returns** · `src/sharpee/features/returns.py`
  - [ ] Signals: simple close-to-close total returns.
  - [ ] Profit: from the open after the signal to the next open, dividends included.
  - *Done when:* both match an example by hand that contains a split and a dividend.
- [ ] **3.2 Rolling PCA** · `src/sharpee/features/pca_residuals.py`
  - [ ] Each month: standardize inside the window, take the top factors, and compute `ε = (I − BQᵀ)R`.
  - [ ] Write the normalization of `Q` and `B` into the specification.
  - [ ] Support correlation PCA, covariance PCA and shrinkage.
  - *Done when:* it recovers planted factors in a simulated market, and changing future prices changes no past residual.
- [ ] **3.3 Compare PCA settings** · `notebooks/`, `reports/pca.md`
  - [ ] Use the point-in-time universe. Start from 100 stocks, 252 days, 5 factors and correlation. Change **one thing at a time**: 3, 8 or 10 factors,
    60 stocks, 504 days, covariance, shrinkage. That is 7 variants instead of 64 combinations.
  - [ ] Report the proposal's six measures: explained variance, eigenvalues, subspace stability, residual correlation,
    residual autocorrelation and factor exposure.
  - [ ] Use training years only, and only days **after** each fit. Inside the fitting window, residuals look too good.
  - [ ] Choose on these measures, never on profit. If two settings are close, take the simpler one.
  - *Done when:* one setting is fixed, with its reason.

**Gate 3: are the factors stable?** Pass mark in the [specification](specification.md#gates).
**If no:** try the next setting from 3.3.

## Phase 4: OU model and classical baseline

*Goal: find out whether there is any mean reversion to trade. This gate decides whether deep learning is worth building.*

- [ ] **4.1 Residual price series** · `src/sharpee/strategies/ou_strategy.py`
  - [ ] Add up the last 60 residuals per stock and fit an AR(1).
  - [ ] Correct the known bias of short windows, which makes everything look faster than it is.
  - *Done when:* on simulated paths with half-lives of 10 and 20 days, the corrected estimate is close to the truth.
    Version 1's fit gives 5.2 and 6.7.
- [ ] **4.2 s-score**
  - [ ] Compute `s = (x − μ) / σ_eq`, and skip stocks whose fit is not mean-reverting.
  - *Done when:* it matches an example by hand.
- [ ] **4.3 Trading signals** · `configs/baseline.yaml`
  - [ ] Enter beyond ±1.25, leave on the way back to equilibrium (−0.50 for longs, +0.75 for shorts), and reject half-lives
    over about 21 days.
  - [ ] Use only estimates available on that date.
  - *Done when:* a path worked by hand gives the expected trades.
- [ ] **4.4 Is it real?** · `reports/mean_reversion.md`
  - [ ] Measure on every S&P 500 member that has prices. The 100 alone are too few to show a modest effect.
  - [ ] Run the whole pipeline on at least 100 simulated markets whose residuals are pure noise, and put those numbers beside every
    real one: speed, half-life, autocorrelation, stability and signal frequency.
  - [ ] Measure how well the s-score ranks the next 1, 2, 5 and 10 days of residual returns.
  - [ ] Split the first day into overnight, which we cannot catch, and after the open, which we can.
  - [ ] Say plainly that version 1's 8.6-day half-life was not evidence, and why.
  - *Done when:* one page says how much mean reversion there is beyond noise. Profit follows in 5.5, once the engine exists.

**Gate 4: do residuals mean-revert?** Pass mark in the [specification](specification.md#gates).
**If no:** return to 3.3, at most twice. After that, Phase 5 still gets built, and Phase 6 starts only if you decide so
with this result in writing.

## Phase 5: Portfolio construction and backtesting engine

*Goal: an engine we trust more than any result it produces.*

- [ ] **5.1 Portfolio construction** · `src/sharpee/portfolio/`
  - [ ] Build the full reference book: map residual positions to stock weights with the PCA projection.
  - [ ] Add the small book: choose the 15 strongest positions, then find the nearest weights with no factor exposure and
    equal long and short sides.
  - [ ] Apply limits: total exposure at most 1, at most 10% per stock, turnover, minimum liquidity.
  - [ ] Report sector exposure. Free sector labels are today's, not historical, so they are for monitoring only.
  - [ ] Treat all signals alike (Rule 3). Version 1 centred model scores but not OU's, inside the portfolio code. Here,
    centring belongs to each strategy.
  - *Done when:* factor and net exposure are zero, within rounding, after every limit has been applied.
- [ ] **5.2 Execution** · `src/sharpee/backtest/engine.py`
  - [ ] Signal at the close of day `t`, fill at the open of `t+1`, profit until the open of `t+2`.
  - [ ] Log the signal time, fill time and fill price of each trade.
  - [ ] Keep the old position when a stock has no opening price.
  - *Done when:* a three-day example by hand matches, and a fill before its signal raises an error.
- [ ] **5.3 Costs** · `src/sharpee/backtest/costs.py`
  - [ ] Separate settings for commission, spread, slippage, market impact, borrow fee and financing.
  - [ ] A list of stocks that cannot be shorted. Free history does not exist, so reports state that assumption.
  - [ ] A switch for one extra day of delay.
  - *Done when:* the parts add up exactly to the difference between gross and net profit.
- [ ] **5.4 Engine validation** · `tests/`
  - [ ] One test for each of the proposal's eight points: look-ahead, timing, positions, turnover, costs, delistings,
    exposure limits and missing data.
  - [ ] OU earns money on a simulated market that reverts, and nothing before costs on noise.
  - *Done when:* all pass on GitHub at every push.
- [ ] **5.5 First OU result (new)** · `reports/ou_baseline.md`
  - *Why added:* the proposal asks for OU's returns in 4.4, before the engine that computes them exists.
  - [ ] Run OU on the point-in-time universe, on validation years 2020–2021, for both books, beside 200 random-signal portfolios.
  - [ ] Show profit before costs, each cost, and what is left, with and without the extra delay.
  - *Done when:* one command reproduces the page, and no test year has been opened.

**Gate 5: can the engine be trusted?** Pass mark in the [specification](specification.md#gates).
**If no:** stay in Phase 5. Nothing that follows is meaningful.

## Phase 6: Deep learning models

*Goal: find out whether a network sees something that OU misses.*

Both networks are trained, tuned and frozen on the point-in-time universe (D6). The development stocks only show that the
training code runs.

- [ ] **6.1 MLP** · `src/sharpee/models/mlp.py`
  - [ ] Inputs: the last 30 residuals, rolling volatility, the s-score and the OU parameters. Version 1 used only the
    residuals.
  - [ ] Output: one score per stock.
  - *Done when:* it earns money on the simulated market that reverts, and nothing on noise.
- [ ] **6.2 Transformer** · `src/sharpee/models/transformer.py`
  - [ ] Start with 30 days, 2 layers, 4 heads and size 64. Try 3 layers once, in tuning.
  - *Done when:* it passes the same two checks as the MLP.
- [ ] **6.3 Training objectives** · `src/sharpee/training/`
  - [ ] A first: predict the residual return after the next open.
  - [ ] B second: maximize Sharpe after costs.
  - [ ] Train B on the full book, because choosing 15 stocks has no useful gradient. Judge A and B on both books.
  - *Done when:* A and B are compared on validation years, with the same portfolio, costs and seeds.
- [ ] **6.4 Safeguards**
  - [ ] Keep the splits in time order, with a gap at least as long as the input window.
  - [ ] Stop early on validation, use three seeds, and log gradients, loss, turnover and concentration.
  - [ ] Use a stock as a training example only in the months when it was in the universe.
  - *Done when:* a test shows that no input window crosses from one period into the next, and that no example comes from a
    month when its stock was outside the universe.
- [ ] **6.5 Tune, then freeze (new)** · `configs/frozen/`
  - *Why added:* 7.1 says to freeze the parameters, and this is where it has to happen.
  - [ ] Try at most 8 settings per model, on fold 1 only. Choose by the average over seeds.
  - [ ] Commit the frozen settings with checksums.
  - *Done when:* a changed setting stops every later command.

**Gate 6: are the networks sound and frozen?** Pass mark in the [specification](specification.md#gates).
**If no:** simplify the model. Do not add settings beyond the limit.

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
  - [ ] Run the four folds from the table above, on the point-in-time set.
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
  - [ ] Train the final fold and freeze it **before** any 2026 price is downloaded.
  - [ ] Check for look-ahead once more, then lift the date limit and download 2026 as a new snapshot.
  - [ ] Run every strategy once, on the point-in-time set only, and give each one its verdict from the specification.
  - *Done when:* the result is published, whatever it is.

**Gate 7: is the conclusion supported?** Pass mark in the [specification](specification.md#gates).
**If the models overfit:** the proposal's arrow goes back to Phase 6. That is allowed only while the test years are closed.
Once 7.1 has run, the result stands, and 7.5 is never repeated. Any later model is a new study, with new data.

## Phase 8: Dashboard and paper trading

*Goal: something people can open, and the only truly unseen test.*

- [ ] **8.1 Dashboard** · `app/`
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
| Free data misses failed companies | Gate 1 is passed: Alpaca has all three that failed while in the index |
| Yahoo drops more companies over time | Alpaca keeps them, and 2.1 stores every download for good |
| Wrong prices look like mean reversion | Two sources, compared day by day in 2.2 |
| The small book follows the signal poorly | The full book is always shown beside it |
| Too many attempts on the same years | Limits in 3.3 and 6.5, the experiment log, and the DSR |
| The overhaul fails | Work goes back to `main`, which is unchanged. Version 1's data download needs one repair first: its index membership file was renamed on 21 December 2026 |
| 2026 is seen too early | The code refuses later dates until 7.5, and a test guards it |

## Gaps in the proposal

- The PDF goes from section 3 to section 6, so sections 4 and 5 are missing. If they contain requirements, they still
  have to be added.
- The top of the storage diagram in 2.3 is cut off. The visible part is used here.
