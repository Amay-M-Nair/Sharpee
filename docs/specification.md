# Research specification

What Sharpee tests, on which data, and under which rules. The [overhaul plan](overhaul_plan.md) says how it gets built.
A change to this file after Phase 1 starts goes in the [change log](#change-log), with its reason.

## Question

> Can statistical and deep learning models identify mean-reverting opportunities in equity residuals, and construct a
> market-neutral portfolio that produces positive risk-adjusted returns after transaction costs?

A *residual* is the part of a stock's daily return that common market movements do not explain. Sharpee is not a
stock-price prediction project.

## Rules

1. **No deep learning before the statistical baseline.** If OU finds no stable mean reversion, we first find out why.
2. **No performance claims from biased data.** Claims need point-in-time membership, delisted companies and their final
   returns.
3. **No model gets special treatment in the backtester.** Every strategy has the same execution, costs, limits and
   evaluation.

## Scope

| In | Out |
|---|---|
| US stocks, daily data | Intraday data, other countries, other asset classes |
| Long and short positions, hedged against common factors | Forecasting prices for their own sake |
| Backtests, then paper trading | Live money |
| OU, MLP, Transformer and simple baselines | Version 1's ridge, gradient boosting and temporal CNN |

Nothing here rests on results or tuned settings of [version 1](https://github.com/Amay-M-Nair/Sharpee/tree/v1.0).

## Parameters

| Parameter | Final value | Why |
|---|---|---|
| Market | US equities | |
| Historical period | Trading decisions from January 2016. Prices from October 2013, as warm-up only (D2) | The first decision needs up to 564 earlier days: 504 for PCA and 60 for OU |
| Initial development universe | The 100 companies in [`development_universe.csv`](../configs/development_universe.csv) (D5) | Chosen on 26 December 2026 |
| Benchmark | SPY | Also defines the trading calendar |
| Frequency | Daily | |
| PCA lookback | 252 trading days | 3.3 compares it with 504 and may replace it, by the rule written there |
| Statistical baseline | Ornstein–Uhlenbeck, fitted on 60 days | |
| Neural models | MLP, then a compact Transformer | |
| Portfolio size | 15 stocks, at most 10% each, total exposure at most 1 (D4) | Inside the proposed 10–20. 7.4 also tests 10, 20 and the full book |
| Initial deployment | Backtest, one final test on 2026, then paper trading (D3) | |
| Framework | Python 3.11, pandas, PyTorch | Data sources are called directly, without OpenBB (D8) |

## The two datasets

They are stored, run and reported separately.

| | Development set | Point-in-time set |
|---|---|---|
| **Purpose** | Build and debug the code | Everything that estimates, trains, chooses or judges |
| **Stocks** | The same 100 companies throughout | The 100 most traded S&P 500 members, chosen again each month |
| **Companies that left the market** | None | Included, with their final return |
| **Known bias** | Large. The companies were chosen in 2026, when it was known who had done well | Only from prices that no source has, listed by name |
| **Label on every result** | "Development set, survivors only" | Share of member-days that have prices |

**Which stage uses which:**

| Stage | Universe | Purpose | In the plan |
|---|---|---|---|
| Initial development | 100 surviving stocks | Build and debug | While code is being written, in any phase |
| Statistical baseline | Point-in-time universe | Estimate PCA and OU | 3.3, 4.4 and 5.5, with Gates 3 and 4 |
| MLP training | Point-in-time universe | Learn residual patterns | 6.1 and 6.3–6.5 |
| Transformer training | Point-in-time universe | Learn temporal dependencies | 6.2–6.5 |
| Final evaluation | Point-in-time universe | Compare strategies fairly | Phase 7, 2026 included |

- **The development set decides nothing.** No setting, gate or trained model may come from it. It appears in one report only
  (7.1), to show how much survivors flatter a result.
- **Training on the point-in-time universe** means that a stock is an example only in the months when it was in the universe.
  Its earlier prices may be used as input. A company that later failed or was bought stays in until its last day, with its
  final return.
- **Gate 4 uses every index member of the day**, not only the 100. That is point-in-time as well.
- **The experiment log enforces this.** Every run on market data names its universe, and a tuning run or a result on anything
  but the point-in-time universe is refused.

**Prices come from free sources only.** Alpaca is the main source from 2016 on, for every company (D9). So those that left the
market are treated like those that are still listed. yfinance gives the years before 2016, and checks Alpaca's prices.
[Data sources](data_sources.md) says what each one offers and allows.

| Share of index member-days with prices | 2016 | 2018 | 2020 | 2022 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| yfinance | 80.7% | 86.7% | 91.1% | 93.4% | 95.8% | 97.2% |
| Alpaca | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

Counted for the [coverage report](../reports/coverage.md) (run 0008).

- **Why it matters.** Without the stocks that fell and never came back, prices can look more mean-reverting than they were.
  Gate 1 therefore asks for the same coverage in the training years as in the test years, and every PCA, OU and training result
  shows its coverage for each year it uses.
- **What stays weak.** Alpaca starts in January 2016, and yfinance lacks 107 of the 504 members of that time. Those without
  older prices from elsewhere cannot be chosen before about April 2017, because PCA and OU need 312 days first.

**Choosing the point-in-time set.** On the last trading day of each month, using only what was known then, a stock qualifies if it

1. is a member of the S&P 500 on that day,
2. has prices on at least 98% of the days that PCA and OU need (312, or 564 with the longer PCA window),
3. closed above $5, at the price as it traded that day.

The 100 with the highest median daily dollar volume over the last 20 days form the universe for the next month. A stock
that stops trading during the month is closed at its final price.

The development set follows rules 2 and 3 as well.

**Stocks that need care.** Membership records checked on 26 December 2026:

| Ticker | Issue |
|---|---|
| META | Traded as FB until June 2022. Version 1 missed this, and had no Facebook signals from January 2020 to June 2022 |
| BKNG | Traded as PCLN until February 2018 |
| LIN | Entered the index in November 2018. Praxair (PX), its predecessor, left on 31 October 2018 |
| AMD | Not an index member in January 2016. It is in the development set because we know how it did later |

They must be followed by company, not by ticker (1.3). [Data fields](data_fields.md#companies) says how.

**The membership source is pinned to one exact version.** The `fja05680/sp500` project renamed its file on 21 December
2026 and rebuilt its history in the same week. Up to 45 members per year differ between the two versions for 2008–2017,
and none from 2020 on. The project uses its own copy, with permanent company IDs and corrected dates:
[`index_members.csv`](../configs/index_members.csv).

## Timing

| Step | When |
|---|---|
| Compute the signal | After the close of day `t` |
| Fill the trade | At the open of day `t+1` |
| Earn the return | From the open of `t+1` to the open of `t+2`, dividends included |

The open and the close are the official auctions on the stock's main exchange. A stock without an opening auction is not traded
that day ([data checks](data_checks.md)). New shares from a spin-off count as sold at their first opening price. A company that leaves
the market brings what its holders got, or −30% if nobody knows.

## Costs

These are assumptions, not quotes from a broker. Every strategy pays the same, and the main result uses `base`.

| Scenario | Per dollar traded, one-way | Borrowing for shorts, per year | Extra days of delay |
|---|---|---|---|
| `base` | 5 bps | 0.5% | 0 |
| `free` | 0 bps | 0.0% | 0 |
| `double` | 10 bps | 1.0% | 0 |
| `severe` | 20 bps | 5.0% | 0 |
| `extreme_borrow` | 5 bps | 10.0% | 0 |
| `late` | 5 bps | 0.5% | 1 |

The 5 bps are commission 0.5, spread 1.5 and slippage 3.0. Most of it is slippage, because we trade at the open, when prices
are least settled. The base level is the same as in version 1.
About half of the book is short, so a borrowing fee of 10% costs roughly 5% of the book per year.

## Periods

| Fold | Train | Validate | Test | Training days |
|---|---|---|---|---|
| 1 (the only one used for tuning) | 2016–2019 | 2020–2021 | 2022 | 946 |
| 2 | 2016–2020 | 2021–2022 | 2023 | 1,199 |
| 3 | 2016–2021 | 2022–2023 | 2024 | 1,451 |
| 4 | 2016–2022 | 2023–2024 | 2025 | 1,702 |
| **Final test, once** | 2016–2023 | 2024–2025 | **2026** | 1,952 |

- **Gap.** The last 60 trading days of each training and validation period are dropped. That is the longest input any model
  sees: the OU fit behind the s-score. A longer input would need a longer gap.
- **2022–2025 are reused years.** Version 1 was tested on them, so results there are never called unseen.
- **2026 is the final test, opened once.** No version of Sharpee has been run on it. Version 1 had registered a test on
  2026, but work on it stopped on 26 December 2026, before that test could run. No 2026 price is downloaded until every setting
  is frozen and the test plan is public (7.5).
- **Only the point-in-time set is used on 2026.** The development stocks were chosen at the end of that year.
- **Paper trading comes after that**, on days that have not happened yet.

## Gates

Each phase ends with a gate. The answer is written in `docs/gates.md` before the next phase starts. These pass marks were set
on 26 December 2026, before any data was downloaded, and Gate 1 was made stricter a day later. The numbers are also in
[`gates.yaml`](../configs/gates.yaml), where the code reads them, and a test keeps both the same.

| Gate | Question | Pass mark |
|---|---|---|
| 0 | Is it clear what counts as success and as failure? | A reader can tell from this file alone |
| 1 | Can free sources provide the required coverage? | At least 95% of index member-days have prices in each year from 2016 to 2025, **and** no company that failed while in the index in those years is missing |
| 2 | Can the dataset be trusted and rebuilt? | Every validation check passes or has a written explanation, **and** a rebuild gives the same checksums |
| 3 | Are the factors stable? | Average month-to-month factor overlap of at least 0.95, **and** an average correlation between residuals and SPY below 0.10 |
| 4 | Do residuals mean-revert? | More fits pass the speed filter than in 95% of noise runs, **and** the signal's ranking of returns after the next open is positive, with its 95% interval above zero |
| 5 | Can the engine be trusted? | Every engine test passes, **and** 200 random-signal books make zero before costs on average, within two standard errors |
| 6 | Are the networks sound and frozen? | On a simulated market that reverts, both earn money after costs, with the 95% interval above zero. On noise, the interval before costs includes zero. Every setting is frozen with a checksum |
| 7 | Is the conclusion supported? | Every number points to a logged run, **and** the wording follows the tables below |
| 8 | Does live trading match the backtest? | 20 trading days in a row recorded on time, average turnover inside the middle 90% of the backtest's 20-day periods, **and** fills no worse on average than the slippage assumed |

**For Gate 1,** a member-day has a price if at least one free source has it and shares were really traded. Three companies failed
while in the index, here with their last day of trading: SVB Financial Group (9 March 2023), Signature Bank (10 March 2023)
and First Republic Bank (28 April 2023).

**How Gates 3 and 4 are measured**

- Both use 2016–2021 only. Everything is measured on days after each PCA fit.
- *Factor overlap* is the share of one month's five-factor space that the next month's fit keeps, from 0 to 1.
- Gate 4 uses **every** S&P 500 member that has prices, not only the 100 in the universe. The result for the 100 is reported
  beside it.
- The noise runs go through the whole pipeline, PCA included, on simulated markets without mean reversion. There are at
  least 100 of them.

**Why these numbers.** [`calibrate_gates.py`](../scripts/calibrate_gates.py) tests both gates on simulated data (run 0002):

| Gate 3, simulated market | Average overlap | Correlation with the market | Passes |
|---|---|---|---|
| Factors never change | 0.991 | 0.012 | Yes |
| Factors lose half their memory in 1 year | 0.981 | 0.029 | Yes |
| Factors lose half their memory in 3 months | 0.934 | 0.027 | No |

The correlation barely reacts to unstable factors. It is kept because it shows a broken hedge.

| Gate 4, simulated effect | Yearly Sharpe before costs, 100 stocks | Passes with 100 stocks | Passes with 450 stocks |
|---|---|---|---|
| None, pure noise | 0.0 | 1% | 0% |
| Weak | 0.3 | 2% | 12% |
| Modest | 0.6 | 22% | 75% |
| Clear | 1.1 | 82% | 100% |

The simulated stocks are independent of each other, so the real gate will be somewhat weaker. A weak effect will probably
be missed. That is acceptable, because it could not pay for its trading either: 5 bps cost version 1's OU rule about 0.8 of
Sharpe a year.

## What the study can conclude

**Each strategy gets its own verdict:** OU, the MLP and the Transformer. Which one counts as the main result is named in 7.0,
before any test year is opened.

**Step 1: judge each period.** This uses the Sharpe ratio after costs, on the point-in-time set with the 15-stock book, and
its 95% block-bootstrap interval. *Above zero* means that the whole interval is, even its low end.

| 2022–2025, reused years | Result | Wording |
|---|---|---|
| Interval above zero, and Deflated Sharpe Ratio of at least 0.95 | Good | "It survived costs on reused years" |
| Interval below zero | Bad | "It does not survive costs" |
| Anything else | In between | "We cannot tell" |

| 2026, unseen | Result | Wording |
|---|---|---|
| Interval above zero | Good | "It survived costs on unseen data" |
| Interval below zero | Bad | "It lost money on unseen data" |
| Anything else | In between | "One year does not settle it" |

**Step 2: combine both periods into one verdict.** Until 2026 has been opened, only the wording for 2022–2025 may be used.

| Verdict | When | Wording |
|---|---|---|
| **Success** | Both periods are good | "It survived costs, and unseen data confirmed it" |
| **Promising** | One is good, the other is in between | "It survived costs in one of two periods, which is not proof" |
| **No answer** | Both are in between | "We cannot tell" |
| **Failure** | Gate 4 finds nothing beyond noise, after at most two retries | "We found no mean reversion beyond noise" |
| **Failure** | Either period is bad | "It does not survive costs" |

**What to expect.** The error of a yearly Sharpe ratio is about 0.5 over four years and 1.0 over one year. A strategy has to
show a Sharpe of about 1.0 on 2022–2025, and about 2.0 on 2026, before its interval clears zero. *No answer* is therefore the
most likely verdict, even for a strategy that works. Each result is reported whatever it is.

## Conventions

- Returns are simple, not logarithmic, and a year has 252 trading days.
- Costs are in basis points per dollar traded, counting buys and sells.
- Every setting is in [`configs/`](../configs/). A wrong or unknown one stops the program.
- Every run is logged in [`reports/runs/`](../reports/runs/) with its settings, seed, code version and dataset version, even
  if it fails. Only committed code can be run for the log.
- A missing price stays missing. It is never filled with the previous close.

## Decided later

| What | Where |
|---|---|
| Which strategy counts as the main result, the main comparison, and the smallest difference it can detect | 7.0, before any test year is opened |

## Change log

| Date | Change | Reason |
|---|---|---|
| 26 December 2026 | First version | |
| 26 December 2026 | Gap of 60 days instead of the 30 first planned | The s-score and OU inputs planned for the MLP look back 60 days |
| 26 December 2026 | 2026 is the final test, before paper trading | Work on version 1 stopped before its registered 2026 test was run |
| 26 December 2026 | Pass marks set. Gate 3 now asks for an overlap of 0.95, and Gate 4 uses all index members | On simulated data, the first proposal for Gate 3 could not fail, and Gate 4 on 100 stocks missed most modest effects |
| 27 December 2026 | Cost levels set | Planned for 0.4 |
| 27 December 2026 | Borrowing fee of 5% in the severe scenario instead of 2%, and a new scenario at 10% | The author's cost sheet |
| 27 December 2026 | Each stage has a fixed universe: PCA, OU and both networks are estimated and trained on the point-in-time set. The "final set" is now called the point-in-time set | The author's table. Before, only performance claims were tied to it |
| 27 December 2026 | Free data sources only | The author's decision: this is a personal project |
| 27 December 2026 | Gate 1 asks for 95% coverage from 2016 on, not only from 2022 | PCA, OU and the networks learn from 2016–2021, so missing companies matter there too. Coverage had been measured by then, but no result |
| 27 December 2026 | Each strategy gets one verdict, which combines 2022–2025 with 2026 | Two points were unclear at Gate 0. A strategy could fail on 2022–2025 and still be called confirmed because of 2026, and nothing said whose result counts |
| 28 December 2026 | Sound parts of version 1's code may be reused, once they pass this project's checks. Before, everything was to be written from the start | The author's decision. Much of that code still works, and about half of the open steps can start from it |
| 28 December 2026 | OpenBB V5 is no longer part of the framework. Data sources are called directly | The author's decision. For Yahoo, OpenBB only calls yfinance, and it has no connector for Alpaca. Its other free price sources, such as Cboe and Nasdaq, don't allow our use |
| 29 December 2026 | The list of index members is a corrected copy in `configs/`, with a permanent ID for each company | Four ticker changes in the source were a day off, and seven tickers passed to another company without a note |
| 29 December 2026 | Gate 1 names the three companies that failed while in the index, and says when a member-day has a price | Software needs both to answer the gate. The pass marks are the same |
| 29 December 2026 | Alpaca is the main source from 2016 on, instead of yfinance | The author's decision. It has every company of the index, while Yahoo lacks 128 of 706 and drops more as they leave the market |
| 29 December 2026 | Spin-offs count at the new company's first opening price, and a company that leaves the market brings what its holders got | "Final return" was not defined, and spin-offs were not mentioned |
| 29 December 2026 | The open and the close are defined as the official auctions | On 13% of the days, the daily open is another exchange's first trade and more than 0.1% off. An order for the open is filled in the auction |
