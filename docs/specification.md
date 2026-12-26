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

Everything is written from the start (D1). [Version 1](https://github.com/Amay-M-Nair/Sharpee/tree/v1.0) is a reference
for comparison only.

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
| Initial deployment | Backtest, then paper trading from 2027 (D3) | |
| Framework | Python 3.11, PyTorch, OpenBB V5 | Providers that OpenBB does not cover are called directly |

## The two datasets

They are stored, run and reported separately.

| | Development set | Final set |
|---|---|---|
| **Purpose** | Build and debug the code | Every performance claim |
| **Stocks** | The same 100 companies throughout | The 100 most traded S&P 500 members, chosen again each month |
| **Companies that left the market** | None | Included, with their final return |
| **Known bias** | Large. The companies were chosen in 2026, when it was known who had done well | Only from prices that no source has, listed by name |
| **Label on every result** | "Development set, survivors only" | Share of member-days that have prices |

**Choosing the final set.** On the last trading day of each month, using only what was known then, a stock qualifies if it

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

They must be followed by company, not by ticker (1.3).

**The membership source is pinned to one exact version.** The `fja05680/sp500` project renamed its file on 21 December
2026 and rebuilt its history in the same week. Up to 45 members per year differ between the two versions for 2008–2017,
and none from 2020 on.

## Timing

| Step | When |
|---|---|
| Compute the signal | After the close of day `t` |
| Fill the trade | At the open of day `t+1` |
| Earn the return | From the open of `t+1` to the open of `t+2`, dividends included |

## Periods

| Fold | Train | Validate | Test | Training days |
|---|---|---|---|---|
| 1 (the only one used for tuning) | 2016–2019 | 2020–2021 | 2022 | 946 |
| 2 | 2016–2020 | 2021–2022 | 2023 | 1,199 |
| 3 | 2016–2021 | 2022–2023 | 2024 | 1,451 |
| 4 | 2016–2022 | 2023–2024 | 2025 | 1,702 |

- **Gap.** The last 60 trading days of each training and validation period are dropped. That is the longest input any model
  sees: the OU fit behind the s-score. A longer input would need a longer gap.
- **2022–2025 are reused years.** Version 1 was tested on them, so results there are never called unseen.
- **2026 is not a test year here.** It belongs to version 1's
  [registered replication](https://github.com/Amay-M-Nair/Sharpee/blob/v1.0/docs/holdout_2026.md). No 2026 price is
  downloaded before that is finished. Afterwards, 2026 is only recent history for paper trading.
- **Paper trading from 2027 is the unseen test.**

## What the study can conclude

| Result | Decided at | Wording |
|---|---|---|
| Residuals behave like noise | Gate 4 | "We found no mean reversion beyond noise" |
| They revert, but costs take the profit | Phase 7 | "There is mean reversion, but it does not survive costs" |
| A strategy earns money after costs on 2022–2025 | Phase 7 | "It survived costs on reused years", with its interval |
| It also holds up in paper trading | Phase 8 | "Consistent with the backtest on unseen days", with its interval |
| The interval is too wide to say | Phases 7 and 8 | "We cannot tell" |

Each of these is a valid result, and it is reported whatever it is.

## Conventions

- Returns are simple, not logarithmic, and a year has 252 trading days.
- Costs are in basis points per dollar traded, counting buys and sells.
- Every run records its settings, seed, code version and dataset version (0.5).
- A missing price stays missing. It is never filled with the previous close.

## Decided later

| What | Where |
|---|---|
| Pass mark for each gate | 0.3, before Phase 1 starts |
| Cost levels | 0.4 |
| The main comparison and the smallest difference it can detect | 7.0, before any test year is opened |

## Change log

| Date | Change | Reason |
|---|---|---|
| 26 December 2026 | First version | |
| 26 December 2026 | Gap of 60 days instead of the 30 first planned | The s-score and OU inputs planned for the MLP look back 60 days |
