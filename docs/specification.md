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
| Historical period | Trading decisions from January 2016. Prices from October 2013, as warm-up only (D2) | The first decision needs 60 residuals, which go back to October 2015. The PCA of that month needs up to 504 days before it |
| Initial development universe | The 100 companies in [`development_universe.csv`](../configs/development_universe.csv) (D5) | Chosen on 26 December 2026 |
| Benchmark | SPY | Also defines the trading calendar |
| Frequency | Daily | |
| PCA lookback | 252 trading days, with 3 factors | Chosen in 3.3 ([report](../reports/pca.md)) |
| Statistical baseline | Ornstein–Uhlenbeck, fitted on 60 days | |
| Neural models | MLP, then a compact Transformer | |
| Portfolio size | 15 stocks, at most 10% each, total exposure at most 1 (D4) | Inside the proposed 10–20. 7.4 also tests 10, 20 and the full book |
| Initial deployment | Backtest, one final test on 2026, then paper trading (D3) | |
| Framework | Python 3.11, pandas, PyTorch | Data sources are called directly, without OpenBB (D8) |

## The two datasets

They are stored, run and reported separately.

| | Development set | Point-in-time set |
|---|---|---|
| **Purpose** | Build and debug the code | Everything that estimates, chooses or judges. The networks also learn from the rest of the index (D18) |
| **Stocks** | The same 100 companies throughout | The 100 most traded S&P 500 members, chosen again each month |
| **Companies that left the market** | None | Included, with their final return |
| **Known bias** | Large. The companies were chosen in 2026, when it was known who had done well | Only from prices that no source has, listed by name |
| **Label on every result** | "Development set, survivors only" | Share of member-days that have prices |

**Which stage uses which:**

| Stage | Universe | Purpose | In the plan |
|---|---|---|---|
| Initial development | 100 surviving stocks | Build and debug | While code is being written, in any phase |
| Statistical baseline | Point-in-time universe | Estimate PCA and OU | 3.3, 4.4 and 5.5, with Gates 3 and 4 |
| MLP training | Every index member of the day | Learn residual patterns | 6.1 and 6.3–6.5 |
| Transformer training | Every index member of the day | Learn temporal dependencies | 6.2–6.5 |
| Final evaluation | Point-in-time universe | Compare strategies fairly | Phase 7, 2026 included |

- **The development set decides nothing.** No setting, gate or trained model may come from it. It appears in one report only
  (7.1), to show how much survivors flatter a result.
- **The networks learn from every index member of the day** (D18), and trade only the 100. In the first fold, that gives them 444,132 examples
  instead of 94,482 (run 0022). A stock is an example only on days when it was in the index. Its earlier prices may be used as input. A
  company that later failed or was bought stays in until its last day, with its final return.
- **Gate 4 and the [early stop](#what-the-study-can-conclude) use every index member of the day** as well, not only the 100. That is
  point-in-time, too.
- **The experiment log enforces this.** Every run on market data names its universe, and a tuning run or a result on anything
  but the point-in-time universe is refused.

**Prices come from free sources only:** Alpaca from 2016 on, for every company (D9), and yfinance before
([data sources](data_sources.md)). So companies that left the market are treated like those that are still listed.

| Share of index member-days with prices | 2016 | 2018 | 2020 | 2022 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| yfinance | 80.7% | 86.7% | 91.1% | 93.4% | 95.8% | 97.2% |
| Alpaca | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

Counted for the [coverage report](../reports/coverage.md) (run 0008).

- **Why it matters.** Without the stocks that fell and never came back, prices can look more mean-reverting than they were.
  Gate 1 therefore asks for the same coverage in the training years as in the test years, and every PCA, OU and training result
  shows its coverage for each year it uses.
- **What stays weak.** Alpaca starts in January 2016, and yfinance lacks 107 of the 504 members of that time, because it drops
  companies that leave the market. Without older prices, they can only be chosen from April 2017 on, as PCA and OU need 312 days
  first. So the stocks chosen before are those that survived, and these 15 months are [for training only](#periods).

**Choosing the point-in-time set.** On the last trading day of each month, using only what was known then, a stock qualifies if it

1. is a member of the S&P 500 on that day,
2. has prices on at least 98% of the days that PCA and OU need (312, or 564 with the longer PCA window),
3. closed above $5, at the price as it traded that day.

The 100 with the highest median daily dollar volume over the last 20 days form the universe for the next month. A stock
that stops trading during the month is closed at its final price.

The development set follows rules 2 and 3 as well.

**Stocks are followed by company, not by ticker.** Who was in the index on which day comes from
[`index_members.csv`](../configs/index_members.csv), which gives every company a [permanent ID](data_fields.md#companies).

## Timing

| Step | When |
|---|---|
| Compute the signal | After the close of day `t` |
| Fill the trade | At the open of day `t+1` |
| Earn the return | From the open of `t+1` to the open of `t+2`, dividends included |

The open and the close are the official auctions on the stock's main exchange. New shares from a spin-off count as sold at their first
opening price.

- **Without an opening auction** ([data checks](data_checks.md)), a stock is not traded that day, so the signal of the evening before
  is not filled. An earlier trade goes on until the next opening auction, and its whole return belongs to its own signal.
- **Without a closing price,** a day has no return for the signals. The next return covers both days.
- **A company that leaves the market** brings what its holders got, or −30% if nobody knows, on the first day without trading. A
  trade in it ends there.

## Factors and residuals

Stocks move together, and a PCA finds the *factors* behind that. A residual is what is left of a stock's return without them:
`ε = (I − BQᵀ)R`.

| | What it is |
|---|---|
| `R` | The returns of the stocks on one day |
| `V` | One eigenvector for each factor: those with the largest eigenvalues of the correlation matrix. Each has length 1 and a positive sum |
| `Q = V / σ` | The weights of the factor portfolios, whose returns are `QᵀR`. `σ` is the standard deviation of each stock's daily returns |
| `B` | The loadings: the slopes of a regression, with a constant, of each stock's returns on those of the factor portfolios. For the stocks in the PCA, that is `σV` |

`V`, `σ` and `B` come from the same window. A factor could be scaled differently, but that would change no residual.

- **One fit for each month,** on the 100 stocks chosen for it and the 252 trading days before it.
- **A residual comes from the fit of its own month,** which has not seen that day. So the last 60 residuals of a stock come from three
  or four fits. The first fit is that of October 2015.
- **Stocks outside the 100** get loadings from the same regression. Gate 4 needs them for every index member, and a newly chosen stock
  needs them for the weeks before.
- **Gaps.** A stock takes part in a fit, and has residuals that month, if it has returns on 98% of the window. A missing return counts
  as 0 in the window and in the returns of the factor portfolios. The stock itself has no residual that day.
- **Variants for 3.3.** With the covariance matrix, the returns are not divided by `σ`, so `Q = V`, and `B = V` for the stocks in the PCA.
  Shrinkage moves the matrix toward one in which all pairs of stocks have the same correlation, by the share that Ledoit and Wolf derive
  from the data ("Honey, I Shrunk the Sample Covariance Matrix", 2004). `B` is then the regression alone. Their better-known target,
  stocks without any correlation, would change no factor.

### Choosing the PCA setting

3.3 starts from 5 factors, 252 days, 100 stocks and correlation, and changes one thing at a time: 3, 8 or 10 factors, 60 stocks, 504 days,
covariance, shrinkage. Everything is measured after each fit, for every setting on the same days and the same stocks: the 100 of the start.

| Measure | How it is measured |
|---|---|
| Explained variance | The share of the variance of daily returns that the factors remove, `1 − Σε² / ΣR²`, for each month and then averaged. Returns are divided by each stock's standard deviation first, so that all stocks count alike |
| Eigenvalues | The share of each factor in the variance of the window |
| Stability | The factor overlap of [Gate 3](#gates) |
| Residual correlation | The average absolute correlation between two of the 100 stocks with at least 252 days in common, and that with SPY as in Gate 3 |
| Residual autocorrelation | From one day to the next. It is reported, but decides nothing. A choice by it would be a choice for mean reversion, which Gate 4 tests on the same days |
| Factor exposure | Which stocks dominate a factor, and how many stand behind it: `1 / ΣV⁴`, which is 100 if all have the same weight |

- **Explained variance decides, on index members outside the 100.** A useless factor seems to explain a part of the stocks that it was made
  from, but nothing of other stocks.
- **What a change must bring:** at least one percentage point for each additional factor, and for any other change. One point is what a
  single one of 100 stocks adds to their variance. So three factors win if the other two bring less than two points.
- **The order of the settings** is their gain beyond that. The first one goes to Gate 3. If it fails, the next one does, at most twice.
- **504 days** are compared with 252 from April 2018 on. Both use the stocks that have 564 days of history.

**Result:** 3 factors, and everything else as at the start ([report](../reports/pca.md), run 0011).

### The return after Gate 4

Gate 4 was [not passed](gates.md), because the signal does not rank the returns after the next open. So on 31 December 2026 the author
went back to 3.3, for the first of two times, to look for a setting with which it does.

- **28 PCA settings:** all combinations of 1, 2, 3, 4, 5, 8 or 10 factors, made from the 100 stocks or from every index member with enough
  history, on 252 or 504 days. Covariance, shrinkage and 60 stocks are left out, because the first comparison found them no better. The 15
  factors of the paper below are too many to be hedged with 15 stocks.
- **Two residual prices.** Ours adds up what the fit of each month leaves. Avellaneda and Lee (2010) make it differently: every day, each stock's
  returns of the last 60 days are regressed, with a constant, on those of the month's factor portfolios, and what this leaves is added up. The
  constant takes out the stock's own trend over these days, against which our signal bets. Later returns are hedged with the same slopes,
  and the average of the means of all stocks is subtracted. The fit, the filter and the score stay the same. That makes 56 settings.
- **The ranking after the next open decides,** as in [Gate 4](#gates): on the first day from there, for all index members. A setting can only be
  chosen if it also passes Gate 3. 504 days are judged from April 2018 on.
- **The best of 56 looks good by luck alone.** So the 95% intervals are widened, all by the same factor, until they hold for all settings at
  once: in 95% of the draws, every average lies inside its interval. Noise then passes no more often than with a single setting.
- **The best setting** is the one whose interval begins highest. If that is above zero, it replaces the old one, all 56 count as attempts for the
  Deflated Sharpe Ratio, and Gates 3 and 4 are answered again with it. If not, everything stays as it is.

**Result:** none of them passes, so everything stays as it is ([report](../reports/pca_search.md), run 0016,
[program](https://github.com/Amay-M-Nair/Sharpee/blob/4a8d4f08c018a1ed87e9ccc28deaa0d902987a7a/scripts/pca_search.py)).

## The OU fit

A stock's residuals, added up, are its *residual price*: how it would have moved without the common factors. The Ornstein–Uhlenbeck (OU)
model says that this price is pulled back to a mean. The fit measures how fast.

- **The residual price** `x` adds up the residuals of the last 60 trading days, today's included. A stock that lacks one of them has no
  fit that day.
- **The plain fit** is the regression `x(t) = a + b·x(t−1)` over these days. `b` is the share of a distance from the mean that is left one day
  later, so half of it is gone after `ln 2 / −ln b` days, the *half-life*. The yearly *speed* is `−252 ln b`.
- **The correction.** In a window this short, the plain `b` comes out too low, and everything looks faster than it is. So it is replaced by
  the `b` for which it would be the middle result: if that were the truth, half of all windows would show less, and half would show more
  (Andrews, "Exactly Median-Unbiased Estimation of First Order Autoregressive/Unit Root Models", 1993).
- **No half-life.** The corrected `b` is at most 1, and at 1 the price does not return to a mean. That is so for half of all random walks. The
  other half still seems to return, so a single fit proves nothing. No fit is left out of a statistic. Those without a half-life count
  as endless, and the median is reported, not the average.
- **What each is for.** The corrected `b` tells how fast prices really return, so every half-life that we report is a corrected one. The
  trading rule uses the plain one, and so does [Gate 4](#gates), which tests that rule.

### The s-score

The *s-score* is today's distance from the mean, measured in the usual distance: `s = (x − μ) / σ_eq`. Above zero a stock is expensive, and
below zero it is cheap. The formula and the speed filter are those of Avellaneda and Lee ("Statistical arbitrage in the US equities market",
2010), and everything in them comes from the plain fit:

| | What it is |
|---|---|
| `μ = a / (1 − b)` | The mean to which the price returns |
| `σ_eq = σ / √(1 − b²)` | Its usual distance from there, as a standard deviation. `σ` is that of the noise in the fit |

- **The speed filter.** Only a fit with a plain speed above 8.4, which is a half-life below about 21 days, gets a score. With a slower one, the mean
  runs ahead of a price that has moved in one direction, so the score would bet on the trend. The filter does not tell reversion from
  noise: 78% of all random walks pass it.
- **Why the plain `b`?** Its two errors cancel out. The mean comes out too close to today's price, and the usual distance too small, so the
  score has the right size. The corrected `b` puts the mean far ahead of the price. On simulated prices that revert, such a score ranks later
  returns 39 to 54% worse. As a filter alone, the corrected `b` loses 21 to 35% of the signals, and the others gain less, not more (run 0013).
- **Not centred.** The paper also subtracts the average of the means of all stocks. Here, a score says something about its own stock only,
  and the portfolio makes both sides equal (5.1).

### The trading rule

After each close, the new position of a stock follows from today's score and from the position it had. The levels are those of the paper,
chosen there on the years 2000 to 2004, so they are not tuned on ours.

| Today's score | New position |
|---|---|
| Below −1.25 | Long |
| Above 1.25 | Short |
| From −1.25 to −0.50 | Long, if it was long before |
| From 0.75 to 1.25 | Short, if it was short before |
| Anything else, or no score | None |

- **Long** means that the residual is bought: the stock, hedged against the factors. All positions count the same until the portfolio gives them
  a size (5.1).
- **Without a score,** an open position is closed, as in the paper. The price has then usually run away, and there is no mean left to bet on.
- **Outside the universe** of that day, a stock has no position. One that is no longer chosen is closed after the first close of the new
  month.

### Measuring mean reversion

4.4 measures the same things in the real market and in noise, for every index member and for the 100. Gate 4 decides by the first one and by the
ranking of the first day from the next open. Everything else is reported only.

| Measure | How it is measured |
|---|---|
| Fits that pass | The share of all fits that pass the speed filter |
| Half-life | The middle of all corrected half-lives, and the share of fits without one |
| From one day to the next | The correlation between a stock's residuals of neighbouring days. In the average, each stock counts by its number of days |
| From one window to the next | The rank correlation between the plain `b` of the stocks and their `b` 60 trading days later, averaged over the days. The two windows share no day. It is above zero if some stocks are always faster than others |
| Signals | The share of stock-days with a position, and the new positions of a stock in a year |
| Ranking | The rank correlation between the signals of a day and the residual returns after it, averaged over the days. For the next 1, 2, 5 and 10 days, once from the close and once from the next open. The first day is also split into the night, which nobody can catch after the close, and the day after it |

- **A noise run** is the real market with a coin tossed for each day. On tails, the returns of all stocks change their sign. Each day keeps its size,
  its wild stocks and its common moves, but nothing links it to the next one, so nothing can revert. Invented returns would not do: with
  other tails or volatility, noise passes the first mark in up to half of all cases (run 0013).
- **The signal** is the s-score with the opposite sign, and 0 without a score.
- **From the next open** means the return of the trade: from there to the open after it, or to a later one. So the closing price behind the
  signal is not part of it. If that price was a little off, it would seem to return, but nobody could have earned it.
- **The interval** of a ranking comes from drawing blocks of 10 days, 2,000 times.

## The portfolio

After each close, what a strategy wants becomes the weights of two books, as shares of their money. The rules are the same for every strategy
(Rule 3). Results are judged on the small book, and the full one is reported beside it (D4).

| | Small book | Full book |
|---|---|---|
| Positions | At most 15 of those that the strategy wants | All that it wants |
| Size before the hedge | 1/15 each, long or short. An empty place stays empty | In proportion to what the strategy wants, 1 in total |
| Hedged with | Its own stocks | All of the 100 |

- **What a strategy hands over:** for each stock, the position that it wants, above zero for long and below zero for short, and how strong its
  signal is. For OU, that is 1 or −1 by the [trading rule](#the-trading-rule), and the size of the s-score. For a network, its score is both.
  The portfolio does not centre signals. A strategy that needs this does it itself.
- **Who gets a place:** a stock keeps its place until the strategy no longer wants it, or wants the other side. Free places go to the strongest
  signals of the day.
- **The hedge** gives the nearest weights `x` to the wanted ones `w` that have no factor exposure, `Bᵀx = 0`, and as much long as short,
  `Σx = 0`. The nearest are those with the smallest `Σσ²(x − w)²`, so calm stocks take most of the hedge, because there it adds the least risk.
  For the full book without equal sides, that is the PCA projection `x = w − Q(Bᵀw)`, which earns exactly the residual returns of `w`.
- **The limits:** longs and shorts together are at most 1, and at most 10% are in one company. If more would be, the whole book gets smaller.
  Cutting a single stock would break the hedge, as it once did in version 1.
- **Two share classes** of a company, such as GOOG and GOOGL, count together for the 10%, and only one of them gets a place in the small book.
- **The stocks and the hedge are those of the day's own month.** So the stocks of a new month come in with the signal of its first close, and are
  traded at its second opening. A stock without a closing price on a day is in no book, for example after it left the market.
- **Few positions** make the small book smaller. To balance 3 factors and both sides, the hedge takes 4 stocks, so with 4 or fewer nothing is
  left.
- **On real prices,** both books of OU were hedged to within rounding and inside every limit on all 1,511 days from 2016 to 2021 (run 0018). In the
  middle, 68% of the small book was invested, because the whole book gets smaller when one stock would have more than 10%.

**Why these rules?** Others were tried on two kinds of simulated markets, in which 5% and 20% of the residual variance revert (run 0017,
[program](https://github.com/Amay-M-Nair/Sharpee/blob/955c3b9a51919bc90a192826847ee2123224e74b/scripts/compare_books.py)). This is what
they change in the yearly Sharpe ratio after 5 bps, for both kinds:

| Small book | OU | s-score of every stock | 5-day reversal |
|---|---|---|---|
| The 15 strongest signals, chosen anew each day | −0.7 and −0.6 | −1.0 and −0.9 | −1.0 and −1.4 |
| Sizes in proportion to the signals | −0.2 and −0.1 | −0.4 and −0.3 | −0.3 and −0.4 |
| As full as the limits allow: 92% invested, not 71% | 0.0 | | |

The first two trade more, and what they gain does not pay for it. The third one needs a search for the best weights instead of one step, and
only makes everything larger, the gain and the risk.

**What has no limit of its own**

- *Turnover.* The rule for the places holds it down. A fixed limit would leave old positions in the book, and with them an old hedge.
- *Liquidity.* The universe takes care of it, with the 100 most traded stocks. A limit is only needed if a trade could be more than 1% of a
  stock's usual daily volume, the median of 20 days. The largest possible one, from 10% long to 10% short, is $200,000. From April 2017 to 2021,
  that was at most 0.14%, as the least traded stock had $143 million a day (the same run,
  [program](https://github.com/Amay-M-Nair/Sharpee/blob/7942bf145f202b23e9bb53d3308a05a364ed2d2f/scripts/count_books.py)).
- *Sectors* are only watched. Each company has one label for all years, from general knowledge, in the eight groups of the development set
  ([`sectors.csv`](../configs/sectors.csv)).

### How a book is traded

At the next [opening auction](#timing), the weights become trades. The engine that does this knows nothing about the strategy behind them.

- **From its present size.** Between two openings, positions change their size with their prices, and so does the money in the book. Dividends are
  paid in cash. At each opening, every stock is traded from the size that it has by then to its new weight, as a share of the money of that
  moment. Gains, losses and [costs](#costs) stay in the book.
- **Without an opening price,** the old position stays. Nothing else changes, because all others are traded in the same auctions. So until the
  next opening, the hedge and the limits can be off. What this position earns counts on the day on which its next opening price is known.
  From 2016 to 2021, that happened to 10 of 20,556 trades in the small book of OU, on 8 of 1,509 days. On the worst one, in January 2018, the
  book was 9% net short (run 0019,
  [program](https://github.com/Amay-M-Nair/Sharpee/blob/2253b21f543b369009f8c3dcc1b245277931740c/scripts/count_fills.py)).
- **A company that leaves the market** turns into cash on the first day without trading. The signal of its last day is not filled any more.
- **The number of shares** follows from the opening price itself. A real order has to name it shortly before, so each position would be off by
  the move of that night, usually 0.4%.
- **The last two days** of the data are left out, because nobody knows yet what their signals bring.
- **Every trade is logged,** with the day of its signal, and the day and price of its fill. A fill before its signal stops the program.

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

| Cost | Paid for |
|---|---|
| Commission, spread, slippage, market impact | Each dollar that is bought or sold, at the opening |
| Borrowing | The value of all short positions, those of the hedge included. Each trading day costs 1/252 of the yearly fee |
| Financing | What the book holds beyond its own money. The limits allow none, so the rate is 0 |

- **Paid from the money in the book.** The next trades are sized by what is left. What a book brings is exactly what it earned, minus each of
  these costs.
- **About a third of the small book is short,** and half of the full one. So a borrowing fee of 10% costs about 3.4% and 5% a year.
- **Market impact** is 0 in most scenarios, because our orders are small: in the middle 0.2% of what is usually traded in the opening auction of
  the stock, and 7% at most (run 0018).
- **Every stock can be sold short.** No free source knows which ones nobody lent in the past, so this is an assumption that every report repeats. A
  stock under `not_shortable` in [`portfolio.yaml`](../configs/portfolio.yaml) is in neither book, because the hedge can turn any position into a
  short one.
- **Cash earns no interest.** So a result is what the book brings beyond interest, and no interest is subtracted in a Sharpe ratio.
- **Taxes are not counted,** neither on gains nor on dividends.
- **Without costs,** the shares of a company that leaves the market turn into cash. At the end of a test, nothing is sold.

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
- **January 2016 to March 2017 is for training only** (D10). Nothing is judged on these months, because
  [companies that left the market](#the-two-datasets) can't be chosen yet. Gates 3 and 4 and the choice of PCA settings (3.3) start in
  April 2017.
- **2022–2025 are reused years.** Version 1 was tested on them, so results there are never called unseen.
- **2026 is the final test, opened once.** No version of Sharpee has been run on it. Version 1 had registered a test on
  2026, but work on it stopped on 26 December 2026, before that test could run. Its page on `main` says so since 1 January 2027.
  No 2026 price is downloaded until every setting is frozen and the test plan is public (7.5). If every network fails on 2022–2025, the year
  stays closed, because it could not change the verdict any more (D19).
- **Only the point-in-time set is used on 2026.** The development stocks were chosen at the end of that year.
- **Paper trading comes after that**, on days that have not happened yet.

## How a result is measured

- **In a year,** a profit or a cost is the average of all days times 252, as a share of the money in the book. So the parts add up.
- **The Sharpe ratio** is the average daily result divided by its spread, times √252. Its 95% interval comes from drawing blocks of 10 days,
  2,000 times.
- **A day counts** for the year of its signal. At the start of a period, a book is empty, and it buys what the strategy wants on the first day.
  The strategy itself has been running since January 2016.
- **Break-even** is the cost per dollar traded at which nothing would be left, after borrowing and financing. Every report names it, because
  the [costs](#costs) are only assumed.
- **The first result of OU (5.5)** uses all days of 2020 and 2021 whose outcome is known without a price of 2022. The [gap](#periods) is not
  needed there, because OU learns nothing from these years.
- **All open years of OU.** For the same reason, it is also measured from April 2017 to December 2021 in one go, beside 200 random books of its
  own. This was decided after the first result was known (D14). So it is shown beside that result, and decides nothing.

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

- Both use April 2017 to December 2021 only. Everything is measured on days after each PCA fit.
- *Factor overlap* is the share of one month's factor space that the next month's fit keeps, from 0 to 1. As about ten of the 100 stocks
  change each month, it is measured on those that both months have: `‖VᵀV′‖² / K`, after the columns of `V` and `V′` are made
  orthogonal again.
- *The correlation with SPY* is its absolute value for each stock that was among the 100, on all its days there. In the average, each stock
  counts by its number of days, because a few days give a high correlation by chance alone.
- Gate 4 uses **every** S&P 500 member that has prices, not only the 100 in the universe. The result for the 100 is reported
  beside it.
- *The speed filter* is that of the [s-score](#the-s-score), with the plain `b`. The noise runs have the same bias, so nothing needs
  correcting there.
- There are 100 [noise runs](#measuring-mean-reversion). Each goes through the whole pipeline, PCA included. *The ranking* is that of the first
  day from the next open, with its interval.

**How Gate 5 is measured**

- The engine tests are those of the [portfolio](../tests/test_portfolio.py), the [engine](../tests/test_engine.py) and the
  [whole chain](../tests/test_whole_chain.py).
- *A random book* follows the rule of OU, but gets random numbers instead of residuals. So it holds as many positions, for as long. For each
  stock, a coin decides whether both sides are exchanged, because the rule holds longs longer than shorts. Without the coin, random books would
  prefer one side, and what this side earns would look like a fault of the engine.
- They are hedged and traded like those of OU, in 2020 and 2021. The yearly profit of the small books before costs decides. The standard error is
  the spread between the books, divided by the root of their number.

**Why these numbers.** The pass marks were set after a test on simulated data, with 5 factors, the same 100 stocks throughout, and
the years 2016 to 2021 (run 0002). Both tests were repeated since.

[For Gate 3](https://github.com/Amay-M-Nair/Sharpee/blob/35cdca1982cdf090eeda131db4b6ad4ee41a20a0/scripts/calibrate_gates.py),
with the 3 factors that 3.3 chose, sizes of the factors like the real ones, and ten stocks that change each month (run 0012):

| Gate 3, simulated market | Average overlap | Correlation with the market | Passes |
|---|---|---|---|
| Factors never change | 0.985 | 0.032 | 100% |
| Factors lose half their memory in 1 year | 0.976 | 0.055 | 100% |
| Factors lose half their memory in 6 months | 0.957 | 0.059 | 80% |
| Factors lose half their memory in 3 months | 0.916 | 0.059 | 0% |

The correlation barely reacts to unstable factors. It is kept because it shows a broken hedge.

[For Gate 4](https://github.com/Amay-M-Nair/Sharpee/blob/0ab51638c9a87e69cc2adef7bd31d17af0ce7394/scripts/calibrate_gates.py),
from April 2017 to 2021, with coin tosses for its noise runs, residuals as wild as the real ones, and stocks that move together as much as
they do (run 0014):

| Gate 4, simulated effect | Yearly Sharpe before costs, 100 stocks | Passes with 100 stocks | Passes with 450 stocks |
|---|---|---|---|
| None, pure noise | 0.0 | 1% | 1% |
| Weak | 0.2 | 3% | 9% |
| Modest | 0.4 | 18% | 41% |
| Clear | 0.8 | 63% | 93% |

Other kinds of noise pass in at most 7% of the cases. A weak effect will probably be missed. That is acceptable, because it could not pay
for its trading either: 5 bps cost version 1's OU rule about 0.8 of Sharpe a year. But even a modest one is missed more often than not, so
a "no" does not prove that there is no reversion.

## What the study can conclude

**Each strategy gets its own verdict,** by its own results after costs: OU, the MLP and the Transformer. To lose less than OU is no success,
because a strategy that hardly trades does that too. Whether a network sees more than OU is reported beside its verdict, by the
[ranking](#measuring-mean-reversion) of the first day from the next open. Which network counts as the main result is named in 7.0, before any
test year is opened.

**OU has its verdict already** (D16). It has failed at Gate 4, because its signal is over before we can trade. Phase 7 still measures it, as
the yardstick, but good years can no longer turn it into a success.

**The early stop** (D15). Once both networks are frozen, each of them ranks the returns of the first day from the next open on all
days of 2020 and 2021, the [gap](#periods) included. It is measured as in [Gate 4](#gates), but with an 80% interval. If neither ranking has
its whole interval above zero, the study ends, and no test year is opened. The networks were tuned on these two years, so if they find nothing there, they will hardly find it later. The bar is lower
than that of a gate, because it only has to stop networks that show nothing. One that passes by luck costs work, but the test years still
judge it. This is how often a network would pass (run 0022,
[program](https://github.com/Amay-M-Nair/Sharpee/blob/28c9836d32eec033351a3cc4d0d0750d0beca769/scripts/phase_6_facts.py)):

| Its signal in 2020 and 2021 | With the 80% interval | With a 95% interval |
|---|---|---|
| As strong as that of OU in the first night | 95% | 82% |
| Half as strong, which can be enough for a network that trades less than OU | 57% | 31% |
| None | 11% | 3% |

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
| **Failure** | Gate 4 finds that the signal is over too early. This is the verdict on OU | "Prices return to their mean, but before we can trade" |
| **Failure** | The early stop. It counts for both networks | "The networks found nothing that we can still trade" |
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
| 28 December 2026 | Sound parts of version 1's code may be reused, once they pass this project's checks. Before, everything was to be written from the start | The author's [decision D1](overhaul_plan.md#decisions) |
| 28 December 2026 | OpenBB V5 is no longer part of the framework. Data sources are called directly | The author's [decision D8](overhaul_plan.md#decisions) |
| 29 December 2026 | The list of index members is a corrected copy in `configs/`, with a permanent ID for each company | Four ticker changes in the source were a day off, and seven tickers passed to another company without a note |
| 29 December 2026 | Gate 1 names the three companies that failed while in the index, and says when a member-day has a price | Software needs both to answer the gate. The pass marks are the same |
| 29 December 2026 | Alpaca is the main source from 2016 on, instead of yfinance | The author's [decision D9](overhaul_plan.md#decisions) |
| 29 December 2026 | Spin-offs count at the new company's first opening price, and a company that leaves the market brings what its holders got | "Final return" was not defined, and spin-offs were not mentioned |
| 29 December 2026 | The open and the close are defined as the official auctions | On 13% of the days, the daily open is another exchange's first trade and more than 0.1% off. An order for the open is filled in the auction |
| 30 December 2026 | Texts removed that other documents have, such as four stocks that once had another ticker. No rule, period or pass mark changed | Each fact is in one document |
| 30 December 2026 | January 2016 to March 2017 is for training only. Gates 3 and 4 and the choice of PCA settings judge on April 2017 to 2021, not on 2016 to 2021 | The author's [decision D10](overhaul_plan.md#decisions). No factors or residuals had been calculated yet |
| 30 December 2026 | Rules for days without an opening or closing price. If the next opening auction is missing, a trade goes on, and its whole return belongs to its own signal | They were left open. Counted a day later, that return would meet a signal that already knows a part of it |
| 30 December 2026 | Factors and residuals are defined: the scaling of `Q` and `B`, one fit a month, every residual from the fit of its own month, stocks outside the 100, gaps, and what shrinkage means | They were left open, and nothing had been measured yet. Version 1 took the last 60 residuals from the newest fit, which had already seen most of these days |
| 30 December 2026 | The six measures of 3.3, the rule that chooses the PCA setting, and how Gate 3 deals with stocks that change. The pass marks are the same | They were left open. Written before any of it was measured on real prices, and tried on simulated markets only |
| 30 December 2026 | 3 PCA factors instead of 5 | The rule of 3.3. The other two explain 1.8 points more, and would have needed 2 (run 0011) |
| 30 December 2026 | The OU fit is defined: which 60 residuals, the correction for the short window, and fits without a half-life. Gate 4 counts plain fits. The pass marks are the same | They were left open, and nothing had been measured on real prices yet. On simulated markets, the corrected fit finds weak effects less often than the plain one, and depends more on the kind of noise |
| 30 December 2026 | The s-score is defined. It uses the plain `b`, and so does the speed filter of the trading rule. Earlier that day, the filter was to use the corrected one, which is now only for the half-lives that we report | The s-score was left open. On simulated prices, the corrected `b` makes the signals worse (run 0013). Nothing had been measured on real prices yet |
| 30 December 2026 | The trading rule is defined: the levels, a position whose stock loses its score or leaves the universe, and the step from one side to the other | They were left open, and nothing had been measured on real prices yet |
| 31 December 2026 | Noise runs are defined: the real market with a coin tossed for each day. So are the signal, its ranking and the measures of 4.4. The pass marks are the same | They were left open. Written before any of it was measured on real prices, and tried on simulated markets only. To make those realistic, the tails, the volatility and the likeness of the real residuals were looked at, but no link between one day and another |
| 31 December 2026 | The first return to 3.3: 56 settings, judged by the ranking of Gate 4, with intervals that hold for all of them at once. The pass marks are the same | The author's decision after Gate 4. Written before any of them was measured, except the old one, which Gate 4 had tested, and tried on markets of pure noise only |
| 31 December 2026 | Phase 5 starts although Gate 4 is not passed. No rule, period or pass mark changed | The author's [decision D11](overhaul_plan.md#decisions) |
| 31 December 2026 | The portfolio is defined: what a strategy hands over, who gets one of the 15 places, the hedge with equal sides, how the limits are kept, share classes, and why turnover, liquidity and sectors have no limit | D4 left it open. Written before a book was calculated on real prices, and tried on simulated markets only (run 0017) |
| 31 December 2026 | How a book is traded: from the present size of each position, and what happens without an opening price, with a company that leaves the market, and with the last days | They were left open. Version 1 ignored that positions change their size with their prices |
| 31 December 2026 | Costs are defined: what each is paid for, and that they are paid from the money in the book. Cash earns no interest, and every stock can be sold short, unless it is listed. The levels are the same | They were left open. An account in shares and dollars showed that sizes are a little off if costs and dividends are not taken from the money at once |
| 1 January 2027 | How a result is measured, what a random book is, and which tests Gate 5 counts. The pass marks are the same | They were left open. Written before any profit was calculated on real prices, and tried on simulated markets only |
| 1 January 2027 | Every report names the break-even cost, OU is also measured from April 2017 on, and it is written down that taxes are not counted. No rule, period, cost or pass mark changed | The author's [decisions D12 to D14](overhaul_plan.md#decisions), after the first result of OU was known. Written before the years 2017 to 2019 were measured |
| 2 January 2027 | Phase 6 starts although Gate 4 is not passed, with an early stop on 2020 and 2021. OU has its verdict, with a sentence for a signal that is over too early. A strategy only succeeds by its own results after costs. No period, cost or pass mark changed | The author's [decisions D15 and D16](overhaul_plan.md#decisions). Written before any network was trained |
| 2 January 2027 | The early stop asks for an 80% interval instead of 95%. The networks get two more inputs and learn from every index member. 2026 stays closed if every network has failed before. No period, cost or pass mark changed | The author's [decisions D15 and D17 to D20](overhaul_plan.md#decisions), before any network was trained. The first bar would have stopped most networks with a weak signal |
