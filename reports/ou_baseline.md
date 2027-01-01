# What does OU earn?

**After costs, the result of OU cannot be told from chance.** In the small book, it earned 0.9% a year before
costs. The costs were 4.0%, so 3.1% a year were lost. Before costs, it did better than
112 of 200 random portfolios.

Measured in 2020 and 2021, the [validation years](../docs/specification.md#periods), on `clean-d1919beb`, by
[definitions](../docs/specification.md#how-a-result-is-measured) that were fixed before. No later price was used. The
[verdict on OU](../docs/specification.md#what-the-study-can-conclude) comes from Gate 4, not from these numbers.
Share of index member-days with a price: 99.99% in 2016, 99.99% in 2017, 99.99% in 2018, 99.99% in 2019, 99.99% in 2020, 99.99% in 2021.

## Before and after costs

In an average year, as a share of the money in the book. In brackets is the 95% interval. *A day later* means that
every trade is filled one more day after its signal.

|  | Small book | Small book, a day later | Full book | Full book, a day later |
| --- | --- | --- | --- | --- |
| Earned before costs | +0.9% | -2.3% | +3.4% | +3.7% |
| Commission | -0.4% | -0.4% | -0.4% | -0.4% |
| Spread | -1.2% | -1.2% | -1.3% | -1.3% |
| Slippage | -2.3% | -2.3% | -2.7% | -2.7% |
| Market impact | 0.0% | 0.0% | 0.0% | 0.0% |
| Borrowing | -0.2% | -0.2% | -0.2% | -0.2% |
| Financing | 0.0% | 0.0% | 0.0% | 0.0% |
| **Left after costs** | **-3.1%** | **-6.4%** | **-1.4%** | **-1.1%** |
| Break-even cost, per dollar traded | 0.9 bps | none | 3.5 bps | 3.8 bps |
| Sharpe ratio before costs | +0.13 (-1.60 to +1.70) | -0.35 (-2.01 to +1.17) | +0.52 (-1.08 to +2.04) | +0.59 (-0.72 to +2.02) |
| **Sharpe ratio after costs** | -0.48 (-2.30 to +1.15) | -0.94 (-2.69 to +0.66) | -0.21 (-1.99 to +1.39) | -0.17 (-1.55 to +1.29) |

|  | 2020 | 2021 |
| --- | --- | --- |
| Small book, before costs | +1.6% | +0.1% |
| Small book, after costs | -2.6% | -3.7% |
| Full book, before costs | +7.8% | -1.1% |
| Full book, after costs | +2.9% | -5.7% |

What became of $100 in the small book, by month. The upper line is before costs, and the lower one after them:

```mermaid
xychart-beta
    title "The small book of OU, in dollars"
    x-axis "Months of 2020 and 2021" 1 --> 24
    y-axis 93 --> 108
    line [97.05, 97.72, 97.5, 99.17, 99.86, 106.4, 107.06, 105.16, 106.01, 104.85, 102.65, 101.31, 100.52, 101.13, 101.89, 103.7, 102.99, 102.54, 103.82, 103.19, 100.73, 101.64, 101.59, 101.34]
    line [96.69, 97.04, 96.16, 97.58, 97.97, 104.06, 104.36, 102.21, 102.65, 101.17, 98.77, 97.15, 96.09, 96.45, 96.81, 98.21, 97.28, 96.59, 97.57, 96.65, 94.0, 94.48, 94.09, 93.54]
```

With other [costs](../docs/specification.md#costs), this is left after them:

|  | Small book | Full book |
| --- | --- | --- |
| `base` | -3.1%, Sharpe ratio -0.48 | -1.4%, Sharpe ratio -0.21 |
| `free` | +0.9%, Sharpe ratio +0.13 | +3.4%, Sharpe ratio +0.52 |
| `double` | -7.2%, Sharpe ratio -1.10 | -6.1%, Sharpe ratio -0.95 |
| `severe` | -16.2%, Sharpe ratio -2.49 | -17.0%, Sharpe ratio -2.66 |
| `extreme_borrow` | -6.4%, Sharpe ratio -0.98 | -6.1%, Sharpe ratio -0.95 |
| `late` | -6.4%, Sharpe ratio -0.94 | -1.1%, Sharpe ratio -0.17 |

## Beside random portfolios

200 portfolios got random signals instead of those of OU. They hold as many positions, for as long, and are
hedged and traded in the same way. Before costs, their small books make +0.3% a year on average, with a
standard error of 0.3%. The rising line shows them from the worst to the best, and the flat one is OU:

```mermaid
xychart-beta
    title "Small books before costs, % a year"
    x-axis "Random portfolios" 1 --> 200
    y-axis -11 --> 9
    line [-10.6, -9.6, -9.0, -8.3, -7.3, -7.2, -7.1, -6.9, -6.9, -6.9, -6.6, -6.6, -6.5, -6.2, -6.2, -5.9, -5.6, -5.5, -5.5, -5.5, -5.3, -5.3, -5.2, -5.1, -4.8, -4.7, -4.0, -3.9, -3.9, -3.8, -3.7, -3.7, -3.6, -3.5, -3.5, -3.4, -3.4, -3.3, -2.8, -2.7, -2.7, -2.5, -2.5, -2.3, -2.3, -2.2, -2.2, -2.2, -2.1, -2.1, -2.0, -2.0, -1.9, -1.8, -1.7, -1.7, -1.7, -1.6, -1.6, -1.6, -1.5, -1.5, -1.5, -1.4, -1.4, -1.3, -1.2, -1.2, -1.2, -1.1, -0.9, -0.9, -0.6, -0.6, -0.6, -0.5, -0.5, -0.5, -0.5, -0.4, -0.4, -0.4, -0.4, -0.3, -0.3, -0.3, -0.3, -0.3, -0.2, -0.2, -0.1, -0.0, 0.0, 0.0, 0.1, 0.1, 0.1, 0.2, 0.2, 0.3, 0.4, 0.4, 0.5, 0.5, 0.5, 0.5, 0.6, 0.6, 0.7, 0.7, 0.8, 0.9, 1.0, 1.0, 1.1, 1.1, 1.1, 1.2, 1.2, 1.2, 1.3, 1.4, 1.4, 1.5, 1.6, 1.6, 1.6, 1.9, 1.9, 2.2, 2.2, 2.2, 2.2, 2.3, 2.3, 2.3, 2.4, 2.4, 2.4, 2.5, 2.5, 2.5, 2.5, 2.5, 2.6, 2.8, 2.9, 2.9, 3.0, 3.0, 3.0, 3.1, 3.1, 3.1, 3.2, 3.3, 3.3, 3.4, 3.4, 3.5, 3.5, 3.5, 3.6, 3.6, 3.7, 3.8, 3.8, 3.9, 3.9, 4.1, 4.3, 4.3, 4.5, 4.8, 4.8, 5.0, 5.1, 5.1, 5.2, 5.2, 5.3, 5.3, 5.5, 5.6, 5.7, 5.8, 6.0, 6.3, 6.3, 6.5, 6.6, 6.7, 6.8, 6.9, 7.0, 7.3, 8.1, 8.4, 8.5, 8.7]
    line [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
```

Gate 5 asks for two things:

|  | Result | Passed? |
| --- | --- | --- |
| Every engine test passes | 41 of 41 pass | Yes |
| 200 random-signal books make zero before costs on average, within 2 standard errors | +0.26% a year, 1.0 standard errors from zero | Yes |

## All open years

OU is not trained on any prices. So it can be shown for all years that are open, in one go that starts with empty
books in April 2017. This was decided after the result above was known
([D14](../docs/overhaul_plan.md#decisions)), so it decides nothing.

|  | From April 2017 | 2018 | 2019 | 2020 | 2021 | In an average year | Sharpe ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Small book, before costs | -3.2% | -0.2% | 0.0% | +1.6% | +0.1% | -0.2% | -0.03 (-1.00 to +0.97) |
| Small book, after costs | -7.3% | -4.5% | -3.8% | -2.5% | -3.7% | -4.2% | -0.79 (-1.80 to +0.23) |
| Full book, before costs | -2.8% | -0.2% | +0.5% | +7.8% | -1.1% | +1.0% | +0.21 (-0.77 to +1.12) |
| Full book, after costs | -7.5% | -5.0% | -3.8% | +2.9% | -5.7% | -3.6% | -0.72 (-1.75 to +0.25) |

Before costs, OU did better than 103 of 200 random portfolios of these years in the small book, and than
149 of 200 in the full one. Break-even cost per dollar traded: none in the small book,
0.9 bps in the full one.

## What was held

|  | Small book | Full book |
| --- | --- | --- |
| Traded in a day | 31% | 36% |
| Invested, on a middle day | 67% | 100% |
| Stocks, on a middle day | 15 | 100 |
| Days without an opening price for some trade | 6 | 9 |
| Then long or short by at most | 1.9% | 0.8% |
| Largest net exposure to a sector, on a middle day | 10% | 9% |
| The same, at most | 31% (Consumer and retail) | 21% (Healthcare) |
| Correlation of its daily results with SPY | +0.20 | +0.22 |

The hedge is made for how the stocks moved in the year before. What has changed since then is left, so the results still
move a little with the market.

## What this rests on

- **Every stock can be sold short.** Nobody publishes for free which ones could not be borrowed. So this is assumed.
- **The costs are assumptions,** not quotes from a broker. Cash earns no interest, and taxes are not counted.
- **The number of shares** follows from the opening price itself, which a real order would not know yet.

*Run 0021, 2027-01-01.*
