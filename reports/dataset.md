# The dataset

`clean-d1919beb` holds every company that was in the index since October 2013, and SPY. All later steps start from it.
It was built from two downloads by the [rules](../docs/data_checks.md), and its
[manifest](../data/manifests/clean-d1919beb.json) names them.

|  |  |
| --- | --- |
| Companies | 728 |
| Daily prices | 1,889,493 |
| Dividends, splits and other events | 22,659 |
| Companies that left the market, with what their shares brought | 96, none of them unknown |
| Built again from the same downloads | The same checksums |

## Which days have a price

| Year | Share of member-days with a price |
| --- | --- |
| 2016 | 99.99% |
| 2017 | 99.99% |
| 2018 | 99.99% |
| 2019 | 99.99% |
| 2020 | 99.99% |
| 2021 | 99.99% |
| 2022 | 100.00% |
| 2023 | 99.99% |
| 2024 | 99.99% |
| 2025 | 99.99% |

## The stocks of each month

Each of the 120 months has 100 stocks. On average, 10.5 of them are new.
288 companies were chosen at some time, and 30 of them have left the market since.

## What the checks doubt

These doubts are on days that a later step reads. All of them are explained in
[`explained_doubts.csv`](../configs/explained_doubts.csv).

| Check | Doubts |
| --- | --- |
| Jump | 50 |
| Difference | 33 |
| Reversal | 22 |
| Missing day | 12 |
| Return | 11 |
| Ticker change | 1 |
| Odd volume | 1 |

Another 450 are on days that nothing reads.

*Run 0009, 2026-12-29.*
