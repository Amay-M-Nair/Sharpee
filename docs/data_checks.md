# Data checks

How wrong prices are kept out. `sharpee check` runs everything on this page on two [downloads](data_fields.md#downloads) of the same
companies and shows the doubts. `sharpee build` saves the result as [processed data](data_fields.md#processed-data). The code is in
[`src/sharpee/validation/`](../src/sharpee/validation/), and the limits are in [`validation.yaml`](../configs/validation.yaml). All
numbers were measured on 29 December 2026, on the whole index since 2016, which is 1.27 million daily prices.

## The open and the close

**Both are the official auctions on the stock's main exchange.** That is the price an order for the open or the close gets. Alpaca
lists the auctions for every company, also for those that have left the market. So the prices of all companies are repaired alike.
Yahoo could only repair those that still exist, and that difference alone could fake a result.

The daily prices of both sources are something else: the first and the last trade on any exchange. The first one is often a small
trade before the real opening. On 7 October 2025, 100 shares of Abbott made an "open" of $134.09 in both sources. The auction followed
86 seconds later, with 55,223 shares at $133.93.

| Against the official auction | More than 0.1% off | More than 1% off |
|---|---|---|
| Alpaca's daily open | 13.4% of days | 5,750 days |
| Yahoo's open | 11.8% of days | 5,893 days |
| Alpaca's daily close | 693 days | 196 days |

Yahoo's close confirms the closing auctions. The two are more than 0.1% apart on only 32 days, without Howmet and Johnson Controls,
whose prices are [wrong at Yahoo](data_sources.md#yfinance).

## Rules

A price that cannot be trusted is left out. It is never guessed, and never filled with an earlier one.

| Fault | What is done | How often |
|---|---|---|
| No real opening auction: less than $25,000 was traded in it, or there was none | No opening price, so the stock is not traded that day | 837 days, 307 of them on 24 January 2023, when an error at the New York Stock Exchange skipped them |
| The closing auction is not listed | The day's last trade stands in | 531 days, 362 of them on 12 August 2019, with a median error of 0.1% |
| A day without volume | Not a trading day. Sources fill such days with the last price | 15 days |
| A dividend is listed twice | It counts once, unless Yahoo says that both were paid. Without Yahoo, different amounts on one day are added | 51 days |
| The years before 2016 | Yahoo's prices, as traded. They have no official open, and nothing is traded then | |

## Checks

What the rules do not repair is reported as a doubt. Each check is tested with an error planted on purpose.

| Check | What it doubts |
|---|---|
| Missing day | A trading day without a price |
| Closed day | A price on a day on which the exchange was closed |
| Invalid price | One that is not above zero, a high below the low, or an auction more than 0.5% outside the day's prices |
| Odd volume | Less than 5% of the usual volume, the median of the last 20 days |
| Jump | More than 25% from one close to the next, unless Yahoo has the same |
| Reversal | A price at least 15% away from those before and after it, in one direction. It would look like mean reversion |
| Wrong split | One that leaves a move of more than 15%, or that only one source lists |
| Ticker change | More than 10% on the first day under a new ticker |
| Delisting | Prices that end more than a day before or after the company left the market |
| Difference | A close more than 0.5% from Yahoo's |

Days that appear twice are refused with the [download](data_fields.md#downloads) already.

**Result for the whole index:** 140 doubts on days in the index. Most are real events, such as 52 large moves, nearly all of
companies that Yahoo no longer has, or 18 extreme openings, most of them in March 2020 and March 2023. The others are faults in the
lists of splits and spin-offs. Step 2.4 settles those, and 2.5 explains every doubt that is left.
