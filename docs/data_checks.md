# Data checks

How wrong prices and returns are kept out. `sharpee check` runs everything on this page on two
[downloads](data_fields.md#downloads) of the same companies and shows the doubts. `sharpee build` saves the result as
[processed data](data_fields.md#processed-data). The code is in [`src/sharpee/validation/`](../src/sharpee/validation/), and the limits
are in [`validation.yaml`](../configs/validation.yaml). All numbers were measured on 29 and 30 December 2026, on the whole index since
2016, which is 1.27 million daily prices.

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
| The years before 2016 | Yahoo's prices, as traded. They have no official open, and nothing is traded then. They are left out if they don't meet Alpaca's in January 2016 | 2 companies left out: Yahoo's Johnson Controls was Tyco then, and its Match is off by a factor |
| A dividend is listed twice | It counts once, unless Yahoo says that both were paid. Without Yahoo, different amounts on one day are added | 51 days |
| Alpaca lists a dividend after Irish or Dutch tax, or not at all | Yahoo's amount counts | 212 dividends |
| A spin-off is listed as a split with an odd ratio, such as 1.281 | It is stored in dollars. The ratio says which part of the last close it was | 42 spin-offs |
| Neither source is right | [Our own table](#our-own-table) counts | 216 entries |

## Returns

A total return is `(price × new shares + cash) / price before − 1`, for each old share. Cash means dividends, and the value of a
spin-off: the new company's shares at their first official opening price, as if they were sold at once. The code is in
[`returns.py`](../src/sharpee/preprocessing/returns.py).

**They match Yahoo's adjusted close.** Yahoo has 1.37 million of the daily returns in the index since October 2013, and 111 of them
differ by more than 0.1%. On 51 of those days, our own table knows that Yahoo is wrong. The other 60 differences are below 0.7% and
come from Yahoo's dividends. Most are AT&T's and International Paper's, which are not adjusted for a later spin-off.
The companies that Yahoo lacks can't be compared like this. For them, every large fall at the open and every gap between dividends was
looked through instead.

### Our own table

[`corporate_actions.csv`](../configs/corporate_actions.csv) holds what neither source has right, with a reason for each entry. An
entry overrules both sources on that day. Nothing happened if a dividend or spin-off is 0, or a split is 1.

**Splits and spin-offs** (36 entries). Neither source has the spin-offs of Citrix, Biogen and the old Fox, for example, or the
exchange of Charter's shares in 2016. A [public list](https://stockanalysis.com/actions/spinoffs/) of spin-offs since 2016 names no
other that gave something to all holders of an index member. For the 52 that Yahoo has, its value was compared with the new
company's first opening price. The median error is 0.2% of the share price. The 12 that were more than 0.5% off are in the table,
such as Raytheon's in 2020 (4.4%).

**Dividends** (83 entries). Where a ticker passed to another company, Yahoo can mix the two. Twelve were CoreSite's, which had `COR`
before Cencora, and four the old Ingersoll Rand's. Others were never paid, or one source has only a part.

**A closing price** (1 entry). On 13 March 2020, trading in Royal Caribbean was halted at 14:57, at $32.33. Alpaca's close is $28.94, from
one trade of 100 shares after the end.

**What the shares of companies that left brought** (96 entries). These are all that stopped trading in the index or up to 60 days
after it, since 2016.

- **93 takeovers and mergers:** the cash, and the buyer's shares at their next opening price. Alpaca lists the terms since 2020. The
  older ones are from general knowledge, and each was tested against the last price. All are within 3%, and a wrong one stood out
  at once. The last price alone would not do. Index funds sell in the last auction, so it was 2% too low for Chubb and the old DuPont.
- **3 failed banks:** their first prices over the counter, from the press and Yahoo. SVB's shares fell from $106.04 to $0.40,
  Signature's from $70 to $0.20, and First Republic's from $3.51 to $0.33.
- **If a company is not in the table,** a last return of −30% is assumed, and the delisting check names it. Today that is no company.

## Checks

What the rules do not repair is reported as a doubt. Each check is tested with an error planted on purpose. A doubt matters if a later
step reads that day: for a member of the index, its time in it and the 564 trading days before, and every day of SPY and the
development stocks.

| Check | What it doubts |
|---|---|
| Missing day | A trading day without a price |
| Closed day | A price on a day on which the exchange was closed |
| Invalid price | One that is not above zero, a high below the low, or an auction more than 0.5% outside the day's prices |
| Odd volume | Less than 5% of the usual volume, the median of the last 20 days |
| Jump | More than 25% from one close to the next, unless Yahoo has the same |
| Reversal | A price at least 15% away from those before and after it, in one direction. It would look like mean reversion |
| Wrong split | A split or spin-off that leaves a move of more than 15%, or a spin-off whose value nobody lists |
| Return | A total return more than 0.5% from that of Yahoo's adjusted close, although the prices agree. Days in our own table are left out |
| Ticker change | More than 10% on the first day under a new ticker |
| Delisting | Prices that end more than a day before or after the company left the market, or a company that left for an unknown price |
| Difference | A close more than 0.5% from Yahoo's |

Days that appear twice are refused with the [download](data_fields.md#downloads) already.

**Result for the whole index:** 130 doubts on days that a later step reads. Each has an explanation in
[`explained_doubts.csv`](../configs/explained_doubts.csv), and `sharpee check` shows only new ones.

| Doubts | Explanation |
|---|---|
| 50 jumps | Real, of companies that Yahoo no longer has: takeovers, results, and the crash of March 2020. The reasons are from general knowledge, and five were looked up |
| 33 different closes | Yahoo is wrong in 17. It often repeats the day before when a ticker is new, and the minutes before the end confirm our official auction. 16 are from 12 August 2019, when no closing auctions are listed and the last trade stands in |
| 22 extreme openings | Real: large auctions, often after a halt, and trades at the same price in the next minute. 13 are from March 2020 and March 2023 |
| 12 missing days | Mostly days before the official start of a spin-off, and two halts of Biogen |
| 11 returns | AT&T's dividends at Yahoo |
| 2 others | The first day after a spin-off of DuPont, and a day on which Yahoo repeats the one before |
