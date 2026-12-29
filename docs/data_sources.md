# Data sources

Free sources only (D7). Everything here was checked between 27 and 29 December 2026, on the source's own pages or by asking it.
`sharpee sources` tests the connections.

| Source | Use | Account |
|---|---|---|
| [Alpaca](#alpaca) | Main prices from 2016 on | Free |
| [yfinance](#yfinance) | Prices before 2016, and a check on every price since | None |
| [FNSPID](#fnspid) | Reserve | None |
| [Sharadar's list of securities](#sharadars-list-of-securities) | Company IDs, ticker changes, last trading days | None |
| [fja05680/sp500](#fja05680sp500) | Index membership | None |

**Alpaca is the main source (D9),** because it has all 706 companies that were in the index since 2016. Yahoo lacks 128 of them
([coverage](../reports/coverage.md)). But Yahoo's closing prices are better, and it goes back further. So it checks Alpaca's
prices, and gives the years before 2016.

## yfinance

| | |
|---|---|
| Use | Prices before 2016, and a check on every price since |
| Access | No account |
| Limits | Not published. Yahoo turns away clients that ask too often |
| Adjustment | Prices, volume and dividends are adjusted for every split up to today. Spin-offs are listed as splits, such as 1.281 for General Electric in January 2023. `adj_close` is also adjusted for dividends |
| Storing | Yahoo's terms ask for permission before data is collected by a program. yfinance calls itself a tool for research and education, and Yahoo's service meant for personal use only |
| Training models | Not mentioned |
| Known problems | Drops a company as soon as it leaves the market, so more and more will be missing. Other errors are listed below |

**What we found wrong**

- **Old tickers** go to other companies: `FB` is a fund since 2025, and `CPWR` is no longer Compuware. `SBNY` is still Signature Bank,
  but only what was left of its shares after it had failed. `JCI` before September 2016 is Tyco, which Johnson Controls merged
  with. `COR` has twelve dividends of CoreSite, and `IR` four of the old Ingersoll Rand, which had these tickers before.
- **New tickers:** on the first day under a new one, the close is often still that of the day before.
- **Opening prices** are the day's first trade on any exchange, like Alpaca's daily ones, and [not the official open](data_checks.md).
- **Dividends** from before a spin-off are sometimes adjusted for it like the prices, and sometimes not, as for AT&T in 2022. 28 on index
  days since 2016 are missing, such as three of Everest's, and two of Broadcom's in 2018 are doubled.
- **Spin-offs:** one in the index since 2016 is in the prices but not in the list, Howmet's of April 2020. [Others](data_checks.md#our-own-table)
  are in neither, or have a wrong value.
- **Volume:** a missing one is reported as 0.

## Alpaca

| | |
|---|---|
| Use | Main prices from 2016 on, for every company |
| Access | A free account for paper trading, which anyone can open with an email address |
| Limits | Prices from all exchanges since January 2016. 200 requests a minute |
| Adjustment | As traded. `adj_close` is adjusted for splits and dividends, but not always for spin-offs, and it goes by ticker, see below |
| Storing | Personal and non-commercial use only. Copies for publication or distribution are forbidden. A private copy is not mentioned |
| Training models | Not mentioned |
| Auctions | Also free, since 2016: price and size of the opening and closing auction on each exchange. They give every [open and close](data_checks.md) |
| Known problems | Some closing prices, spin-offs and dividends are wrong, see below. The daily open is the day's first regular trade on any exchange, not the official opening price |

**What we found wrong**

- **Closing prices:** nearly always the same as Yahoo's, but more than 1% off in 180 cases, 163 of them on four days in March 2020.
  On the 12th, the S&P 500 fell by 9.5%, SPY by 9.6% at Yahoo and by 6.9% at Alpaca. Such an error corrects itself the next day,
  so it looks like mean reversion.
- **Mixed-up trades:** on 26 March 2018, Nordstrom's prices are blended with another stock's, 38% too high. It has left the market, so
  Yahoo can't show the error.
- **Days without trading** are sometimes filled with the last price and a volume of 0.
- **Lost years:** when a company's shares get a new number, as in a reverse split, its earlier prices are missing. Asked as of an
  earlier day, Alpaca still has them.
- **Spin-offs:** of seven that we looked at, `adj_close` ignores two (Pfizer in 2020, IBM in 2021) and is 5.6 points off in a third
  (3M in 2024). Yahoo was at most 1.1 points off in the five that we could work out.
- **Adjusted prices go by ticker,** not by company, so `adj_close` jumps on the day of a ticker change. On 1 April 2020, Howmet's fell
  by 80%, and the price itself by 18%. FB's is also adjusted for the dividends of the fund that has the ticker now.
- **Dividends:** of the 14,951 on index days since 2016 of companies that Yahoo has as well, 238 are wrong or missing, and 16 more were never
  paid:
  - Since April 2023, twelve companies based in Ireland, such as Accenture and Medtronic, have only 75% of the real amount, and NXP in
    the Netherlands has 85%. That matches the tax there.
  - 23 are missing, among them two of SPY's (March 2016 and June 2018). Another 84, from December 2025, are not listed yet, because they
    are paid after 2025.
  - 13 have another amount. Of three of Ford's (2016 to 2018) and six of Freeport's, for example, only a part is listed.
- **Dividends listed twice,** on 22 days in the index, because the shares got a new number or the payment day was corrected. An
  example is GE's of 25 June 2021. Freeport's are 50% too high on five more days, because a part is listed beside the total. But two
  equal ones can be real: Ford's of 18 February 2025 were a regular and a special one. `adj_close` has the same mistakes.
- **Older spin-offs** are listed as splits with odd ratios, such as 1.319 for Danaher in 2016. Some are missing, such as those of
  Raytheon in 2020 and Pentair in 2018. A stock dividend of Raymond James in April 2023 never happened. Where a company goes on as
  another one after a merger, the ratio can be that of the other company's shares, as for Johnson Controls in 2016.
- **Takeovers and failures** are only listed since about 2020. Celgene (2019) and Time Warner (2018) have none. SVB's end is listed
  under its later ticker, `SIVBQ`.
- **Ticker changes:** it does not know all of them, so we ask by [our own table](data_fields.md#companies).

What is wrong here is repaired by the [rules](data_checks.md#rules) and by [our own table](data_checks.md#our-own-table).

**Getting the key**

1. [Sign up](https://app.alpaca.markets/signup) for paper trading only. An email address is enough, and no money is needed.
2. In the dashboard, choose the paper account in the upper left corner.
3. Create the API keys on the right side of the home page, and copy both parts at once. The secret one is shown only once.
4. Open the file `.env` in the project folder and paste them after the two names. If the file is missing, copy
   [`.env.example`](../.env.example) first. Git ignores `.env`, so it stays on your computer.
5. Run `sharpee sources`. It should say that both sources work.

## FNSPID

| | |
|---|---|
| Use | Reserve, if Alpaca lacks companies that left. Also the only source of their prices from before 2016 |
| Access | A public archive on [Hugging Face](https://huggingface.co/datasets/Zihan1004/FNSPID), without an account |
| Limits | Ends on 28 December 2023. For many companies that have left since, it already stops on 2 July 2020. Of the days when companies that later left were in the index, it holds between 44% and 74% a year from 2016 to 2023 |
| Adjustment | Like Yahoo's, for splits and spin-offs up to December 2023. Checked on Apple, NVIDIA and General Electric |
| Storing | Allowed for non-commercial use, with credit to the authors (CC BY-NC 4.0) |
| Training models | Allowed under the same licence |
| Known problems | Seems to be a copy of Yahoo's prices. SVB, Celgene and Time Warner are missing |

## Sharadar's list of securities

| | |
|---|---|
| Use | Company IDs that never change, ticker changes, first and last trading days |
| Access | Public, with the sample key from [its documentation](https://sharadar.com/docs/tickers) |
| Limits | No prices, except for the 30 companies of the Dow Jones index over five years |
| Adjustment | None, because there are no prices in it |
| Storing | Personal use only, and never published. An AI service may only see excerpts |
| Training models | Own predictive models are allowed |
| Known problems | Uses the latest ticker of each company. Covers 99.9% of index member-days, counted by first and last trading day |

## fja05680/sp500

| | |
|---|---|
| Use | Members of the S&P 500 on every day |
| Access | [GitHub](https://github.com/fja05680/sp500), fixed at commit `5c34a7e3f7` of 21 December 2026 |
| Limits | None |
| Adjustment | None, because there are no prices in it |
| Storing | Allowed (MIT licence) |
| Training models | Allowed (MIT licence) |
| Known problems | Kept by one person, and lists tickers instead of company IDs. Its history was rebuilt in December 2026. Four ticker changes were a day off, and seven tickers passed to another company without a note. Our corrected copy is [`index_members.csv`](../configs/index_members.csv) |

## Looked at and not used

| Source | Why not |
|---|---|
| Tiingo, free plan | Has almost every company that left, but its terms forbid saving any data and training models on it |
| OHLC.io, free plan | Has no company that was delisted before September 2026. Its documentation names Twitter and SVB as examples |
| Alpha Vantage, free plan | Only the last 100 days of prices |
| Cboe's website, through OpenBB | Its [terms](https://www.cboe.com/terms) ask for written consent before its data is stored or used to check other data. No dividends or splits |
| Nasdaq's website, through OpenBB | Its [terms](https://www.nasdaq.com/legal) forbid collecting its data, by program or by hand, and training models on it without written permission |
| Sharadar prices, Norgate, EODHD | Paid |
