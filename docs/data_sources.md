# Data sources

Free sources only (D7). This page says what each one is used for, what it allows, and how its prices are adjusted.
Everything here was checked on 27 and 28 December 2026, on the source's own pages or by asking it.

| Source | Use | Account |
|---|---|---|
| [yfinance](#yfinance) | Main prices | None |
| [Alpaca](#alpaca) | Companies that left the market, and a second opinion on opening prices | Free |
| [FNSPID](#fnspid) | Reserve | None |
| [Sharadar's list of securities](#sharadars-list-of-securities) | Company IDs, ticker changes, last trading days | None |
| [fja05680/sp500](#fja05680sp500) | Index membership | None |

**In the code,** each price source is one class in [`src/sharpee/ingestion/`](../src/sharpee/ingestion/). They all answer
the same question in the same form, so one can replace another. None of them can be asked for a day after 2025. The command
`sharpee sources` tests every connection.

**Much depends on Alpaca.** Between 135 and 150 companies that were in the index since late 2014 are missing from Yahoo. SVB
Financial, which failed in 2023, is one of them, and no other source on this page has it. If Alpaca lacks it too, Gate 1
cannot pass for 2023.

## yfinance

| | |
|---|---|
| Use | Main prices |
| Access | No account. We introduce ourselves as a program. By default, yfinance presents itself as the Chrome browser |
| Limits | Not published. Yahoo turns away clients that ask too often |
| Adjustment | Prices, volume and dividends are adjusted for every split up to today. Spin-offs are listed as splits, such as 1.281 for General Electric in January 2023. `adj_close` is also adjusted for dividends |
| Storing | Yahoo's terms ask for permission before data is collected by a program. yfinance calls itself a tool for research and education, and Yahoo's service meant for personal use only |
| Training models | Not mentioned |
| Tested | All seven stocks that it had in the [feasibility test](../reports/feasibility.md) were complete and right from October 2013 on, but it had none of the five companies that left |
| Known problems | Lacks most companies that left: it covers 81% of index member-days in 2016 and 97% in 2025. Old tickers go to other companies: `FB` is a fund since 2025, and `CPWR` is no longer Compuware. `SBNY` is still Signature Bank, but only what was left of its shares after it had failed. A missing volume is reported as 0 |

## Alpaca

| | |
|---|---|
| Use | Companies that left the market since 2016, and a second opinion on opening prices. **Not tested yet:** that is 1.2 |
| Access | A free account for paper trading, which anyone can open with an email address |
| Limits | Prices since January 2016. 200 requests a minute. Its pages disagree on whether a free account gets old prices from [all exchanges](https://docs.alpaca.markets/docs/market-data-faq) or [only from IEX](https://docs.alpaca.markets/docs/historical-stock-data-1), a small one. 1.2 will show it |
| Adjustment | As traded. `adj_close` is adjusted for splits, dividends and spin-offs |
| Storing | Personal and non-commercial use only. Copies for publication or distribution are forbidden. A private copy is not mentioned |
| Training models | Not mentioned |
| Known problems | The open is the day's first regular trade on any exchange, not the official opening price. Its staff say that delisted companies stay in the data, but users have reported gaps |

It also lists mergers with the price paid, which 2.4 needs for final returns.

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
| Known problems | Kept by one person, and lists tickers instead of company IDs. Its history was rebuilt in December 2026 |

## Looked at and not used

| Source | Why not |
|---|---|
| Tiingo, free plan | Has almost every company that left, but its terms forbid saving any data and training models on it |
| OHLC.io, free plan | Has no company that was delisted before September 2026. Its documentation names Twitter and SVB as examples |
| Alpha Vantage, free plan | Only the last 100 days of prices |
| Cboe's website, through OpenBB | Its [terms](https://www.cboe.com/terms) ask for written consent before its data is stored or used to check other data. No dividends or splits |
| Nasdaq's website, through OpenBB | Its [terms](https://www.nasdaq.com/legal) forbid collecting its data, by program or by hand, and training models on it without written permission |
| Sharadar prices, Norgate, EODHD | Paid |
