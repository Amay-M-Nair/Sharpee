# Is free data good enough?

The small test of step 1.2 in the [plan](../docs/overhaul_plan.md), on 11 companies and SPY, with daily data from 2013-10-01 to 2025-12-31. Meta is in it twice, because it was FB until June 2022.

## Short answer

| Question | yfinance | alpaca |
| --- | --- | --- |
| 1. Can we get daily data since January 2016? | 7 of 13 | 13 of 13 |
| 2. Is every trading day there? | 7 of 7 | 13 of 13 |
| 3. Are adjusted prices right? | 7 of 7 | 11 of 13 |
| 4. Can we get all dividends and splits? | 7 of 7 | 9 of 10 |
| 5. Can we get companies that left the market? | 0 of 5 | 5 of 5 |
| 6. Can we see ticker changes, spin-offs, takeovers and failures? | 0 of 7 | 3 of 7 |
| 7. May we store and use the data? | For personal use, but Yahoo wants to be asked first | For personal use |

The numbers count good answers, out of the stocks to which a question applies.

**SVB Financial decides.** Gate 1 cannot pass without its prices. yfinance: no. alpaca: until its last day, 2023-03-09.

## Every stock

| Stock | Source | Since 2016 | Missing days | Adjusted prices | Dividends and splits | Left the market | Other changes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Apple | yfinance | since 2013-10-01 | none of 3,082 | right | 40 dividends, 1 split | still listed | nothing happened |
| Apple | alpaca | since 2016-01-04 | none of 2,514 | right | 40 dividends, 1 split | still listed | nothing happened |
| NVIDIA | yfinance | since 2013-10-01 | none of 3,082 | right | 40 dividends, 2 splits | still listed | nothing happened |
| NVIDIA | alpaca | since 2016-01-04 | none of 2,514 | right | 40 dividends, 2 splits | still listed | nothing happened |
| JPMorgan Chase | yfinance | since 2013-10-01 | none of 3,082 | right | 40 dividends, no splits | still listed | nothing happened |
| JPMorgan Chase | alpaca | since 2016-01-04 | none of 2,514 | right | 40 dividends, no splits | still listed | nothing happened |
| ExxonMobil | yfinance | since 2013-10-01 | none of 3,082 | right | 40 dividends, no splits | still listed | nothing happened |
| ExxonMobil | alpaca | since 2016-01-04 | none of 2,514 | right | 40 dividends, no splits | still listed | nothing happened |
| Pfizer | yfinance | since 2013-10-01 | none of 3,082 | right | 40 dividends, no splits | still listed | **spin-off listed as a split of 1.054** |
| Pfizer | alpaca | since 2016-01-04 | none of 2,514 | **1 wrong day, the first on 2020-11-17** | 40 dividends, no splits | still listed | spin-off listed |
| SPY | yfinance | since 2013-10-01 | none of 3,082 | right | 40 dividends, no splits | still listed | nothing happened |
| SPY | alpaca | since 2016-01-04 | none of 2,514 | **1 wrong day, the first on 2025-12-19; 0.9983 times the known close of 2020-09-30** | **37 dividends, no splits. Known: 40 dividends, no splits** | still listed | nothing happened |
| Meta | yfinance | since 2013-10-01 | none of 3,082 | right | 8 dividends, no splits | still listed | **new ticker not mentioned** |
| Meta | alpaca | since 2016-01-04 | none of 2,514 | right | 8 dividends, no splits | still listed | new ticker listed |
| Meta, asked for as FB | yfinance | **no** | no data | no data | no data | still listed | nothing happened |
| Meta, asked for as FB | alpaca | since 2016-01-04 | none of 1,511 | right | no dividends, no splits | still listed | nothing happened |
| Twitter | yfinance | **no** | no data | no data | no data | **no** | **no** |
| Twitter | alpaca | since 2016-01-04 | none of 1,718 | right | no dividends, no splits | until its last day, 2022-10-27 | takeover listed |
| SVB Financial | yfinance | **no** | no data | no data | no data | **no** | **no** |
| SVB Financial | alpaca | since 2016-01-04 | none of 1,808 | right | no dividends, no splits | until its last day, 2023-03-09 | **failure not mentioned** |
| Signature Bank | yfinance | **no** | no data | no data | no data | **no** | **no** |
| Signature Bank | alpaca | since 2016-01-04 | none of 1,809 | right | 19 dividends, no splits, not checked | until its last day, 2023-03-10 | **failure not mentioned** |
| Celgene | yfinance | **no** | no data | no data | no data | **no** | **no** |
| Celgene | alpaca | since 2016-01-04 | none of 979 | right | no dividends, no splits, not checked | until its last day, 2019-11-20 | **takeover not mentioned** |
| Time Warner | yfinance | **no** | no data | no data | no data | **no** | **no** |
| Time Warner | alpaca | since 2016-01-04 | none of 617 | right | 10 dividends, no splits, not checked | until its last day, 2018-06-14 | **takeover not mentioned** |

## Do yfinance and alpaca agree?

Days on which their prices are more than 0.1% apart, and the largest difference.

| Stock | Days compared | Closing price | Opening price |
| --- | --- | --- | --- |
| Apple | 2,514 | 5 days, 0.14% | 19 days, 1.07% |
| NVIDIA | 2,514 | 1 day, 0.11% | 21 days, 0.35% |
| JPMorgan Chase | 2,514 | 1 day, 0.13% | 34 days, 2.84% |
| ExxonMobil | 2,514 | 3 days, 5.51% | 21 days, 9.10% |
| Pfizer | 2,514 | 3 days, 1.54% | 37 days, 1.89% |
| SPY | 2,514 | 20 days, 2.87% | 21 days, 1.39% |
| Meta | 2,514 | 4 days, 0.20% | 15 days, 2.46% |

## How it was checked

- **Missing days:** against the holidays of the New York Stock Exchange, not against another price source.
- **Adjusted prices:** every daily return has to follow from the closing prices, splits and dividends, within 0.1%. One closing price has to match a published one. Berkshire publishes the value and number of its shares every quarter, and so the price.
- **Dividends:** companies that pay every quarter have 40 from 2016 to 2025.
- **Storing and use:** the terms are described in [data sources](../docs/data_sources.md).

| Stock | Known | Published by |
| --- | --- | --- |
| Apple | $364.80 at the close of 2020-06-30, 40 dividends, split 4 for 1 on 2020-08-31 | [Berkshire's holdings](https://www.sec.gov/Archives/edgar/data/1067983/000095012320009058/0000950123-20-009058-index.htm), [Apple](https://www.apple.com/ca/newsroom/2020/07/apple-reports-third-quarter-results/) |
| NVIDIA | $751.19 at the close of 2021-07-19, 40 dividends, split 4 for 1 on 2021-07-20, split 10 for 1 on 2024-06-10 | [Motley Fool](https://www.fool.com/investing/2021/07/20/is-nvidia-stock-a-buy-now-after-the-4-for-1-stock), [Nasdaq](https://www.nasdaq.com/articles/nvidias-10-1-stock-split-has-arrived-heres-what-happens-next) |
| JPMorgan Chase | $139.40 at the close of 2019-12-31, 40 dividends | [financial highlights 2019](https://about.jpmorganchase.com/content/dam/jpmc/jpmorgan-chase-and-co/investor-relations/documents/financial-highlights-2019.pdf) |
| ExxonMobil | $44.72 at the close of 2020-06-30, 40 dividends | [annual report 2020](https://www.sec.gov/Archives/edgar/data/34088/000003408821000012/0000034088-21-000012-index.html) |
| Pfizer | $36.70 at the close of 2020-09-30, 40 dividends, spin-off on 2020-11-17 | [Berkshire's holdings](https://www.sec.gov/Archives/edgar/data/1067983/000095012320012127/0000950123-20-012127-index.htm), [Pfizer](https://www.sec.gov/Archives/edgar/data/78003/000119312520298356/d72492d8k.htm) |
| SPY | $334.90 at the close of 2020-09-30, 40 dividends | [Berkshire's holdings](https://www.sec.gov/Archives/edgar/data/1067983/000095012320012127/0000950123-20-012127-index.htm) |
| Meta | $336.35 at the close of 2021-12-31, 8 dividends, new ticker on 2022-06-09 | [annual report 2021](https://www.sec.gov/Archives/edgar/data/1326801/000132680122000018/fb-20211231.htm), [annual report 2025](https://www.sec.gov/Archives/edgar/data/1326801/000162828026003942/meta-20251231.htm), [Nasdaq](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2022-125) |
| Meta, asked for as FB | $336.35 at the close of 2021-12-31, no dividends, last day 2021-12-31 | [annual report 2021](https://www.sec.gov/Archives/edgar/data/1326801/000132680122000018/fb-20211231.htm) |
| Twitter | $53.70 at the close of 2022-10-27, no dividends, last day 2022-10-27, then a takeover | [New York Stock Exchange](https://www.sec.gov/Archives/edgar/data/876661/000087666122000890/0000876661-22-000890.txt), [Fast Company](https://www.fastcompany.com/90802389/twitter-twtr-stock-halted-nyse-musk/), [annual report 2021](https://www.sec.gov/Archives/edgar/data/1418091/000141809122000029/twtr-20211231.htm) |
| SVB Financial | $106.04 at the close of 2023-03-09, no dividends, last day 2023-03-09, then a failure | [Nasdaq](https://www.tipranks.com/news/press-releases/nasdaq-halts-svb-financial-group), [annual report 2022](https://www.sec.gov/Archives/edgar/data/719739/000071973923000021/sivb-20221231.htm) |
| Signature Bank | $70.00 at the close of 2023-03-10, last day 2023-03-10, then a failure | [Nasdaq](https://www.tipranks.com/news/press-releases/nasdaq-halts-signature-bank) |
| Celgene | last day 2019-11-20, then a takeover | [Nasdaq](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2019-65) |
| Time Warner | last day 2018-06-14, then a takeover | [Time Warner](https://www.sec.gov/Archives/edgar/data/0001105705/000095015718000694/form8-k.htm) |

Its script has done its job and is no longer in the branch: `git show 4dd062a:scripts/feasibility.py`.

*Run 0004, 2026-12-28.*
