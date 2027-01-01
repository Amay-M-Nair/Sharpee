# Data fields

How prices, corporate actions and companies are stored, whatever source they come from. The code is in
[`src/sharpee/ingestion/`](../src/sharpee/ingestion/) and [`src/sharpee/preprocessing/`](../src/sharpee/preprocessing/).

**Everything is as traded:** the dollars and shares that people saw on that day. Prices and corporate actions are separate
tables, so that nobody has to guess what a price already contains. [Returns](data_checks.md#returns) are built from both.

## Prices

One row per company, day and source.

| Field | Meaning | Used for |
|---|---|---|
| `security` | Permanent ID of the company, see [below](#companies) | Following a company through ticker changes |
| `date` | Trading day in New York | |
| `open` | In a download, the day's first trade, in dollars. In the [processed data](#processed-data), the opening auction | Filling trades |
| `high`, `low` | Highest and lowest price | Finding wrong prices |
| `close` | In a download, the day's last trade. In the processed data, the closing auction | Signals, and the $5 minimum |
| `volume` | Shares traded | Choosing the most traded stocks |
| `adj_close` | The source's own price, adjusted for everything | Checking our returns, nothing else |
| `auction_open`, `auction_close` | Price of the official auctions on the stock's main exchange. Only Alpaca has them | Becoming the open and the close |
| `auction_open_size`, `auction_close_size` | Shares traded in them | Telling a real auction from one on a side exchange |
| `source` | `yfinance` or `alpaca` | Comparing the two |

## Corporate actions

One row per event and source, on the first day without the right to it.

| Kind | In a download | In the [processed data](#processed-data) |
|---|---|---|
| `dividend` | Dollars per share, as paid | The same |
| `split` | New shares per old share. Yahoo also lists spin-offs here, and so does Alpaca before about 2020: the price with the new company, divided by the price without it | New shares per old share |
| `spin_off` | Shares of the new company per share. Only Alpaca has it | The value of those shares, in dollars per old share |
| `final` | | What a share brought when the company left the market, in dollars, on the first day without trading |

## Companies

A ticker is not a name. FB became META, and DOW has been two companies. So every company that was in the index since October
2013 has a permanent ID, 752 in all. Two share classes, such as GOOG and GOOGL, are two securities.

| ID | Company |
|---|---|
| `META` | Meta Platforms, also for its years as FB |
| `TWTR-2022` | Twitter. The year is its last one in the index |
| `DD` | Today's DuPont. It was Dow Chemical (DOW) first, and then DowDuPont (DWDP) |
| `DD-2017` | The old DuPont |

An ID was given once, by what was known at the end of 2025, and never changes.
[`index_members.csv`](../configs/index_members.csv) says which company had which ticker in the index, and on which days.

**How the table was made.** [`index_members.py`](../scripts/index_members.py) combines the
[list of index members](data_sources.md#fja05680sp500), which knows only tickers, with
[Sharadar's list](data_sources.md#sharadars-list-of-securities), which knows the earlier tickers of each company. Two kinds of
mistakes in the list of members are corrected:

- Four ticker changes were a day off.
- Seven tickers passed to another company without a note: CB, FOX, FOXA, FTI, GOOG, IR and UA.

**How it was checked** (run 0007). There were 51 ticker changes since 2016, and all 51 dates are right. For 41 of them, Alpaca has
the same prices from before the change under both tickers, and for 6 Yahoo has them. The other 4 are confirmed by official
notices: [Arconic](https://www.sec.gov/Archives/edgar/data/0000004281/000119312516755445/d273759dex991.htm),
[both classes of the old Fox](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2019-26) and
[Warner Bros. Discovery](https://www.sec.gov/Archives/edgar/data/1437107/000119312522103051/d328161dex991.htm). The 9 changes before
2016 could not be checked with prices.

**Compared with a second list** on 1 January 2027: [Wikipedia's history of the index](https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500),
which names the official notice for each change. Of 421 companies that were added or removed from 2016 to 2025, 407 are on the same day, and
13 are one or two trading days apart, mostly around a merger. The last one, Baker Hughes in 2017, only has its later ticker there. No monthly
choice of the 100 stocks depends on these days.

**Why the sources can't do this for us.** Alpaca does not know 10 of these changes. And where a ticker was taken over, it joins
two companies into one series. Under `FOXA`, the old Fox closed at $51 on 18 March 2019, and the new Fox 21% lower a day later.
Nobody lost that money, but a backtest would believe it. So each ticker is asked for on its own, and never on days when another
company in the index had it.

**Before it joined the index,** a company is asked for by its first ticker in it. Four had another one until shortly before:
Ingersoll Rand (`GDI`), Evergy (`WR`), IHS Markit (`MRKT`) and Envision (`AMSG`). They are in
[`securities.py`](../src/sharpee/ingestion/securities.py), and their prices go on without a jump.

## Downloads

`sharpee download alpaca META TWTR-2022` asks a source for companies by their ID, on all days on which they traded, and saves what
it has. Without an ID, it takes every company of the index and SPY, which needs 20 minutes at Alpaca and 3 at Yahoo. A download is
never changed. Its own ID is the source and the time in UTC, such as `alpaca-20261229-184433`.

**If it stops,** for example because the connection is lost for more than eight minutes, the same command goes on where it stopped.
Until then, the answers wait in a folder `.unfinished-…`.

It keeps the source's own values. So Yahoo's prices are still [adjusted for later splits](#yahoos-prices-back-to-what-they-were), and
a dividend can appear twice. Another download from Yahoo never gives the same file, as its `adj_close` differs in the seventh digit.

## Processed data

`sharpee build ALPACA_ID YFINANCE_ID` turns two downloads into the data that every later step uses. It applies the
[rules](data_checks.md#rules): everything is as traded, the open and the close are the official auctions, and Yahoo gives the years
before 2016. The corporate actions are one list, in which `source` says where each one comes from: `alpaca`, `yfinance`, or
`own` for [our own table](data_checks.md#our-own-table). `adj_close` and the auction columns are gone. What the checks still doubt is
saved beside the prices.

**The same downloads always give the same files.** The ID, such as `clean-d1919beb`, comes from their checksums, so equal data has
an equal name. After a rebuild, the command says whether it is the same as before. Only committed code can build, and the manifest
names the commit.

## The stocks of each month

```python
market = load("clean-d1919beb", "point_in_time")          # from sharpee.preprocessing.universe
with new_run("tuning", model="ou", data=market, ...) as run:
```

`load` opens a dataset together with a universe: `point_in_time`, `development`, or `index_members` for Gate 4. `market.chosen` says
for each day and company whether it belongs to the universe. The choice follows the
[specification](specification.md#the-two-datasets), on the last trading day of the month before. Changing every later price in the
real data, at six different days, changed no choice made until then.

**The data names its own universe in the log,** so a run cannot be logged under the wrong one.

## The returns of every company

```python
signals = signal_returns(market.data.prices, market.data.actions)     # from sharpee.preprocessing.returns
trades = trade_returns(market.data.prices, market.data.actions)
```

Both are tables of [total returns](data_checks.md#returns), with a row for each trading day and a column for each company and SPY,
chosen or not. On the row of day `t`, `signals` has the return up to the close of `t`, and `trades` what a trade decided after that close
earns, by the rules of the [specification](specification.md#timing). So the two never share a price. `night_returns` is the part of `signals`
that is over at the open.

**An empty cell is not a return of 0.** In `trades`, it means that the trade cannot be filled, or that nobody knows yet how it ends, as on the
last two days of the data. [An example by hand](../tests/test_returns.py) has a split, a dividend, a missing opening price and a company
that leaves the market.

## Factors and residuals

```python
chosen = choose(market.data.prices, "point_in_time", settings, before=settings.strategies.ou.window)
factors = monthly_factors(signals, chosen, settings)     # from sharpee.features.pca_residuals
left = residuals(signals, factors)
```

`before` adds the days behind the first decision to the [stocks of each month](#the-stocks-of-each-month). For each month, `factors` holds
the `weights` (`Q`), the `loadings` (`B`) and the `risk` (`σ`) as the [specification](specification.md#factors-and-residuals) defines them.
`left` is a table like `signals`, from October 2015 on. `residuals` works on `trades` as well, and always takes the fit of the row's own
month.

## The OU fit

```python
score = s_score(left, settings)                          # from sharpee.features.ou_fit
held = positions(score, chosen, settings)                # from sharpee.strategies.ou
plain = plain_fit(left, settings)
b = corrected(plain, settings)
```

All four are tables like `left`. On the row of day `t` is what the 60 days that end with `t` say, as the
[specification](specification.md#the-ou-fit) defines it.

- `score` is empty if the fit does not pass the speed filter.
- `held` is 1 for long, −1 for short and 0 for none, as decided after the close of `t`. So it belongs to the same row of `trades`.
- `b` is for reports, and `half_life(b)` turns it into days. It is empty only if one of the residuals is missing. A price that does not return
  to its mean has a `b` of 1 instead.

## From prices to money

```python
ready = prepare(market.data.prices, market.data.actions, settings)     # from sharpee.backtesting.prepare
wanted, strength = signals(ready.left, ready.chosen, settings)         # from sharpee.strategies.ou
full, small = books(wanted, strength, ready.stocks, ready.factors, settings)     # from sharpee.portfolio.construction
watched = exposures(small, ready.factors)
found = backtest(small, ready.openings, settings.costs.base)           # from sharpee.backtesting.engine
trades = found.log()
```

These are all steps from the prices to a result. The first line does what the sections above describe, and it is the same for every strategy. Each
strategy has its own `signals`. [Tests](../tests/test_whole_chain.py) run these lines on an invented market, for the eight points of the proposal.

- `ready` has the `chosen` stocks of each month, the `stocks` among them that can be held on a day, the `factors`, the residuals `left`, and the
  `openings`: the `price` of each opening auction, `move`, which is the [total return](data_checks.md#returns) since the one before, and `cash`, the part of
  it that was paid out, such as a dividend.
- `wanted` and `strength` are what a strategy hands over: its positions, and how strong the signals behind them are.
- `full` and `small` are the weights of the [two books](specification.md#the-portfolio), as shares of their money. A row is decided after its day's
  close, so it belongs to the same row of `trade_returns`.
- `watched` has for each day the `total` and `net` exposure, the largest one to a `company` and to a `factor`, the number of `stocks`, and the net
  exposure to each sector.
- `found` is what happened to the book, by these [rules](specification.md#how-a-book-is-traded) and with these [costs](specification.md#costs). It has a row
  for each signal day, and its numbers are shares of the money in the book at the opening after it. `held` is the book after that opening, and `trades`
  what was bought for it, or sold if it is below zero. `earned` is what it brought until the next opening, `costs` has a column for each kind of
  cost, and `net` is what is left. `fills` has the days of these openings, and `prices` their prices.
- `log` lists every trade with the days of its signal and its fill, its price and its size.

With `settings.costs.scenarios["late"]`, everything is filled a day later.

## Where everything is

| In `data/` | Contents | Public? |
|---|---|---|
| `raw/<source>/<ID>/` | A download: `prices`, `actions`, and `tickers` with what each company was asked for by, and on which days | No |
| `processed/<ID>/` | `prices`, `actions` and `doubts` after the rules | No |
| `quarantine/<ID>/` | Companies whose data breaks the form, with the reasons in `report.txt`. They are left out of the download | No |
| `reference/` | Today's ticker and the trading days of every company, from [Sharadar's list](data_sources.md#sharadars-list-of-securities) | No |
| `manifests/<ID>.json` | Where a download or dataset comes from: source, date, range of days, adjustment, symbol map, and a checksum per file | Yes |

Every file is compared with its checksum when it is opened, and refused if it has changed. Manifests are the only part in the
repository, because they hold no prices. For the symbol map, they give the checksum of
[`index_members.csv`](../configs/index_members.csv). The full map stays in `raw/`, since a part of it comes from Sharadar's list.

## Yahoo's prices, back to what they were

Yahoo divides every price by the splits and spin-offs that came later, and multiplies the volume by them. We take that back.

- **Splits of 2026** are in its prices too, but we must not ask for them. On the last days of 2025, Yahoo's and Alpaca's prices
  are exactly this factor apart. It was found for 4 of the 100 development stocks, and the other 96 have none.
- **One spin-off is missing.** Howmet's of April 2020 is in Yahoo's prices, as a factor of 1.304, but not in its list. In the
  whole index since 2016, it is the only one (run 0008).
