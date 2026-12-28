"""Is free data good enough? The proposal's seven questions, for a few stocks and every source (1.2 in the plan).

    python scripts/feasibility.py          # ask every source and print the report, in under a minute
    python scripts/feasibility.py --log    # and record the run, with reports/feasibility.md

The answers are compared with facts that do not come from these sources: company filings, official notices and the
holidays of the exchange. A source without a key is not tested, and the report says so. A failed request stops the test,
because it would look like missing data.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from sharpee.config import LAST_OPEN_DATE, load_settings
from sharpee.ingestion import SOURCES, Download, MissingKey, NoData, Provider, open_provider
from sharpee.registry import new_run
from sharpee.validation.calendar import sessions

SETTINGS = load_settings()
FIRST = SETTINGS.data.first_price_date              # the warm-up starts here
START = sessions(SETTINGS.data.first_decision_date, LAST_OPEN_DATE)[0]        # the first trading day of 2016
MAX_ERROR = 0.001                                   # of a daily return. Dividends are rounded, so some error is normal
SAME_PRICE = 0.0005                                 # as a share of the price. Some known prices are rounded as well
AT_ONCE = {"yfinance": 1, "alpaca": 4}              # requests at the same time. Yahoo turns away clients that hurry

QUESTIONS = ("Can we get daily data since January 2016?", "Is every trading day there?", "Are adjusted prices right?",
             "Can we get all dividends and splits?", "Can we get companies that left the market?",
             "Can we see ticker changes, spin-offs, takeovers and failures?", "May we store and use the data?")
COLUMNS = ("Since 2016", "Missing days", "Adjusted prices", "Dividends and splits", "Left the market", "Other changes")
TERMS = {"yfinance": "For personal use, but Yahoo wants to be asked first", "alpaca": "For personal use"}

BERKSHIRE = "[Berkshire's holdings](https://www.sec.gov/Archives/edgar/data/1067983/{})"
JUNE_2020 = BERKSHIRE.format("000095012320009058/0000950123-20-009058-index.htm")
SEPTEMBER_2020 = BERKSHIRE.format("000095012320012127/0000950123-20-012127-index.htm")
META_2021 = "[annual report 2021](https://www.sec.gov/Archives/edgar/data/1326801/000132680122000018/fb-20211231.htm)"


@dataclass(frozen=True)
class Stock:
    """What is known about a stock without asking any of the sources, and where that is published."""

    symbol: str
    name: str
    published: str
    close: tuple[date, float] | None = None          # one closing price, as it traded that day
    dividends: int | None = 0                        # first days without the right to one, since 2016. None: unknown
    splits: dict[date, float] = field(default_factory=dict)
    event: str = ""                                  # spin-off, new ticker, takeover or failure
    event_day: date | None = None                    # of a spin-off or a new ticker: the first day after it
    last: date = LAST_OPEN_DATE                      # the last day with this ticker

    @property
    def left(self) -> bool:
        return self.event in ("takeover", "failure")

    @property
    def known(self) -> str:
        facts = [f"${self.close[1]:.2f} at the close of {self.close[0]}"] if self.close else []
        facts += [count(self.dividends, "dividend")] if self.dividends is not None else []
        facts += [f"split {ratio:g} for 1 on {day}" for day, ratio in self.splits.items()]
        facts += [f"{self.event} on {self.event_day}"] if self.event_day else []
        if self.last < LAST_OPEN_DATE:
            facts.append(f"last day {self.last}" + (f", then a {self.event}" if self.left else ""))
        return ", ".join(facts)


STOCKS = (
    Stock("AAPL", "Apple", f"{JUNE_2020}, [Apple](https://www.apple.com/ca/newsroom/2020/07/apple-reports-third-quarter-"
          "results/)", (date(2020, 6, 30), 364.80), 40, {date(2020, 8, 31): 4.0}),
    Stock("NVDA", "NVIDIA", "[Motley Fool](https://www.fool.com/investing/2021/07/20/is-nvidia-stock-a-buy-now-after-the-4-"
          "for-1-stock), [Nasdaq](https://www.nasdaq.com/articles/nvidias-10-1-stock-split-has-arrived-heres-what-happens-"
          "next)", (date(2021, 7, 19), 751.19), 40, {date(2021, 7, 20): 4.0, date(2024, 6, 10): 10.0}),
    Stock("JPM", "JPMorgan Chase", "[financial highlights 2019](https://about.jpmorganchase.com/content/dam/jpmc/jpmorgan-"
          "chase-and-co/investor-relations/documents/financial-highlights-2019.pdf)", (date(2019, 12, 31), 139.40), 40),
    Stock("XOM", "ExxonMobil", "[annual report 2020](https://www.sec.gov/Archives/edgar/data/34088/000003408821000012/"
          "0000034088-21-000012-index.html)", (date(2020, 6, 30), 44.72), 40),
    Stock("PFE", "Pfizer", f"{SEPTEMBER_2020}, [Pfizer](https://www.sec.gov/Archives/edgar/data/78003/000119312520298356/"
          "d72492d8k.htm)", (date(2020, 9, 30), 36.70), 40, event="spin-off", event_day=date(2020, 11, 17)),
    Stock("SPY", "SPY", SEPTEMBER_2020, (date(2020, 9, 30), 334.90), 40),
    Stock("META", "Meta", f"{META_2021}, [annual report 2025](https://www.sec.gov/Archives/edgar/data/1326801/"
          "000162828026003942/meta-20251231.htm), [Nasdaq](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2022-125)",
          (date(2021, 12, 31), 336.35), 8, event="new ticker", event_day=date(2022, 6, 9)),
    Stock("FB", "Meta, asked for as FB", META_2021, (date(2021, 12, 31), 336.35), last=date(2021, 12, 31)),
    Stock("TWTR", "Twitter", "[New York Stock Exchange](https://www.sec.gov/Archives/edgar/data/876661/"
          "000087666122000890/0000876661-22-000890.txt), [Fast Company](https://www.fastcompany.com/90802389/"
          "twitter-twtr-stock-halted-nyse-musk/), [annual report 2021](https://www.sec.gov/Archives/edgar/data/1418091/"
          "000141809122000029/twtr-20211231.htm)", (date(2022, 10, 27), 53.70), event="takeover",
          last=date(2022, 10, 27)),
    Stock("SIVB", "SVB Financial", "[Nasdaq](https://www.tipranks.com/news/press-releases/nasdaq-halts-svb-financial-"
          "group), [annual report 2022](https://www.sec.gov/Archives/edgar/data/719739/000071973923000021/"
          "sivb-20221231.htm)", (date(2023, 3, 9), 106.04), event="failure", last=date(2023, 3, 9)),
    Stock("SBNY", "Signature Bank", "[Nasdaq](https://www.tipranks.com/news/press-releases/nasdaq-halts-signature-bank)",
          (date(2023, 3, 10), 70.00), None, event="failure", last=date(2023, 3, 10)),
    Stock("CELG", "Celgene", "[Nasdaq](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2019-65)", None, None,
          event="takeover", last=date(2019, 11, 20)),
    Stock("TWX", "Time Warner", "[Time Warner](https://www.sec.gov/Archives/edgar/data/0001105705/000095015718000694/"
          "form8-k.htm)", None, None, event="takeover", last=date(2018, 6, 14)),
)


def count(number: int, word: str) -> str:
    return f"{number or 'no'} {word}{'' if number == 1 else 's'}"


# ---------------------------------------------------------------- asking


def ask(source: Provider, stock: Stock) -> Download | None:
    """None if the source has nothing. A failed request is an error, never an answer."""
    try:
        return source.fetch(stock.symbol, FIRST, stock.last)
    except NoData:
        return None


EVENTS = {"cash_mergers": "takeover", "stock_mergers": "takeover", "stock_and_cash_mergers": "takeover",
          "name_changes": "new ticker", "worthless_removals": "failure"}


def ask_events(source: Provider, stock: Stock) -> set[str]:
    """Which takeovers, failures and new tickers the source lists for this company. Only Alpaca has such a list."""
    if source.name != "alpaca" or not stock.event:
        return set()
    found = set()
    for page in source._pages("/v1/corporate-actions", {
            "symbols": stock.symbol, "start": FIRST.isoformat(), "end": LAST_OPEN_DATE.isoformat(), "limit": 1000,
            "types": "cash_merger,stock_merger,stock_and_cash_merger,name_change,worthless_removal"}):
        for group, event in EVENTS.items():
            for action in (page.get("corporate_actions") or {}).get(group) or []:
                # not the acquirer_symbol, because the buyer in a takeover stays in the market
                if stock.symbol in [action.get(k) for k in ("acquiree_symbol", "old_symbol", "new_symbol", "symbol")]:
                    found.add(event)
    return found


# ---------------------------------------------------------------- answering: each answer is [good, text]
#
# good is None where a question does not apply to a stock.


def of_kind(actions: pd.DataFrame, kind: str) -> pd.Series:
    return actions[actions["kind"] == kind]["value"]


def since_2016(found: Download) -> list:
    first = found.prices.index[0]
    return [bool(first <= START), f"{'since' if first <= START else 'only since'} {first:%Y-%m-%d}"]


def missing_days(stock: Stock, found: Download) -> list:
    """A day also counts as missing if one of its prices is missing."""
    have = found.prices.index
    days = sessions(have[0].date(), stock.last)
    wrong = [f"{len(d)} {what}, the first on {d[0]:%Y-%m-%d}" for d, what in (
        (days.difference(found.prices.dropna().index), "missing"),
        (have.difference(days), "on which the exchange was closed")) if len(d)]
    return [not wrong, "; ".join(wrong) or f"none of {len(days):,}"]


def wrong_days(found: Download, split_adjusted: bool) -> pd.DatetimeIndex:
    """Days on which adj_close does not move as the closing prices, splits and dividends say it should.

    A spin-off is the other way round. The price falls by the value of the new company, which is no loss, so there it is
    wrong if adj_close falls with it.
    """
    close, adjusted = found.prices["close"], found.prices["adj_close"]
    paid = of_kind(found.actions, "dividend").groupby(level=0).sum().reindex(close.index, fill_value=0.0)
    split = of_kind(found.actions, "split").groupby(level=0).prod().reindex(close.index, fill_value=1.0)
    right = close * (1.0 if split_adjusted else split) / (close.shift() - paid)
    differs = (adjusted / adjusted.shift() / right - 1).abs() > MAX_ERROR
    return close.index[differs != close.index.isin(of_kind(found.actions, "spin_off").index)]


def as_traded(found: Download, split_adjusted: bool, column: str) -> pd.Series:
    """Prices as they were on each day, without the splits that came later."""
    prices = found.prices[column]
    if split_adjusted:
        for day, ratio in of_kind(found.actions, "split").items():
            prices = prices.where(prices.index >= day, prices * ratio)
    return prices


def adjusted_prices(stock: Stock, found: Download, split_adjusted: bool) -> list:
    off, wrong = wrong_days(found, split_adjusted), []
    if len(off):
        wrong.append(f"{count(len(off), 'wrong day')}, the first on {off[0]:%Y-%m-%d}")
    if stock.close:
        day, known = stock.close
        times = as_traded(found, split_adjusted, "close").get(pd.Timestamp(day), np.nan) / known
        if not abs(times - 1) < SAME_PRICE:                                # NaN is wrong as well
            wrong.append(f"no close on {day}" if np.isnan(times) else f"{times:.4g} times the known close of {day}")
    return [not wrong, "; ".join(wrong) or "right"]


def spin_off_as_split(stock: Stock, found: Download) -> pd.Series:
    """Yahoo lists a spin-off as a split with an odd ratio."""
    splits = of_kind(found.actions, "split")
    return splits[splits.index == pd.Timestamp(stock.event_day)] if stock.event == "spin-off" else splits[:0]


def dividends_and_splits(stock: Stock, found: Download) -> list:
    actions = found.actions[found.actions.index >= START]
    paid, splits = len(of_kind(actions, "dividend")), of_kind(actions, "split")
    splits = splits.drop(spin_off_as_split(stock, found).index)
    text = f"{count(paid, 'dividend')}, {count(len(splits), 'split')}"
    if stock.dividends is None:
        return [None, f"{text}, not checked"]
    ratios = {day.date(): round(ratio, 4) for day, ratio in splits.items()}
    if paid == stock.dividends and ratios == stock.splits:
        return [True, text]
    return [False, f"{text}. Known: {count(stock.dividends, 'dividend')}, {count(len(stock.splits), 'split')}"]


def left_the_market(stock: Stock, found: Download) -> list:
    if not stock.left:
        return [None, "still listed"]
    last = found.prices.index[-1]
    complete = last == pd.Timestamp(stock.last)
    return [bool(complete), f"{'until its last day,' if complete else 'only until'} {last:%Y-%m-%d}"]


def other_changes(stock: Stock, found: Download, listed: set[str]) -> list:
    if not stock.event:
        return [None, "nothing happened"]
    if stock.event in listed or (stock.event == "spin-off" and len(of_kind(found.actions, "spin_off"))):
        return [True, f"{stock.event} listed"]
    if len(as_split := spin_off_as_split(stock, found)):
        return [False, f"spin-off listed as a split of {as_split.iloc[0]:g}"]
    return [False, f"{stock.event} not mentioned"]


def check(stock: Stock, found: Download | None, split_adjusted: bool, listed: set[str]) -> list[list]:
    """The answers to questions 1 to 6. The seventh is the same for every stock of a source."""
    if found is None:
        return [[False, "no"], [None, "no data"], [None, "no data"], [None, "no data"],
                [False, "no"] if stock.left else [None, "still listed"],
                [False, "no"] if stock.event else [None, "nothing happened"]]
    return [since_2016(found), missing_days(stock, found), adjusted_prices(stock, found, split_adjusted),
            dividends_and_splits(stock, found), left_the_market(stock, found), other_changes(stock, found, listed)]


def compare(one: Download, other: Download, split_adjusted: tuple[bool, bool]) -> dict:
    """How far the other source is from the first one, on the days that both have."""
    result = {}
    for column in ("close", "open"):
        ratio = as_traded(other, split_adjusted[1], column) / as_traded(one, split_adjusted[0], column)
        apart = (ratio - 1).abs().dropna()
        result[column] = {"days": len(apart), "apart": int((apart > MAX_ERROR).sum()), "worst": float(apart.max())}
    return result


# ---------------------------------------------------------------- reporting


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(f"| {' | '.join(row)} |" for row in [header, ["---"] * len(header), *rows])


def report(answers: dict, apart: dict) -> str:
    """The whole page from the logged numbers alone.

    answers: source -> symbol -> six answers, or None if the source was not tested.
    apart: symbol -> how far the two sources are apart, for the stocks that both have.
    """
    names = {s.symbol: s.name for s in STOCKS}

    def total(source: str, question: int) -> str:
        if not answers[source]:
            return "not tested"
        if question == 6:
            return TERMS[source]
        marks = [row[question][0] for row in answers[source].values()]
        return f"{marks.count(True)} of {len(marks) - marks.count(None)}"

    def days_apart(found: dict) -> str:
        return f"{count(found['apart'], 'day')}, {found['worst']:.2%}"

    svb = [f"{source}: {rows['SIVB'][4][1] if rows else 'not tested yet, because its key is missing'}."
           for source, rows in answers.items()]
    # one stock after the other, with every tested source below it. An answer that is not good stands out in bold
    details = [[names[symbol], source, *(f"**{text}**" if good is False else text for good, text in rows[symbol])]
               for symbol in names for source, rows in answers.items() if rows]
    return "\n\n".join([
        "# Is free data good enough?",
        f"The small test of step 1.2 in the [plan](../docs/overhaul_plan.md), on {len(STOCKS) - 2} companies and SPY, "
        f"with daily data from {FIRST} to {LAST_OPEN_DATE}. Meta is in it twice, because it was FB until June 2022.",
        "## Short answer",
        table(["Question", *answers], [[f"{i + 1}. {q}", *(total(source, i) for source in answers)]
                                       for i, q in enumerate(QUESTIONS)]),
        "The numbers count good answers, out of the stocks to which a question applies.",
        f"**SVB Financial decides.** Gate 1 cannot pass without its prices. {' '.join(svb)}",
        "## Every stock",
        table(["Stock", "Source", *COLUMNS], details),
        *([f"## Do {' and '.join(answers)} agree?",
           f"Days on which their prices are more than {MAX_ERROR:.1%} apart, and the largest difference.",
           table(["Stock", "Days compared", "Closing price", "Opening price"], [
               [names[symbol], f"{found['close']['days']:,}", days_apart(found["close"]), days_apart(found["open"])]
               for symbol, found in apart.items()])] if apart else []),
        "## How it was checked",
        "- **Missing days:** against the holidays of the New York Stock Exchange, not against another price source.\n"
        "- **Adjusted prices:** every daily return has to follow from the closing prices, splits and dividends, within "
        f"{MAX_ERROR:.1%}. One closing price has to match a published one. Berkshire publishes the value and number of "
        "its shares every quarter, and so the price.\n"
        "- **Dividends:** companies that pay every quarter have 40 from 2016 to 2025.\n"
        "- **Storing and use:** the terms are described in [data sources](../docs/data_sources.md).",
        table(["Stock", "Known", "Published by"], [[s.name, s.known, s.published] for s in STOCKS]),
        "Repeat it with `python scripts/feasibility.py`.",
    ])


def ask_all(name: str) -> tuple[bool, list] | None:
    """Everything one source has: is it adjusted for splits, and a download and events per stock. None without a key."""
    def one(stock: Stock) -> tuple[Download | None, set[str]]:
        source = open_provider(name)                 # a connection of its own, because several may run at once
        return ask(source, stock), ask_events(source, stock)

    try:
        split_adjusted = open_provider(name).split_adjusted
    except MissingKey as error:
        print(f"{name}: {error}")
        return None
    with ThreadPoolExecutor(AT_ONCE[name]) as pool:
        return split_adjusted, list(pool.map(one, STOCKS))


def measure() -> tuple[dict, dict, dict[str, pd.DataFrame]]:
    """The answers of every source, how far the sources are apart, and everything that was downloaded."""
    with ThreadPoolExecutor(len(SOURCES)) as pool:
        asked = dict(zip(SOURCES, pool.map(ask_all, SOURCES), strict=True))
    answers, tables = dict.fromkeys(SOURCES), {"prices": [], "actions": []}
    for name, (split_adjusted, results) in ((name, a) for name, a in asked.items() if a):
        answers[name] = {}
        for stock, (found, listed) in zip(STOCKS, results, strict=True):
            answers[name][stock.symbol] = check(stock, found, split_adjusted, listed)
            print(f"{name}, {stock.symbol}: {'; '.join(text for _, text in answers[name][stock.symbol])}")
            for part in tables if found else ():
                tables[part].append(getattr(found, part).assign(source=name, symbol=stock.symbol))
    apart = {}
    if all(asked.values()):
        (one_adjusted, one), (other_adjusted, other) = asked.values()
        apart = {stock.symbol: compare(a, b, (one_adjusted, other_adjusted))
                 for stock, (a, _), (b, _) in zip(STOCKS, one, other, strict=True) if a and b}
    return answers, apart, {part: pd.concat(frames) for part, frames in tables.items() if frames}


def main(args: list[str]):
    if "--log" not in args:
        answers, apart, _ = measure()
        print("\n" + report(answers, apart))
        return
    with new_run("check", model="feasibility", dataset=f"sample-{datetime.now(UTC):%Y%m%d}", universe="sample",
                 first=FIRST, last=LAST_OPEN_DATE, settings=SETTINGS,
                 note="The proposal's seven questions about free data, for a few stocks and every source") as run:
        answers, apart, tables = measure()
        run.metrics(**{source: "tested" if rows else "not tested" for source, rows in answers.items()}, answers=answers,
                    apart=apart)
        for name, content in tables.items():
            run.save_table(name, content)
        path = run.write_report("feasibility.md", report(answers, apart))
    print(f"logged as run {run.name}, see {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
