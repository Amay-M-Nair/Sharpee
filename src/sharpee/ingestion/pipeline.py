"""From a source to the disk, company by company, whatever their tickers were."""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from ..config import DATA, require_open
from ..registry import file_checksum
from ..validation.calendar import sessions
from . import open_provider
from .provider import DAY as DAYS
from .provider import PRICES, BrokenAnswer, Download, NoData, Provider
from .securities import DAY, TABLE, Period, periods, traded
from .snapshots import Snapshot, save
from .tables import ACTIONS, problems, rows
from .tables import PRICES as STORED


@dataclass(frozen=True)
class Answer:
    """What a source has about one company. download: None if it has nothing. broken: where it breaks the agreement."""

    asked: list[Period]
    download: Download | None = None
    broken: list[str] = field(default_factory=list)


def ask(provider: Provider, securities: Iterable[str], first: date, last: date) -> dict[str, Answer]:
    securities = sorted(set(securities))
    with ThreadPoolExecutor(provider.at_once) as pool:
        answers = pool.map(lambda security: _ask_company(provider, security, first, last), securities)
        return dict(zip(securities, answers, strict=True))


def _ask_company(provider: Provider, security: str, first: date, last: date) -> Answer:
    asked = periods(security, max(first, provider.first_day), last, provider.old_tickers)
    parts, broken = [], []
    for period in asked:
        try:
            parts.append(_ask_period(provider, period))
        except NoData:
            pass
        except BrokenAnswer as error:
            parts.append(error.download)
            broken.append(str(error))
    if not parts:
        return Answer(asked)
    return Answer(asked, Download(pd.concat([p.prices for p in parts]), pd.concat([p.actions for p in parts])), broken)


def _ask_period(provider: Provider, period: Period) -> Download:
    """Alpaca loses days when a company's shares get a new number. Asked as of another day, it still has them."""
    ticker, first, last, since, as_of = period
    found = provider.fetch(ticker, first, last, as_of)
    while True:
        before = (found.prices.index[0] - DAY).date()
        if sessions(max(first, since), before).empty:
            break
        try:
            earlier = provider.fetch(ticker, first, last, before)
        except NoData:
            break
        if earlier.prices.index[0].date() > before:
            break
        found = Download(earlier.prices.combine_first(found.prices)[PRICES], earlier.actions)
    after = (found.prices.index[-1] + DAY).date()
    if as_of < last and len(sessions(after, last)):
        try:
            later = provider.fetch(ticker, after, last)
            found = Download(pd.concat([found.prices, later.prices]), found.actions)
        except NoData:
            pass
    return found


def download(source: str, securities: Iterable[str], first: date, last: date, folder: Path = DATA) -> Snapshot:
    """Ask for these companies and save what the source has. Those that break the form are kept out, and put aside."""
    require_open(last)
    provider = open_provider(source)
    answers, good, broken = ask(provider, securities, first, last), {}, {}
    for security, answer in answers.items():
        if not answer.download:
            continue
        if wrong := answer.broken or problems(*rows(security, source, answer.download)):
            broken[security] = answer.download, wrong
        else:
            good[security] = rows(security, source, answer.download)
    prices, actions = (
        pd.concat([pd.DataFrame(columns=list(form)).astype(form), *(tables[i] for tables in good.values())],
                  ignore_index=True) for i, form in enumerate((STORED, ACTIONS)))
    days = ["first_day", "last_day", "first_trade", "last_trade"]
    tickers = pd.DataFrame([(s, p.ticker, p.first, p.last, *traded(s, first, last))
                            for s, a in answers.items() for p in a.asked], columns=["security", "ticker", *days])
    about = {"first": first, "last": last, "adjustment": provider.adjustment,
             "symbol_map": {TABLE.name: file_checksum(TABLE)}, "companies": list(good),
             "no_data": [s for s, a in answers.items() if not a.download]}
    return save(source, {"prices": prices, "actions": actions, "tickers": tickers.astype(dict.fromkeys(days, DAYS))},
                broken, about, folder)
