"""From a source to the disk, company by company, whatever their tickers were."""

import pickle
import shutil
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from ..config import DATA, require_open
from ..registry import checksum, file_checksum
from ..validation.calendar import sessions
from . import open_provider
from .provider import DAY as DAYS
from .provider import PRICES, BrokenAnswer, Download, NoData, Provider, ProviderError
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


def ask(provider: Provider, securities: Iterable[str], first: date, last: date,
        keep: Path | None = None) -> dict[str, Answer]:
    """keep: a folder for the answers so far. What is in it is not asked for again."""
    securities = sorted(set(securities))

    def one(security: str) -> Answer:
        path = keep / f"{security}.pickle" if keep else None
        if path and path.exists():
            return pickle.loads(path.read_bytes())
        answer = _ask_company(provider, security, first, last)
        if path:
            aside = path.with_suffix(".new")
            aside.write_bytes(pickle.dumps(answer))
            aside.replace(path)                                                 # never half an answer
        return answer

    with ThreadPoolExecutor(provider.at_once) as pool:
        jobs = [pool.submit(one, security) for security in securities]
        try:
            return dict(zip(securities, (job.result() for job in jobs), strict=True))
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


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
    """Ask for these companies and save what the source has. Those that break the form are kept out, and put aside.

    If it stops, for example without a connection, the same question goes on where it stopped.
    """
    require_open(last)
    provider, good, broken = open_provider(source), {}, {}
    question = {"companies": sorted(set(securities)), "days": [first.isoformat(), last.isoformat()],
                "code": {path.name: file_checksum(path) for path in (TABLE, *Path(__file__).parent.glob("*.py"))}}
    keep = folder / "raw" / source / f".unfinished-{checksum(question)[:8]}"
    keep.mkdir(parents=True, exist_ok=True)
    try:
        answers = ask(provider, securities, first, last, keep)
    except ProviderError as error:
        raise ProviderError(f"{error}\nThe same command goes on where this one stopped") from error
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
    found = save(source, {"prices": prices, "actions": actions, "tickers": tickers.astype(dict.fromkeys(days, DAYS))},
                 broken, about, folder)
    shutil.rmtree(keep)
    return found
