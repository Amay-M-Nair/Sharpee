"""An invented company, as each source would describe it."""

from datetime import date

import numpy as np
import pandas as pd

from sharpee.ingestion import Download
from sharpee.ingestion.provider import AUCTIONS, PRICES
from sharpee.ingestion.snapshots import save
from sharpee.ingestion.tables import rows
from sharpee.validation.calendar import sessions

DAYS = sessions(date(2021, 3, 1), date(2021, 5, 28))
PAID, SPLIT, CHANGE = DAYS[10], DAYS[30], DAYS[45]    # a dividend, 2 for 1, and a new ticker


def listed(*entries) -> pd.DataFrame:
    """Corporate actions from (day, kind, value)."""
    return pd.DataFrame({"kind": [kind for _, kind, _ in entries], "value": [float(value) for *_, value in entries]},
                        pd.DatetimeIndex([day for day, *_ in entries], name="date").as_unit("us"))


def answer(days=DAYS) -> Download:
    """A quiet company. The first trade of the day is always 1% off the opening auction."""
    random = np.random.default_rng(3)
    close = pd.Series(50 * np.cumprod(1 + random.normal(0, 0.01, len(days))), days).round(2)
    close[days >= SPLIT] = (close[days >= SPLIT] / 2).round(2)
    start = (close * (1 + random.normal(0, 0.003, len(days)))).round(2)
    before = close[days < PAID].iloc[-1]
    adjusted = close / np.where(days < SPLIT, 2, 1) * np.where(days < PAID, 1 - 0.3 / before, 1)
    prices = pd.DataFrame({
        "open": start * 1.01, "high": close * 1.02, "low": close * 0.98, "close": close,
        "volume": 1e6 * random.uniform(0.7, 1.4, len(days)), "adj_close": adjusted, "auction_open": start,
        "auction_open_size": 20_000.0, "auction_close": close, "auction_close_size": 200_000.0}, days)
    return Download(prices[PRICES], listed((PAID, "dividend", 0.3), (SPLIT, "split", 2)))


def adjusted(later: float = 1.0) -> Download:
    """The same company from Yahoo, which divides the past by later splits."""
    good, factor = answer(), np.where(DAYS < SPLIT, 2, 1) * later
    prices = good.prices.assign(**{column: good.prices[column] / factor for column in ("open", "high", "low", "close")},
                                volume=good.prices["volume"] * factor)
    prices[AUCTIONS] = np.nan
    return Download(prices, good.actions.assign(value=[0.3 / 2 / later, 2]))


def snapshots(folder, **answers) -> tuple:
    """Two saved downloads, from the answers of each source by company. None means that it has nothing."""
    found = []
    days = pd.DatetimeIndex(sorted({day for companies in answers.values() for download in companies.values() if download
                                    for day in download.prices.index}))
    for source, companies in answers.items():
        prices, actions = (pd.concat(tables, ignore_index=True) for tables in zip(
            *(rows(security, source, download) for security, download in companies.items() if download), strict=True))
        tickers = pd.DataFrame({"security": list(companies), "ticker": "PRIVATE", "first_day": days[0],
                                "last_day": days[-1], "first_trade": days[0], "last_trade": days[-1]})
        about = {"first": days[0].date(), "last": days[-1].date(),
                 "companies": [security for security, download in companies.items() if download],
                 "no_data": [security for security, download in companies.items() if not download]}
        found.append(save(source, {"prices": prices, "actions": actions, "tickers": tickers}, {}, about, folder))
    return tuple(found)
