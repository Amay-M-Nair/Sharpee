"""What every data source has to do, so that one can replace another without a change anywhere else.

    download = open_provider("yfinance").fetch("AAPL", date(2016, 1, 4), date(2025, 12, 31))
    download.prices      # one row per trading day
    download.actions     # dividends, splits and spin-offs

fetch() refuses closed days before anything is sent, and checks the answer before anyone uses it.

There are two ways to fail, and they must never be mixed up. NoData means that the source has nothing, which counts as a
missing company at Gate 1. ProviderError means that the request failed, which says nothing about what the source has.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date

import pandas as pd

from ..config import require_open

PRICES = ["open", "high", "low", "close", "volume", "adj_close"]
ACTIONS = ["kind", "value"]
KINDS = {"dividend", "split", "spin_off"}
DAY = "datetime64[us]"               # one kind of date for every source, so that their tables can be joined
CLIENT = "research-client/1.0"      # how we introduce ourselves: as a program, and without naming the project


class NoData(LookupError):
    """The source answered, and it has nothing for this symbol on these days."""


class ProviderError(RuntimeError):
    """The request failed, or the answer cannot be used."""


class MissingKey(ProviderError):
    """The source needs a key that is not in .env yet."""


@dataclass(frozen=True)
class Download:
    """What one source says about one symbol. Both tables are indexed by day, without a time zone.

    prices: a missing price is NaN, and a missing day has no row. adj_close is adjusted by the source, for splits and
    dividends.
    actions: listed on the first day without the right to them. A dividend is in dollars per share, a split in new
    shares per old share, and a spin-off in shares of the new company per share.
    """

    prices: pd.DataFrame
    actions: pd.DataFrame


class Provider(ABC):
    """One data source. A new one only has to say its name, its adjustment, and how to _request."""

    name: str
    split_adjusted: bool      # are prices, volume and dividends already adjusted for later splits, or as traded?

    def fetch(self, symbol: str, first: date, last: date) -> Download:
        """Daily data from first to last, both included.

        symbol: the company's ticker on the last day, with share classes written like BRK.B. The same ticker can belong
        to another company at another time, so 1.3 decides which one is meant.
        """
        if first > last:
            raise ValueError(f"{symbol}: the first day, {first}, is after the last, {last}")
        require_open(last)
        download = self._request(symbol, first, last)
        if found := problems(download, first, last):
            raise ProviderError(f"{self.name}, {symbol}: {'; '.join(found)}")
        return download

    @abstractmethod
    def _request(self, symbol: str, first: date, last: date) -> Download:
        """Ask the source. Raise NoData if it has nothing, and ProviderError for everything that goes wrong."""


def problems(download: Download, first: date, last: date) -> list[str]:
    """Where an answer breaks the agreement above. Whether the prices make sense is checked later, in 2.2."""
    prices, actions, found = download.prices, download.actions, []
    for name, table, columns in (("prices", prices, PRICES), ("actions", actions, ACTIONS)):
        days = table.index
        if list(table.columns) != columns:
            found.append(f"the {name} have the columns {', '.join(map(str, table.columns))}")
        if days.dtype != DAY or (days != days.normalize()).any():
            found.append(f"the {name} are not listed by day")
        elif not days.is_monotonic_increasing:
            found.append(f"the {name} are not in order")
        elif len(days) and (days[0] < pd.Timestamp(first) or days[-1] > pd.Timestamp(last)):
            found.append(f"the {name} run from {days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}, outside the days asked for")
    if found:
        return found
    if prices.empty:
        found.append("there are no prices, which should have been reported as NoData")
    if prices.index.has_duplicates:
        found.append("a day appears twice")
    if not (prices.dtypes == "float64").all():
        found.append("a price is not a number")
    if unknown := set(actions["kind"]) - KINDS:
        found.append(f"unknown kind of action: {', '.join(sorted(map(str, unknown)))}")
    if not (actions["value"] > 0).all():
        found.append("an action has no positive value")
    return found


def by_day(times) -> pd.DatetimeIndex:
    """The trading days in New York that these times belong to."""
    days = pd.DatetimeIndex(times).tz_convert("America/New_York").tz_localize(None).normalize()
    return pd.DatetimeIndex(days.to_numpy().astype(DAY), name="date")


def list_actions(**kinds: pd.Series) -> pd.DataFrame:
    """One table from one series per kind. Zeros mean that nothing happened that day."""
    parts = [pd.DataFrame({"kind": kind, "value": s[s != 0].astype(float)}) for kind, s in kinds.items()]
    table = pd.concat(parts).sort_index(kind="stable")
    return table.set_axis(pd.DatetimeIndex(table.index.to_numpy().astype(DAY), name="date"))
