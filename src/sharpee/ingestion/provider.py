"""What every data source has to do, so that one can replace another.

NoData means that the source has nothing, ProviderError that the request failed. They must never be mixed up.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date

import pandas as pd

from ..config import require_open

DAILY = ["open", "high", "low", "close", "volume", "adj_close"]
AUCTIONS = ["auction_open", "auction_open_size", "auction_close", "auction_close_size"]      # only Alpaca has them
PRICES = [*DAILY, *AUCTIONS]
ACTIONS = ["kind", "value"]
KINDS = {"dividend", "split", "spin_off"}
DAY = "datetime64[us]"               # the same for every source
CLIENT = "research-client/1.0"      # we say that we are a program


class NoData(LookupError):
    """The source answered, and has nothing for this symbol on these days."""


class ProviderError(RuntimeError):
    """The request failed, or the answer cannot be used."""


class MissingKey(ProviderError):
    """The source needs a key that is not in .env yet."""


@dataclass(frozen=True)
class Download:
    """prices: one row per day. A missing price is NaN, and a missing day has no row.
    actions: on the first day without the right to them. A dividend is in dollars, a split in new shares per old share,
    and a spin-off in shares of the new company per share.
    """

    prices: pd.DataFrame
    actions: pd.DataFrame


class BrokenAnswer(ProviderError):
    """The answer breaks the form. It comes along, so that it can be put aside."""

    def __init__(self, message: str, download: Download):
        super().__init__(message)
        self.download = download


class Provider(ABC):
    name: str
    adjustment: str           # what the source has done to its prices
    old_tickers: bool         # does it know the tickers of the time, or only today's?
    first_day: date           # of its prices
    at_once: int              # requests

    def fetch(self, symbol: str, first: date, last: date, as_of: date | None = None) -> Download:
        """Both days are included. symbol: the ticker on the day as_of, or else on the last day, written like BRK.B."""
        if first > last:
            raise ValueError(f"{symbol}: the first day, {first}, is after the last, {last}")
        require_open(last)
        download = self._request(symbol, first, last, as_of or last)
        if found := problems(download, first, last):
            raise BrokenAnswer(f"{self.name}, {symbol}: {'; '.join(found)}", download)
        return download

    @abstractmethod
    def _request(self, symbol: str, first: date, last: date, as_of: date) -> Download:
        """Raise NoData if the source has nothing, and ProviderError if anything goes wrong."""


def problems(download: Download, first: date, last: date) -> list[str]:
    """Where an answer breaks this form. Whether its prices make sense is another question."""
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
    """One table from one series per kind. Zeros mean that nothing happened."""
    parts = [pd.DataFrame({"kind": kind, "value": s[s != 0].astype(float)}) for kind, s in kinds.items()]
    table = pd.concat(parts).sort_index(kind="stable")
    return table.set_axis(pd.DatetimeIndex(table.index.to_numpy().astype(DAY), name="date"))
