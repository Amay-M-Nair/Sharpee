from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..validation.calendar import sessions


def given(actions: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """New shares and dollars for each old share, by day. A day without a price passes them on to the next one."""
    split, cash = np.ones(len(days)), np.zeros(len(days))
    events = actions[(actions["kind"] != "final") & (actions.index <= days.max())]
    events = events.sort_values(["date", "kind"])           # splits last, as the cash of a day is for the old shares
    for place, kind, value in zip(days.searchsorted(events.index), events["kind"], events["value"], strict=True):
        if kind == "split":
            split[place] *= value
        else:
            cash[place] += value * split[place]
    return pd.DataFrame({"split": split, "cash": cash}, days)


def moves(prices: pd.Series, got: pd.DataFrame) -> pd.Series:
    return (prices * got["split"] + got["cash"]) / prices.shift() - 1


def total_returns(prices: pd.Series, actions: pd.DataFrame) -> pd.Series:
    """One company's returns from each price to the next, and at the end to what its shares brought when it left."""
    prices = pd.concat([prices.dropna(), actions[actions["kind"] == "final"]["value"]])
    return moves(prices, given(actions, prices.index))


def signal_returns(prices: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """By day and company: the return up to that day's close."""
    return _by_day(prices, actions, lambda own, events: total_returns(own["close"], events))


def trade_returns(prices: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """By day and company: what a trade decided after that day's close earns (specification, Timing)."""
    # The first shift is to the day of the fill, and the second one from there to the day of the signal
    return _by_day(prices, actions, lambda own, events: total_returns(own["open"], events).shift(-1)).shift(-1)


class Openings(NamedTuple):
    """The opening auctions, by day and company."""

    price: pd.DataFrame
    move: pd.DataFrame                     # the total return since the last one
    cash: pd.DataFrame                     # the part of it that was paid out, such as a dividend


def openings(prices: pd.DataFrame, actions: pd.DataFrame) -> Openings:
    def cash(own: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
        price = own["open"].dropna()
        return given(events, price.index)["cash"] / price.shift()
    return Openings(*(_by_day(prices, actions, table) for table in (
        lambda own, _: own["open"], lambda own, events: total_returns(own["open"], events), cash)))


def night_returns(prices: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """By day and company: the part of the return up to that day's close that is over at its open."""
    def night(own: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
        close = own["close"].dropna()
        got = given(events, close.index)
        return (own["open"].reindex(close.index) * got["split"] + got["cash"]) / close.shift() - 1
    return _by_day(prices, actions, night)


def _by_day(prices: pd.DataFrame, actions: pd.DataFrame, returns: Callable) -> pd.DataFrame:
    """returns: of one company, from its prices and its corporate actions."""
    days, actions = sessions(prices["date"].min(), prices["date"].max()), actions.set_index("date")
    listed = dict(iter(actions.groupby("security")))
    found = {security: returns(own, listed.get(security, actions[:0]))
             for security, own in prices.set_index("date").groupby("security")}
    return pd.concat(found, axis=1, sort=False, names=["security"]).reindex(days).copy()      # one block, much faster
