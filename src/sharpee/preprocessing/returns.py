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
    return _by_day(prices, actions, "close", 0)


def trade_returns(prices: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """By day and company: what a trade decided after that day's close earns (specification, Timing)."""
    return _by_day(prices, actions, "open", -1).shift(-1)           # from the day of the fill to that of the signal


def _by_day(prices: pd.DataFrame, actions: pd.DataFrame, column: str, shift: int) -> pd.DataFrame:
    """Each company's returns, on the day on which they end (shift 0) or begin (-1)."""
    days, actions = sessions(prices["date"].min(), prices["date"].max()), actions.set_index("date")
    listed = dict(iter(actions.groupby("security")))
    found = {security: total_returns(own[column], listed.get(security, actions[:0])).shift(shift)
             for security, own in prices.set_index("date").groupby("security")}
    return pd.concat(found, axis=1, sort=False, names=["security"]).reindex(days).copy()      # one block, much faster
