"""A book through time, traded at the opening auctions (specification, How a book is traded)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import CostLevels
from ..preprocessing.returns import Openings
from .costs import KINDS, paid


class EngineError(RuntimeError):
    """Nobody could have traded like this."""


@dataclass(frozen=True)
class Backtest:
    """A row for each signal day. All numbers are shares of the money in the book at the opening of the fill."""

    held: pd.DataFrame                     # after the opening, by company
    trades: pd.DataFrame                   # bought at the opening, or sold if below zero
    earned: pd.Series                      # until the next opening, before costs
    costs: pd.DataFrame                    # each kind of them, for the same time
    fills: pd.DatetimeIndex                # the days of these openings
    prices: pd.DataFrame                   # of these openings

    @property
    def net(self) -> pd.Series:
        return self.earned - self.costs.sum(axis=1)

    def log(self) -> pd.DataFrame:
        """Every trade. It is decided after the close of the signal day, and filled at the opening of the fill day."""
        traded = self.trades.to_numpy()
        row, company = np.nonzero(np.abs(traded) > 1e-9)                    # less is only rounding
        return pd.DataFrame({
            "signal": self.trades.index[row], "fill": self.fills[row], "security": self.trades.columns[company],
            "price": self.prices.to_numpy()[row, company], "traded": traded[row, company]})


def backtest(weights: pd.DataFrame, openings: Openings, level: CostLevels) -> Backtest:
    """weights: by the day after whose close they are decided, and company.

    The last signals are left out if their result is not known yet.
    """
    days, columns = openings.price.index, weights.columns
    signals = days.get_indexer(weights.index)
    if (signals < 0).any() or (np.diff(signals) != 1).any():
        raise EngineError("a trading day is missing among the signals")
    fills = signals + 1 + level.delay_days
    fills = fills[fills < len(days) - 1]
    if (early := fills <= signals[:len(fills)]).any():
        day = weights.index[early.argmax()]
        raise EngineError(f"a trade decided after the close of {day:%Y-%m-%d} cannot be filled at an opening before it")
    targets = weights.fillna(0).to_numpy()
    price, move, cash = (table[columns].to_numpy() for table in openings)
    left = np.isnan(price) & ~np.isnan(move)                 # the company has left, and its shares turn into cash
    move, cash = np.nan_to_num(move), np.nan_to_num(cash)
    held, trades = np.zeros((2, len(fills), len(columns)))
    earned, costs, before = np.zeros(len(fills)), np.zeros((len(fills), len(KINDS))), np.zeros(len(columns))
    for row, day in enumerate(fills):
        held[row] = np.where(np.isnan(price[day]), before, targets[row])
        trades[row] = held[row] - before
        costs[row] = paid(trades[row], held[row], level)
        earned[row] = held[row] @ move[day + 1]
        before = np.where(left[day + 1], 0, held[row] * (1 + move[day + 1] - cash[day + 1]))
        before /= 1 + earned[row] - costs[row].sum()
    index = weights.index[:len(fills)]
    held, trades, prices = (pd.DataFrame(table, index, columns) for table in (held, trades, price[fills]))
    return Backtest(held, trades, pd.Series(earned, index), pd.DataFrame(costs, index, KINDS), days[fills], prices)
