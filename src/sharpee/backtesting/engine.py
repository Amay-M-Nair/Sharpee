"""A book through time, traded at the opening auctions (specification, How a book is traded)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


class EngineError(RuntimeError):
    """Nobody could have traded like this."""


@dataclass(frozen=True)
class Backtest:
    """A row for each signal day. All sizes are shares of the money in the book at the opening of the fill."""

    held: pd.DataFrame                     # after the opening, by company
    trades: pd.DataFrame                   # bought at the opening, or sold if below zero
    earned: pd.Series                      # until the next opening, before costs
    fills: pd.DatetimeIndex                # the days of these openings

    def log(self, opens: pd.DataFrame) -> pd.DataFrame:
        """Every trade. It is decided after the close of the signal day, and filled at the opening of the fill day."""
        traded = self.trades.to_numpy()
        row, company = np.nonzero(np.abs(traded) > 1e-9)                    # less is only rounding
        prices = opens.loc[self.fills, self.trades.columns].to_numpy()
        return pd.DataFrame({"signal": self.trades.index[row], "fill": self.fills[row], "price": prices[row, company],
                             "security": self.trades.columns[company], "traded": traded[row, company]})


def backtest(weights: pd.DataFrame, opens: pd.DataFrame, moves: pd.DataFrame, delay: int = 0) -> Backtest:
    """weights: by the day after whose close they are decided, and company. opens, moves: from preprocessing.returns.

    delay: extra days until the fill. The last signals are left out if their result is not known yet.
    """
    days, columns = opens.index, weights.columns
    signals = days.get_indexer(weights.index)
    if (signals < 0).any() or (np.diff(signals) != 1).any():
        raise EngineError("a trading day is missing among the signals")
    fills = signals + 1 + delay
    fills = fills[fills < len(days) - 1]
    if (early := fills <= signals[:len(fills)]).any():
        day = weights.index[early.argmax()]
        raise EngineError(f"a trade decided after the close of {day:%Y-%m-%d} cannot be filled at an opening before it")
    targets = weights.fillna(0).to_numpy()
    prices, moves = (table.reindex(days)[columns].to_numpy() for table in (opens, moves))
    paid = np.isnan(prices) & ~np.isnan(moves)               # the company has left, and its shares turn into cash
    held, trades = np.zeros((2, len(fills), len(columns)))
    earned, before = np.zeros(len(fills)), np.zeros(len(columns))
    for row, day in enumerate(fills):
        held[row] = np.where(np.isnan(prices[day]), before, targets[row])
        trades[row] = held[row] - before
        gains = held[row] * np.nan_to_num(moves[day + 1])
        earned[row] = gains.sum()
        before = np.where(paid[day + 1], 0, held[row] + gains) / (1 + earned[row])
    index = weights.index[:len(fills)]
    held, trades = (pd.DataFrame(table, index, columns) for table in (held, trades))
    return Backtest(held, trades, pd.Series(earned, index), days[fills])
