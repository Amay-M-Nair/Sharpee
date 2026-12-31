from typing import NamedTuple

import pandas as pd

from ..config import Settings
from ..features.pca_residuals import Factors, monthly_factors, residuals
from ..preprocessing.returns import Openings, openings, signal_returns
from ..preprocessing.universe import choose, tradable
from ..registry import POINT_IN_TIME


class Prepared(NamedTuple):
    chosen: pd.DataFrame                   # the stocks of each month, by day and company
    stocks: pd.DataFrame                   # those of them that can be held on that day
    factors: dict[pd.Period, Factors]
    left: pd.DataFrame                     # the residuals
    openings: Openings


def prepare(prices: pd.DataFrame, actions: pd.DataFrame, settings: Settings) -> Prepared:
    """What strategies, books and the engine need. It is the same for every strategy (Rule 3)."""
    chosen = choose(prices, POINT_IN_TIME, settings, before=settings.strategies.ou.window)
    returns = signal_returns(prices, actions)
    factors = monthly_factors(returns, chosen, settings)
    return Prepared(chosen, tradable(chosen, prices, settings), factors, residuals(returns, factors),
                    openings(prices, actions))
