"""The classical rule: bet on the return of a residual price to its mean (specification, The trading rule)."""

import numpy as np
import pandas as pd

from ..config import Settings
from ..features.ou_fit import s_score


def signals(left: pd.DataFrame, chosen: pd.DataFrame, settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What the strategy hands over, from the first decision on: the positions that it wants, and how strong the signals
    behind them are."""
    score = s_score(left, settings).loc[pd.Timestamp(settings.data.first_decision_date):]
    return positions(score, chosen, settings), score.abs()


def positions(score: pd.DataFrame, chosen: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """By day and company, as decided after that day's close: 1 for long, -1 for short, 0 for none."""
    rule, held, found = settings.strategies.ou, np.zeros(score.shape[1]), []
    for today in score.where(chosen).to_numpy():
        stays_long, stays_short = (held > 0) & (today <= rule.exit_long), (held < 0) & (today >= rule.exit_short)
        held = np.select([today < -rule.entry, today > rule.entry, stays_long, stays_short], [1, -1, 1, -1], 0)
        found.append(held)
    return pd.DataFrame(found, score.index, score.columns)
