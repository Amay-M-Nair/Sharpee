from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from sharpee.config import load_settings
from sharpee.features.ou_fit import s_score
from sharpee.strategies.ou import positions, signals
from sharpee.validation.calendar import sessions

REAL = load_settings()
DAYS = sessions(date(2020, 6, 1), date(2021, 6, 30))


def test_a_path_worked_by_hand():
    path = [(-1.2, 0), (-1.25, 0), (-1.3, 1),                          # only below -1.25 is it cheap enough to buy
            (-2, 1), (-0.6, 1), (-0.5, 1), (-0.4, 0),                  # kept on the way back, until it is above -0.50
            (-1, 0), (1.3, -1), (0.75, -1), (0.7, 0),                  # the same for a short, until it is below 0.75
            (1.4, -1), (np.nan, 0), (1, 0),                            # closed without a score, and 1 opens nothing
            (-1.5, 1), (1.5, -1), (-0.6, 0)]                           # from long to short in one step
    score = pd.DataFrame({"A": [value for value, _ in path]}, DAYS[:len(path)])
    held = positions(score, pd.DataFrame(True, score.index, score.columns), REAL)
    assert held["A"].tolist() == [position for _, position in path]


def test_only_the_stocks_of_a_day_have_a_position():
    score = pd.DataFrame(-1.0, DAYS[:6], ["STAYS", "LEAVES", "JOINS", "SPY"])
    score.iloc[:2] = -2                                                # cheap enough on the first two days only
    chosen = pd.DataFrame({"STAYS": [True, True, True, True, True], "LEAVES": [True, True, False, False, True],
                           "JOINS": [False, True, True, True, True]}, DAYS[1:6])                # nothing about day 0
    held = positions(score, chosen, REAL)
    assert held["STAYS"].tolist() == [0, 1, 1, 1, 1, 1] and held["LEAVES"].tolist() == [0, 1, 1, 0, 0, 0]
    assert (held[["JOINS", "SPY"]] == 0).all(axis=None)


@pytest.mark.parametrize("cut", ["2020-09-15", "2020-12-31", "2021-05-03"])
def test_changing_every_later_residual_changes_no_position_until_then(cut):
    random, later = np.random.default_rng(0), DAYS > cut
    left = pd.DataFrame(random.normal(size=(len(DAYS), 40)), DAYS)
    changed = left.copy()
    changed.loc[later] = random.normal(size=(later.sum(), 40))
    chosen = pd.DataFrame(random.random(left.shape) < 0.98, DAYS)
    held, again = (positions(s_score(table, REAL), chosen, REAL) for table in (left, changed))
    assert held[~later].equals(again[~later]) and held[~later].any(axis=None)
    assert not held[later].equals(again[later])


def test_the_strategy_decides_nothing_before_the_first_decision():
    first = pd.Timestamp(2021, 2, 1)
    settings = replace(REAL, data=replace(REAL.data, first_decision_date=first.date()))
    left = pd.DataFrame(np.random.default_rng(0).normal(size=(len(DAYS), 40)), DAYS)
    everywhere = pd.DataFrame(True, DAYS, left.columns)
    wanted, strength = signals(left, everywhere, settings)
    assert wanted.index.equals(DAYS[DAYS >= first]) and strength.equals(s_score(left, REAL).abs().loc[first:])
    # A score between the levels opens nothing, even if an earlier one would have
    before = positions(s_score(left, REAL), everywhere, REAL).loc[first]
    assert (before != 0).sum() > (wanted.loc[first] != 0).sum() > 0
