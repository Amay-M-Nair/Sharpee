import numpy as np
import pandas as pd
import pytest

from sharpee.config import load_settings
from sharpee.evaluation.metrics import average, break_even, interval, sharpe, yearly

TESTS = load_settings().evaluation


def test_measures_worked_out_by_hand():
    # The average of 1, 3 and -1% is 1%, and the spread is the root of (0 + 4 + 4) / 2, which is 2%
    days = np.array([0.01, 0.03, -0.01])
    assert (average(days), yearly(days), sharpe(days)) == pytest.approx((0.01, 2.52, 0.5 * np.sqrt(252)))
    assert np.allclose(sharpe(np.array([days, -days])), [sharpe(days), -sharpe(days)])

    # Half of the book is traded each day, 126 times the book in a year. Of the 13.6% that it earns, lenders get 1%
    assert break_even(0.136, 0.01, 126) == pytest.approx(10)


def test_the_interval_of_independent_days():
    days = pd.Series(np.random.default_rng(0).normal(0.1, 1, 1000))
    middle, low, high = interval(pd.concat([days, pd.Series([np.nan] * 3)]), average, TESTS)
    error = days.std() / np.sqrt(1000)
    assert middle == days.mean() and [middle - low, high - middle] == pytest.approx([1.96 * error] * 2, rel=0.12)
    long = pd.Series(np.repeat(days.to_numpy()[:100], 10))             # ten equal days in a row are worth less
    middle, low, high = interval(long, average, TESTS)
    assert high - low > 2.2 * 2 * 1.96 * long.std() / np.sqrt(1000)


def test_the_interval_of_a_sharpe_ratio_over_two_years():
    years = [pd.Series(np.random.default_rng(seed).normal(0.0005, 0.01, 504)) for seed in range(20)]
    found = np.array([interval(days, sharpe, TESTS) for days in years])
    assert np.allclose(found[:, 0], [sharpe(days.to_numpy()) for days in years])
    assert (found[:, 2] - found[:, 1]).mean() == pytest.approx(2 * 1.96 / np.sqrt(2), rel=0.05)
