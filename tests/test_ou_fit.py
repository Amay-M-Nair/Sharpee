from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sharpee.config import load_settings
from sharpee.features.ou_fit import corrected, half_life, plain_fit

REAL = load_settings()


def of(window: int):
    return replace(REAL, strategies=replace(REAL.strategies, ou=replace(REAL.strategies.ou, window=window)))


def simulated(truth: float, wild: bool = False, days: int = 10_000, stocks: int = 300) -> pd.DataFrame:
    """Residuals of prices with this half-life. wild: with fat tails, and a volatility that changes slowly."""
    random, b = np.random.default_rng(0), 0.5**(1 / truth)
    price, variance = np.zeros((days + 1, stocks)), np.ones(stocks)
    for day in range(days):
        shock = random.standard_t(4, stocks) * np.sqrt(variance / 2) if wild else random.normal(size=stocks)
        price[day + 1] = b * price[day] + shock
        if wild:
            variance = 0.03 + 0.10 * np.minimum(shock**2, 50) + 0.87 * variance
    return pd.DataFrame(np.diff(price, axis=0))


def median(b: pd.DataFrame) -> float:
    return np.nanmedian(half_life(b))


@pytest.mark.parametrize("truth, version_1", [(10, 5.2), (20, 6.7)])
def test_the_corrected_half_life_is_close_to_the_truth_and_version_1_is_not(truth, version_1):
    plain = plain_fit(simulated(truth), REAL)
    assert median(plain.where((plain > 0) & (plain < 1))) == pytest.approx(version_1, abs=0.1)
    assert median(corrected(plain, REAL)) == pytest.approx(truth, rel=0.03)


@pytest.mark.parametrize("truth, window, wild", [(10, 60, True), (20, 60, True), (5, 30, False), (20, 120, False)])
def test_it_stays_close_with_wild_noise_and_other_windows(truth, window, wild):
    plain = plain_fit(simulated(truth, wild), of(window))
    assert median(corrected(plain, of(window))) == pytest.approx(truth, rel=0.1)


def test_half_of_all_random_walks_have_no_half_life():
    found = half_life(corrected(plain_fit(simulated(np.inf), REAL), REAL)).iloc[59:]
    assert np.isinf(found).mean(axis=None) == pytest.approx(0.5, abs=0.01)


def test_a_fit_worked_out_by_hand():
    left = pd.DataFrame({"A": [18, -4, -2, -1, -0.5],                  # half of its distance to 10 is left each day
                         "B": [1, 2, -1, 2, -2],                       # 1, 3, 2, 4, 2: b is -2.5 / 5
                         "C": [11, 1, 2, 4, 8]})                       # its distance to 10 doubles
    plain = plain_fit(left, of(5))
    assert plain.iloc[:4].isna().all(axis=None) and plain.iloc[4].tolist() == pytest.approx([0.5, -0.5, 2])
    assert half_life(plain).iloc[4].tolist() == pytest.approx([1, 0, np.inf])


def test_a_fit_needs_the_last_60_residuals_and_sees_no_others():
    left = simulated(10, days=200, stocks=3)
    whole, gap, other = plain_fit(left, REAL), left.copy(), left.copy()
    gap.iloc[100, 0], other.iloc[100, 0] = np.nan, 5
    missing = plain_fit(gap, REAL).isna()
    assert missing[0].to_numpy().nonzero()[0].tolist() == [*range(59), *range(100, 160)]
    assert np.allclose(plain_fit(gap, REAL)[~missing], whole[~missing], equal_nan=True)
    changed = ~np.isclose(plain_fit(other, REAL), whole, equal_nan=True)
    assert np.argwhere(changed).tolist() == [[day, 0] for day in range(100, 159)]      # only a start on day 159
