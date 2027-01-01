"""How fast the residual price of a stock returns to its mean, and how far away it is (specification, The OU fit)."""

from functools import cache

import numpy as np
import pandas as pd

from ..config import Settings

TRUE_B = 1 - np.linspace(1, 0, 31)**2                                  # from 0 to 1, closer together near 1


def plain_fit(left: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """By day and company: b by least squares, too low because the window is short. left: the residuals."""
    price, steps = left.cumsum(), settings.strategies.ou.window - 1
    before = price.shift()
    return price.rolling(steps).cov(before) / before.rolling(steps).var()


def s_score(left: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """How far the price is above its mean, in its usual distances. Empty if the fit does not pass the speed filter."""
    price, b = left.cumsum(), plain_fit(left, settings)
    b = b.where((b > 0) & (b < np.exp(-settings.strategies.ou.min_speed / 252)))
    after, before = (table.rolling(settings.strategies.ou.window - 1) for table in (price, price.shift()))
    mean = (after.mean() - b * before.mean()) / (1 - b)
    usual = np.sqrt((after.var() - b**2 * before.var()) / (1 - b**2))
    return (price - mean) / usual


def corrected(plain: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """The b for which the plain one is the middle result. 1 means that the price does not return."""
    return pd.DataFrame(np.interp(plain, middle(settings.strategies.ou.window), TRUE_B), plain.index, plain.columns)


def half_life(b: pd.DataFrame) -> pd.DataFrame:
    """In trading days: 0 if b is 0 or less, and endless if it is 1 or more."""
    with np.errstate(divide="ignore"):
        return np.log(2) / np.log(b.clip(0, 1)).abs()


@cache
def middle(days: int) -> np.ndarray:
    """For each true b, the plain b that half of all windows stay below. Exact for normal noise (Andrews, 1993)."""
    lag = np.subtract.outer(np.arange(days), np.arange(days))
    price = np.where(lag >= 0, TRUE_B[:, None, None]**np.abs(lag), 0)  # of each day, as a sum of independent shocks
    price[:-1, :, 0] /= np.sqrt(1 - TRUE_B[:-1, None]**2)              # a window begins at any distance from the mean
    before = price[:, :-1] - price[:, :-1].mean(axis=1, keepdims=True)
    waves, low, high = np.geomspace(1e-4, 1e4, 200), np.full(len(TRUE_B), -1.0), np.ones(len(TRUE_B))
    for _ in range(20):
        guess = (low + high) / 2
        # The plain b is below the guess if this quadratic form is negative. Its eigenvalues say how often (Imhof, 1961)
        form = before.transpose(0, 2, 1) @ (price[:, 1:] - guess[:, None, None] * before)
        sizes = np.linalg.eigvalsh(form + form.transpose(0, 2, 1))
        sizes /= np.abs(sizes).max(axis=1, keepdims=True)
        rare = np.prod(1 / np.sqrt(1 - 1j * sizes[..., None] * waves), axis=1).imag.sum(axis=1) > 0
        low, high = np.where(rare, guess, low), np.where(rare, high, guess)
    return guess
