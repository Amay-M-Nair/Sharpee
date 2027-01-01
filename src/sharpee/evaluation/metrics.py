"""What a series of daily results says (specification, How a result is measured). All measures work on the last axis."""

from collections.abc import Callable

import numpy as np
import pandas as pd

from ..config import Evaluation


def average(days: np.ndarray) -> np.ndarray:
    return days.mean(axis=-1)


def yearly(days: np.ndarray) -> np.ndarray:
    return 252 * days.mean(axis=-1)


def sharpe(days: np.ndarray) -> np.ndarray:
    return np.sqrt(252) * days.mean(axis=-1) / days.std(axis=-1, ddof=1)


def break_even(earned: float, held: float, traded: float) -> float:
    """The cost per dollar traded, in bps, at which nothing is left. All in a year. held: borrowing and financing."""
    return 1e4 * (earned - held) / traded


def interval(days: pd.Series, measure: Callable, tests: Evaluation) -> list[float]:
    """The measure of these days, and its interval from blocks of days drawn at random."""
    days, block, samples = days.dropna().to_numpy(), tests.bootstrap_block_days, tests.bootstrap_samples
    size = (samples, -(-len(days) // block), 1)
    starts = np.random.default_rng(tests.seeds[0]).integers(0, len(days) - block + 1, size)
    drawn = days[(starts + np.arange(block)).reshape(samples, -1)[:, :len(days)]]
    tail = (1 - tests.confidence) / 2
    return [float(measure(days)), *np.quantile(measure(drawn), [tail, 1 - tail]).tolist()]
