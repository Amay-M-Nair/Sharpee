"""How often would noise pass Gate 4, and how often a real effect? On simulated residuals only.

    python scripts/calibrate_gates.py [--log]          # a few minutes
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                  # one thread per worker process
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mean_reversion import GATE, SETTINGS, interval, ranking  # noqa: E402

from sharpee.features.ou_fit import s_score  # noqa: E402
from sharpee.registry import new_run  # noqa: E402
from sharpee.validation.calendar import sessions  # noqa: E402

DAYS, WINDOW = len(sessions(GATE.first_day, GATE.last_day)), SETTINGS.strategies.ou.window
LIMIT, TOSSES = np.exp(-SETTINGS.strategies.ou.min_speed / 252), 40
# Tails (degrees of freedom), new and lasting volatility, how much more of it follows a fall, and that of all stocks
KINDS = {"like the real": (3, 0.10, 0.85, 0.4, 0.06), "normal": (1000, 0, 0, 0, 0), "volatile": (4, 0.10, 0.87, 0, 0),
         "volatile after falls": (4, 0.10, 0.87, 0.8, 0)}


def noise(random: np.random.Generator, kind: str, stocks: int) -> tuple[np.ndarray, np.ndarray]:
    """Residuals by day and stock, and their volatility. Seven common factors make stocks as alike as the real ones."""
    tails, new, lasting, falls, common = KINDS[kind]
    days, level, variance = DAYS + WINDOW + 300, 0.0, np.ones(stocks)
    moves = random.standard_t(tails, (days, stocks + 7)) / np.sqrt(tails / (tails - 2))
    found, spread = np.sqrt(0.75) * moves[:, 7:] + moves[:, :7] @ random.normal(0, np.sqrt(0.25 / 7), (7, stocks)), []
    for day in range(days):
        found[day] *= np.sqrt(variance)
        level = 0.97 * level + common * random.normal()
        spread.append(np.sqrt(variance) * np.exp(level))
        size = np.minimum(found[day]**2, 50) * np.where(found[day] < 0, 1 + falls, 1 - falls)
        variance = 1 - new - lasting + new * size + lasting * variance
        found[day] *= np.exp(level)
    return found[300:], np.array(spread[300:])


def passing(left: np.ndarray) -> float:
    """The share of plain fits that pass the speed filter. left: by day and stock, a few stocks at a time are faster."""
    good, steps, last = 0, WINDOW - 1, len(left) - WINDOW + 1
    for start in range(0, left.shape[1], 25):
        price = np.zeros((min(25, left.shape[1] - start), len(left) + 1))
        np.cumsum(left[:, start:start + 25].T, axis=1, out=price[:, 1:])
        price -= price.mean(axis=1, keepdims=True)
        # Running sums of the prices, their squares, and their products with the next price
        one, two = np.cumsum(price, axis=1), np.cumsum(price * price, axis=1)
        both = np.cumsum(price[:, :-1] * price[:, 1:], axis=1)
        before, after = one[:, steps:steps + last] - one[:, :last], one[:, steps + 1:] - one[:, 1:1 + last]
        together = both[:, steps:] - both[:, :last] - before * after / steps
        alone = two[:, steps:steps + last] - two[:, :last] - before**2 / steps
        good += ((together > 0) & (together < LIMIT * alone)).sum()
    return good / left.shape[1] / last


def simulate(job: tuple[int, str, int, float]) -> tuple[bool, bool, float]:
    """Does each mark pass, and the yearly Sharpe ratio before costs. share: how much of the variance reverts."""
    seed, kind, stocks, share = job
    random = np.random.default_rng([seed, stocks, *kind.encode()])
    (left, spread), b = noise(random, kind, stocks), 0.5**(1 / 8)
    if share:
        price = np.zeros((len(left) + 1, stocks))
        for day, shocks in enumerate(random.normal(size=left.shape) * spread):
            price[day + 1] = b * price[day] + shocks
        moves = np.diff(price, axis=0)
        left = np.sqrt(1 - share) * left / left.std(axis=0) + np.sqrt(share) * moves / moves.std(axis=0)
    runs = [passing(left * random.choice([-1.0, 1.0], (len(left), 1))) for _ in range(TOSSES)]
    bar = np.mean(runs) + 1.645 * np.std(runs, ddof=1)               # what 95% of the runs stay below
    table = pd.DataFrame(left)
    signal, later = (part.iloc[WINDOW - 1:] for part in (-s_score(table, SETTINGS).fillna(0), table.shift(-2)))
    earned = ((signal * later).sum(axis=1) / signal.abs().sum(axis=1)).iloc[:-2]
    return (passing(left) > bar, interval(ranking(signal, later))[1] > GATE.min_signal,
            earned.mean() / earned.std() * np.sqrt(252))


def measure() -> dict:
    results = {}
    with ProcessPoolExecutor(8) as pool:
        effects = [("like the real", stocks, share, 100) for stocks in (100, 450) for share in (0, 0.02, 0.05, 0.1)]
        for kind, stocks, share, runs in effects + [(kind, 450, 0, 60) for kind in KINDS][1:]:
            jobs = [(seed, kind, stocks, share) for seed in range(runs)]
            fits, signal, sharpe = np.array(list(pool.map(simulate, jobs, chunksize=2))).T
            name = f"gate4_{stocks}_stocks_share_{share:g}"
            name += "" if kind == "like the real" else f"_{kind.replace(' ', '_')}"
            results |= {name: (fits * signal).mean(), f"{name}_fits": fits.mean(), f"{name}_signal": signal.mean(),
                        f"{name}_sharpe": sharpe.mean()}
            print(f"{kind:21}{stocks} stocks, {share:4.0%} reverts: passes on fits {fits.mean():4.0%}, on the signal "
                  f"{signal.mean():4.0%}, on both {(fits * signal).mean():4.0%}, Sharpe {sharpe.mean():+.1f}")
    return results


if __name__ == "__main__":
    if "--log" in sys.argv:
        with new_run("check", model="gate-calibration", seed=0,
                     note="How often simulated noise and effects pass Gate 4, with coin tosses for its noise") as run:
            run.metrics(**measure())
    else:
        measure()
