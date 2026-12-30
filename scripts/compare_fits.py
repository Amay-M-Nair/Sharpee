"""Which b belongs in the trading rule and in Gate 4, the plain or the corrected one? On simulated residuals only.

    python scripts/compare_fits.py [--log]          # about a minute
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                  # one thread per worker process
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sharpee.config import load_settings  # noqa: E402
from sharpee.features.ou_fit import corrected, plain_fit, s_score  # noqa: E402
from sharpee.registry import new_run  # noqa: E402
from sharpee.validation.calendar import sessions  # noqa: E402

SETTINGS = load_settings()
OU, GATE = SETTINGS.strategies.ou, SETTINGS.gates.mean_reversion
DAYS, STOCKS, LIMIT = len(sessions(GATE.first_day, GATE.last_day)), 450, np.exp(-OU.min_speed / 252)
NOISES = {"fat tails": 100, "normal": 20, "own volatility": 20, "common volatility": 20}
EFFECTS = {"all, 10 days": (1, 10), "30%, 10 days": (0.3, 10),     # the share of the daily variance that reverts, and
           "10%, 8 days": (0.1, 8), "5%, 15 days": (0.05, 15)}     # its half-life


def noise(random: np.random.Generator, kind: str) -> np.ndarray:
    """Volatility changes slowly for each stock on its own, for all together, or not at all."""
    size = (DAYS + 300, STOCKS)
    found = random.normal(size=size) if kind == "normal" else random.standard_t(4, size) / np.sqrt(2)
    variance, level = np.ones(STOCKS), 0.0
    for day in range(len(found)):
        if kind == "own volatility":
            found[day] *= np.sqrt(variance)
            variance = 0.03 + 0.10 * np.minimum(found[day]**2, 50) + 0.87 * variance
        elif kind == "common volatility":
            level = 0.97 * level + 0.12 * random.normal()
            found[day] *= np.exp(level)
    return found


def simulate(job: tuple[str, int]) -> dict[str, float]:
    name, seed = job
    random = np.random.default_rng([seed, *name.encode()])
    residuals = noise(random, name if name in NOISES else "fat tails")
    if name in EFFECTS:
        share, half_life = EFFECTS[name]
        b, price, shocks = 0.5**(1 / half_life), np.zeros_like(residuals), noise(random, "fat tails")
        for day in range(1, len(price)):
            price[day] = b * price[day - 1] + shocks[day]
        moves = np.diff(price, axis=0, prepend=0) / np.sqrt(2 / (1 + b))                 # their variance is 1
        residuals = np.sqrt(1 - share) * residuals + np.sqrt(share) * moves
    left = pd.DataFrame(residuals[300 - OU.window:])
    plain = plain_fit(left, SETTINGS)
    b = corrected(plain, SETTINGS)
    b, fits = b.where(b < LIMIT), plain.notna().sum().sum()
    found = {"plain passes": (plain < LIMIT).sum().sum() / fits, "corrected passes": b.notna().sum().sum() / fits}
    if name in NOISES:
        return found
    price, score = left.cumsum(), s_score(left, SETTINGS)
    after, before = (table.rolling(OU.window - 1) for table in (price, price.shift()))
    mean, spread = (after.mean() - b * before.mean()) / (1 - b), after.var() + (b**2 - 2 * b * plain) * before.var()
    # A trade can earn from the next open on. The returns from two days later on are safely after that
    later, gains = left.shift(-2).rank(axis=1), price.shift(-11) - price.shift(-1)
    for choice, one in {"plain": score, "corrected filter": score.where(b.notna()),
                        "corrected score": (price - mean) / np.sqrt(spread / (1 - b**2))}.items():
        signal, traded = -one.fillna(0).iloc[OU.window:], one.iloc[OU.window:].abs() > OU.entry
        found |= {f"{choice}: signals": traded.mean(axis=None),
                  f"{choice}: ranking": signal.rank(axis=1).corrwith(later, axis=1).mean(),
                  f"{choice}: gain in 10 days": np.nanmean((np.sign(signal) * gains).where(traded))}
    return found


def measure() -> dict:
    results, bars = {}, None
    with ProcessPoolExecutor(max_workers=8) as pool:
        for name in [*NOISES, *EFFECTS]:
            runs = pd.DataFrame(pool.map(simulate, [(name, seed) for seed in range(NOISES.get(name, 20))]))
            passing = runs[["plain passes", "corrected passes"]]
            bars = passing.quantile(GATE.noise_quantile) if bars is None else bars               # from the first noise
            more = (passing > bars).mean().add_suffix(" more often than noise")
            results[name] = runs.mean().to_dict() | more.to_dict()
    print(pd.DataFrame(results).round(4).to_string())
    return results


if __name__ == "__main__":
    if "--log" in sys.argv:
        with new_run("check", model="ou-fit", seed=0,
                     note="The plain or the corrected b in the trading rule and in Gate 4") as run:
            run.metrics(**measure())
    else:
        measure()
