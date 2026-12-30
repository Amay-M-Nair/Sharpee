"""Does Gate 3 tell stable from unstable factors, with the setting that 3.3 chose? On simulated markets only.

    python scripts/calibrate_gates.py [--log]
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                  # one thread per worker process
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sharpee.config import load_settings  # noqa: E402
from sharpee.features.pca_residuals import factor_model, overlap  # noqa: E402
from sharpee.registry import new_run  # noqa: E402

SETTINGS = load_settings()
MARK, MONTHS, WINDOW, POOL = SETTINGS.gates.factors, 57, SETTINGS.pca.window, 300
# These sizes give the eigenvalues that the 100 stocks have in run 0011: 36.1%, 8.5%, 4.4%, 3.0%, 2.5% ...
SIZES = np.array([0.357, 0.092, 0.038, 0.021, 0.015, 0.012, 0.014, 0.013, 0.012, 0.013])
DRIFTS = {"constant factors": None, "half-life 1 year": 252, "half-life 6 months": 126, "half-life 3 months": 63}


def simulate(job: tuple[int, int | None]) -> tuple[float, float]:
    """The factor overlap, and the correlation of residuals with the market. Ten of the 100 stocks change each month."""
    seed, drift = job
    random, days, count = np.random.default_rng(seed), WINDOW + 21 * MONTHS, len(SIZES)
    centre, keep = np.r_[1.0, np.zeros(count - 1)], 0.5 ** (1 / drift) if drift else 1.0

    def drawn() -> np.ndarray:
        return centre + random.normal(size=(POOL, count)) * np.r_[0.25, np.ones(count - 1)]
    loadings, returns = drawn(), np.empty((days, POOL))
    market = random.standard_t(4, days) / np.sqrt(2)
    for day in range(days):
        if drift:                                                   # loadings lose half their memory in `drift` days
            loadings = centre + keep * (loadings - centre) + np.sqrt(1 - keep**2) * (drawn() - centre)
        moves = np.r_[market[day], random.normal(size=count - 1)] * np.sqrt(SIZES)
        returns[day] = loadings @ moves + np.sqrt((1 - SIZES.sum()) / 2) * random.standard_t(4, POOL)
    returns, left = pd.DataFrame(returns), pd.DataFrame(np.nan, range(days), range(POOL))
    inside, fits = random.permutation(POOL)[:100], []
    for start in range(WINDOW, days, 21):
        fits.append(factor_model(returns.iloc[start - WINDOW:start], inside, SETTINGS))
        month = returns.iloc[start:start + 21]
        own = month - month[fits[-1].weights.index] @ fits[-1].weights @ fits[-1].loadings.T
        left.iloc[start:start + 21, inside] = own[inside]
        inside = np.r_[random.permutation(inside)[10:], random.choice(np.setdiff1d(np.arange(POOL), inside), 10, False)]
    left = left.dropna(axis=1, how="all")
    with_market = left.corrwith(pd.Series(market)).abs()
    return np.mean([overlap(*pair) for pair in pairwise(fits)]), np.average(with_market, weights=left.notna().sum())


def measure() -> dict:
    results = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for label, drift in DRIFTS.items():
            overlaps, market = np.array(list(pool.map(simulate, [(seed, drift) for seed in range(20)]))).T
            passed = (overlaps >= MARK.min_overlap) & (market < MARK.max_market_correlation)
            name = label.replace(" ", "_")
            results |= {f"gate3_{name}": passed.mean(), f"gate3_{name}_overlap": overlaps.mean(),
                        f"gate3_{name}_market_correlation": market.mean()}
            print(f"{label:20} overlap {overlaps.mean():.3f} ({overlaps.min():.3f} to {overlaps.max():.3f}), "
                  f"with the market {market.mean():.3f}, passes {passed.mean():.0%}")
    return results


if __name__ == "__main__":
    if "--log" in sys.argv:
        with new_run("check", model="gate-calibration", seed=0,
                     note="How often simulated factors pass Gate 3 with the PCA setting that 3.3 chose") as run:
            run.metrics(**measure())
    else:
        measure()
