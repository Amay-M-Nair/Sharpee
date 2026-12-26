"""How often would noise pass a gate, and how often would a real effect? (docs/specification.md, Gates)

Everything here is simulated. No market data is read, so running it cannot influence a result.

    python scripts/calibrate_gates.py          # both gates, about a minute
    python scripts/calibrate_gates.py gate3    # one of them
    python scripts/calibrate_gates.py --log    # and record the results in the experiment log
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process
import numpy as np  # noqa: E402

from sharpee.config import load_settings  # noqa: E402
from sharpee.registry import SIMULATED, new_run  # noqa: E402

SETTINGS = load_settings()
DAYS = 1512        # 2016-2021, the years Gates 3 and 4 may look at
WINDOW = SETTINGS.strategies.ou.window
MIN_SPEED = SETTINGS.strategies.ou.min_speed
NOISE_RUNS, EFFECT_RUNS = 100, 40


def rolling_sum(a: np.ndarray, n: int) -> np.ndarray:
    c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a]), axis=0)
    return c[n:] - c[:-n]


def ou_scores(eps: np.ndarray, block: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """AR(1) fit on each trailing window of the cumulative residual -> (s-score, passes the speed filter)."""
    if eps.shape[1] > block:                 # a few stocks at a time stay in the processor's cache
        parts = [ou_scores(eps[:, i:i + block]) for i in range(0, eps.shape[1], block)]
        return np.hstack([s for s, _ in parts]), np.hstack([p for _, p in parts])
    x = np.cumsum(eps, axis=0)
    x0, x1, n = x[:-1], x[1:], WINDOW - 1
    m0, m1 = rolling_sum(x0, n) / n, rolling_sum(x1, n) / n
    v0 = rolling_sum(x0 * x0, n) / n - m0**2
    v1 = rolling_sum(x1 * x1, n) / n - m1**2
    b = (rolling_sum(x0 * x1, n) / n - m0 * m1) / v0
    ok = (b > 0) & (b < 1)
    b_ok = np.where(ok, b, 0.5)
    sigma_eq = np.sqrt(np.maximum(v1 - b_ok**2 * v0, 1e-18) / (1 - b_ok**2))
    s = (x1[n - 1:] - (m1 - b_ok * m0) / (1 - b_ok)) / sigma_eq
    passes = ok & (-np.log(b_ok) * 252 > MIN_SPEED)
    return np.where(passes, s, 0.0), passes


def residuals(rng, stocks: int, share: float, half_life: float = 8.0) -> np.ndarray:
    """Fat-tailed noise, with `share` of the daily variance coming from a level that reverts."""
    noise = rng.standard_t(4, (DAYS + 200, stocks)) / np.sqrt(2)
    if share == 0:
        return noise[200:]
    b = 0.5 ** (1 / half_life)
    shocks, level = rng.normal(size=noise.shape), np.zeros(noise.shape)
    for t in range(1, len(level)):
        level[t] = b * level[t - 1] + shocks[t]
    moves = np.diff(level, axis=0, prepend=0.0)
    return (np.sqrt(1 - share) * noise + np.sqrt(share) * moves / moves[200:].std())[200:]


def ranks(a: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(a, axis=1), axis=1).astype(float)


def gate4_run(job) -> tuple[float, float, float, float]:
    """-> share of fits passing, mean daily rank correlation of the signal with the return two days ahead, its standard
    error, and the yearly Sharpe ratio before costs of a book weighted by the s-score.

    Two days ahead skips a full day, so it is stricter than trading at the next open.
    """
    seed, stocks, share = job
    rng = np.random.default_rng(seed)
    eps = residuals(rng, stocks, share)
    s, passes = ou_scores(eps)
    future = eps[WINDOW + 1:]                # the first score belongs to row WINDOW - 1
    signal = -s[:len(future)]
    a, r = ranks(signal + 1e-9 * rng.normal(size=signal.shape)), ranks(future)
    a, r = a - a.mean(1, keepdims=True), r - r.mean(1, keepdims=True)
    ic = (a * r).sum(1) / np.sqrt((a**2).sum(1) * (r**2).sum(1))
    book = (signal * future).sum(1) / np.abs(signal).sum(1)
    return passes.mean(), ic.mean(), ic.std(ddof=1) / np.sqrt(len(ic)), book.mean() / book.std(ddof=1) * np.sqrt(252)


def gate3_run(job) -> tuple[float, float, float]:
    """Monthly correlation PCA on a simulated market -> mean and lowest factor overlap, residual correlation with it."""
    seed, drift = job
    rng = np.random.default_rng(seed)
    n, k, w = SETTINGS.data.universe_size, SETTINGS.pca.factors, SETTINGS.pca.window
    # the first factor takes about 37% of the variance and five factors about 52%, as in real large US stocks
    size = np.sqrt([0.36, 0.045, 0.04, 0.035, 0.03])
    load = rng.normal(size=(n, k))
    load[:, 0] = 1 + 0.25 * load[:, 0]
    keep = 0.0 if drift is None else 0.5 ** (1 / drift)
    r = np.empty((DAYS, n))
    market = rng.standard_t(4, DAYS) / np.sqrt(2)
    for t in range(DAYS):
        if drift is not None:                # loadings wander, losing half their memory in `drift` days
            new = rng.normal(size=(n, k))
            new[:, 0] = 1 + 0.25 * new[:, 0]
            centre = np.r_[1.0, np.zeros(k - 1)]
            load = centre + keep * (load - centre) + np.sqrt(1 - keep**2) * (new - centre)
        f = np.r_[market[t], rng.normal(size=k - 1)] * size
        r[t] = load @ f + np.sqrt(0.48) * rng.standard_t(4, n) / np.sqrt(2)
    previous, overlap, res = None, [], np.full((DAYS, n), np.nan)
    for start in range(w, DAYS - 20, 21):
        x = r[start - w:start]
        sd = x.std(0, ddof=1)
        v = np.linalg.eigh(np.corrcoef(x.T))[1][:, -k:]
        q = v / sd[:, None]
        design = np.column_stack([np.ones(w), x @ q])
        beta = np.linalg.lstsq(design, x, rcond=None)[0][1:].T
        ahead = r[start:start + 21]
        res[start:start + 21] = ahead - ahead @ q @ beta.T
        if previous is not None:
            overlap.append(((previous.T @ v) ** 2).sum() / k)
        previous = v
    seen = ~np.isnan(res[:, 0])
    corr = [abs(np.corrcoef(res[seen, i], market[seen])[0, 1]) for i in range(n)]
    return float(np.mean(overlap)), float(np.min(overlap)), float(np.mean(corr))


def gate4(pool) -> dict:
    """Print the table and return every number that the specification quotes."""
    results = {}
    print(f"Gate 4: {DAYS} days. IC = mean daily rank correlation of the signal with the return two days later")
    for stocks in (100, 450):
        noise = np.array(list(pool.map(gate4_run, [(i, stocks, 0.0) for i in range(NOISE_RUNS)], chunksize=5)))
        bar = np.quantile(noise[:, 0], SETTINGS.gates.mean_reversion.noise_quantile)
        print(f"  {stocks} stocks: 95% of noise runs have fewer than {bar:.3f} of fits passing")
        for share in (0.0, 0.02, 0.05, 0.10):
            runs = noise if share == 0 else np.array(list(pool.map(
                gate4_run, [(1000 + i, stocks, share) for i in range(EFFECT_RUNS)], chunksize=5)))
            fits, signal = runs[:, 0] > bar, runs[:, 1] - 1.96 * runs[:, 2] > 0
            both = fits & signal
            name = f"gate4_{stocks}_stocks_share_{share:g}"
            results |= {name: both.mean(), f"{name}_sharpe": runs[:, 3].mean()}
            print(f"    reverting share {share:4.0%}: fits {runs[:, 0].mean():.3f}  IC {runs[:, 1].mean():+.4f} "
                  f"(error {runs[:, 2].mean():.4f})  Sharpe {runs[:, 3].mean():+.2f} "
                  f" | passes on fits {fits.mean():4.0%}, on signal {signal.mean():4.0%}, on both {both.mean():4.0%}")
    return results


def gate3(pool) -> dict:
    """Print the table and return every number that the specification quotes."""
    results = {}
    mark = SETTINGS.gates.factors
    print("Gate 3: 100 stocks, 5 factors, 252 days, refit monthly")
    for label, drift in (("constant factors", None), ("half-life 5 years", 1260), ("half-life 1 year", 252),
                         ("half-life 3 months", 63)):
        g = np.array(list(pool.map(gate3_run, [(i, drift) for i in range(20)], chunksize=2)))
        passed = (g[:, 0] >= mark.min_overlap) & (g[:, 2] < mark.max_market_correlation)
        name = f"gate3_{label.replace(' ', '_')}"
        results |= {name: passed.mean(), f"{name}_overlap": g[:, 0].mean(),
                    f"{name}_market_correlation": g[:, 2].mean()}
        print(f"    {label:18s}: overlap mean {g[:, 0].mean():.3f} (runs {g[:, 0].min():.3f} to {g[:, 0].max():.3f}), "
              f"lowest month {g[:, 1].mean():.3f}, |correlation with the market| {g[:, 2].mean():.3f} "
              f"(at most {g[:, 2].max():.3f}) | passes {passed.mean():4.0%}")
    return results


def main(args: list[str]):
    gates = {"gate3": gate3, "gate4": gate4}
    names = [a for a in args if a != "--log"] or list(gates)

    def measure() -> dict:
        with ProcessPoolExecutor(max_workers=6) as pool:
            return {k: v for name in names for k, v in gates[name](pool).items()}

    if "--log" not in args:
        measure()
        return
    with new_run("check", model="gate-calibration", dataset=SIMULATED, settings=SETTINGS, seed=0,
                 note="How often simulated noise and simulated effects pass Gates 3 and 4") as run:
        run.metrics(**measure())
    print(f"logged as run {run.name}")


if __name__ == "__main__":
    main(sys.argv[1:])
