"""Which rules for the small book cost least? On simulated markets only, for one logged run (5.1).

    python scripts/compare_books.py [--log]          # about a minute
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                  # one thread per worker process
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sharpee.config import load_settings  # noqa: E402
from sharpee.features.ou_fit import s_score  # noqa: E402
from sharpee.features.pca_residuals import monthly_factors, residuals  # noqa: E402
from sharpee.portfolio.construction import books, hedged, limited, places  # noqa: E402
from sharpee.registry import new_run  # noqa: E402
from sharpee.strategies.ou import positions  # noqa: E402
from sharpee.validation.calendar import sessions  # noqa: E402

SETTINGS = load_settings()
RULES, COST = SETTINGS.portfolio, SETTINGS.costs.base.trading_bps / 1e4
DAYS, FIRST, POOL, MARKETS = sessions(pd.Timestamp("2015-01-02"), pd.Timestamp("2018-12-31")), "2016-10-03", 200, 40
# These sizes give the eigenvalues that the 100 stocks have in run 0011: 36.1%, 8.5%, 4.4%, 3.0%, 2.5% ...
SIZES = np.array([0.357, 0.092, 0.038, 0.021, 0.015, 0.012, 0.014, 0.013, 0.012, 0.013])
OURS, ANEW, SIZED, FILLED = "ours", "the strongest anew each day", "sized by the signal", "as full as possible"


def market(random: np.random.Generator, share: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns, of which this share of the residual variance reverts with a half-life of 8 days. Each month, ten of the
    100 stocks change. Most move by 0.9 to 2.8% a day, and factor loadings lose half their memory in a year."""
    count, keep, b = len(SIZES), 0.5**(1 / 252), 0.5**(1 / 8)
    centre, spread = np.r_[1.0, np.zeros(count - 1)], np.r_[0.25, np.ones(count - 1)]
    loadings, price = centre + random.normal(size=(POOL, count)) * spread, np.zeros((len(DAYS) + 1, POOL))
    returns, shocks = np.empty((len(DAYS), POOL)), random.standard_t(4, (len(DAYS), POOL)) / np.sqrt(2)
    for day in range(len(DAYS)):
        drift = random.normal(size=(POOL, count)) * spread
        loadings = centre + keep * (loadings - centre) + np.sqrt(1 - keep**2) * drift
        factors = np.r_[random.standard_t(4) / np.sqrt(2), random.normal(size=count - 1)] * np.sqrt(SIZES)
        returns[day], price[day + 1] = loadings @ factors, b * price[day] + shocks[day]
    moves = np.diff(price, axis=0)
    own = np.sqrt(1 - share) * random.standard_t(4, returns.shape) / np.sqrt(2) + np.sqrt(share) * moves / moves.std()
    returns = (returns + np.sqrt(1 - SIZES.sum()) * own) * np.exp(random.normal(np.log(0.016), 0.35, POOL))
    inside, rows, months = random.permutation(POOL)[:100], [], DAYS.to_period("M")
    for month in months:
        if rows and month != months[len(rows) - 1]:
            others = np.setdiff1d(np.arange(POOL), inside)
            inside = np.r_[random.permutation(inside)[10:], random.choice(others, 10, False)]
        rows.append(np.isin(np.arange(POOL), inside))
    return pd.DataFrame(returns, DAYS), pd.DataFrame(rows, DAYS).loc["2016-07":]


def filled(wanted: np.ndarray, loadings: np.ndarray, risk: np.ndarray, company: np.ndarray) -> np.ndarray:
    """The nearest weights within the limits, for a wish that grows until the total exposure is 1."""
    a = np.column_stack([loadings / np.linalg.norm(loadings / risk[:, None], axis=0), risk.mean() * np.ones(len(risk))])

    def nearest(wish: np.ndarray) -> np.ndarray:
        price = np.zeros(a.shape[1])                                # of each exposure, by Newton's method
        for _ in range(60):
            raw = wish - a @ price / risk**2
            weights = np.clip(raw, -RULES.max_weight, RULES.max_weight)
            free = a[np.abs(raw) < RULES.max_weight] / risk[np.abs(raw) < RULES.max_weight, None]
            if np.abs(a.T @ weights).max() < 1e-13:
                break
            price += np.linalg.lstsq(free.T @ free, a.T @ weights, rcond=1e-10)[0]
        return weights
    low, high = 0.0, 1.0
    while high < 16 and np.abs(nearest(high * wanted)).sum() < RULES.max_gross:
        low, high = high, 2 * high
    for _ in range(10):
        middle = (low + high) / 2
        low, high = (middle, high) if np.abs(nearest(middle * wanted)).sum() < RULES.max_gross else (low, middle)
    return limited(hedged(nearest(low * wanted), loadings, risk), company, RULES)


def small(rule: str, wanted: np.ndarray, strength: np.ndarray, fits: list) -> np.ndarray:
    weights, before = np.zeros(wanted.shape), np.zeros(wanted.shape[1])
    for day, (stock, b, risk) in enumerate(fits):
        side, strong, company = np.sign(wanted[day, stock]), strength[day, stock], np.arange(len(stock))
        few = places(side, 0 * side if rule == ANEW else before[stock], strong, company, RULES.stocks)
        before = np.zeros(wanted.shape[1])
        before[stock[few]] = side[few]
        wish = side[few] * (strong[few] / strong[few].sum() if rule == SIZED else 1 / RULES.stocks)
        weights[day, stock[few]] = (
            filled(wish, b[few], risk[few], company[few]) if rule == FILLED else
            limited(hedged(wish, b[few], risk[few]), company[few], RULES))
    return weights


def simulate(job: tuple[int, float]) -> dict[tuple[str, str], list[float]]:
    """For each signal and rule: how much is invested and traded, and the yearly Sharpe ratio before and after costs."""
    seed, share = job
    returns, chosen = market(np.random.default_rng([seed, int(100 * share)]), share)
    factors = monthly_factors(returns, chosen, SETTINGS)
    left = residuals(returns, factors)
    inside, score = chosen.reindex(left.index, fill_value=False), s_score(left, SETTINGS)

    def centred(signal: pd.DataFrame) -> pd.DataFrame:
        signal = signal.where(inside)
        return signal.sub(signal.mean(axis=1), axis=0).fillna(0)
    reversal, every = centred(-left.rolling(5).sum() / left.rolling(60).std()), centred(-score.fillna(0))
    signals = {"OU": (positions(score, inside, SETTINGS), score.abs().fillna(0)),
               "s-score of every stock": (every, every.abs()), "5-day reversal": (reversal, reversal.abs())}
    fits = {month: (fit.risk.index.to_numpy(), fit.loadings.loc[fit.risk.index].to_numpy(), fit.risk.to_numpy())
            for month, fit in factors.items()}
    trades, found = returns.shift(-2).loc[FIRST:].to_numpy(), {}    # filled at the end of the next day, for one day
    for name, tables in signals.items():
        wanted, strength = (table.loc[FIRST:] for table in tables)
        by_day = [fits[month] for month in wanted.index.to_period("M")]
        for rule in (OURS, ANEW, SIZED, FILLED)[:4 if name == "OU" and share > 0.1 else 3]:
            book = small(rule, wanted.to_numpy(float), strength.to_numpy(), by_day)
            if rule == OURS:
                assert np.allclose(book, books(wanted, strength, chosen, factors, SETTINGS)[1], atol=1e-12)
            earned = np.nansum(book * trades, axis=1)[:-2]
            traded = np.abs(np.diff(book, axis=0, prepend=0)).sum(axis=1)[:-2]
            sharpe = [part.mean() / part.std() * np.sqrt(252) for part in (earned, earned - COST * traded)]
            found[name, rule] = [np.abs(book).sum(axis=1).mean(), traded.mean(), *sharpe]
    return found


def measure() -> dict:
    results = {}
    with ProcessPoolExecutor(8) as pool:
        for share in (0.05, 0.2):
            runs = list(pool.map(simulate, [(seed, share) for seed in range(MARKETS)]))
            for name, rule in runs[0]:
                numbers = np.array([run[name, rule] for run in runs])
                gap = numbers[:, 3] - np.array([run[name, OURS][3] for run in runs])
                results[f"{name}, {rule}, {share:.0%} reverts"] = dict(zip(
                    ("invested", "traded", "before", "after", "against_ours", "error"),
                    [*numbers.mean(axis=0), gap.mean(), gap.std(ddof=1) / np.sqrt(MARKETS)], strict=True))
    print(pd.DataFrame(results).T.round(3).to_string())
    return results


if __name__ == "__main__":
    if "--log" in sys.argv:
        with new_run("check", model="books", seed=0, note="Which 15 stocks, of which size, and how full a book") as run:
            run.metrics(**measure())
    else:
        measure()
