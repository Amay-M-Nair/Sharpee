"""Do residuals return to their mean more than noise does? (4.4 and Gate 4. The specification says how it is measured)

    python scripts/mean_reversion.py ID [--log]          # a few minutes
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                  # one thread per worker process
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sharpee.config import load_settings  # noqa: E402
from sharpee.features.ou_fit import corrected, half_life, plain_fit, s_score  # noqa: E402
from sharpee.features.pca_residuals import monthly_factors, residuals  # noqa: E402
from sharpee.gates import mean_reversion  # noqa: E402
from sharpee.preprocessing.returns import night_returns, signal_returns, trade_returns  # noqa: E402
from sharpee.preprocessing.universe import choose, coverage, load  # noqa: E402
from sharpee.registry import INDEX_MEMBERS, POINT_IN_TIME, markdown_table, new_run  # noqa: E402
from sharpee.strategies.ou import positions  # noqa: E402

SETTINGS = load_settings()
GATE, TESTS, WINDOW = SETTINGS.gates.mean_reversion, SETTINGS.evaluation, SETTINGS.strategies.ou.window
FIRST, LAST = pd.Timestamp(GATE.first_day), pd.Timestamp(GATE.last_day)
INDEX, FEW, DECIDES = "index members", "the 100", "open 1"          # Gate 4 counts what a trade earns from open to open
HORIZONS = (1, 2, 5, 10)


def measure(signals: pd.DataFrame, trades: pd.DataFrame, nights: pd.DataFrame, chosen: pd.DataFrame,
            groups: dict[str, pd.DataFrame]) -> dict[str, tuple[dict, pd.DataFrame]]:
    """One market, for each group of stocks. chosen: the stocks in the PCA."""
    factors = monthly_factors(signals, chosen, SETTINGS)
    left, trades, nights = (residuals(table, factors) for table in (signals, trades, nights))
    later, plain, score = later_returns(left, trades, nights), plain_fit(left, SETTINGS), s_score(left, SETTINGS)
    return {name: judge(who, left, plain, score, later) for name, who in groups.items()}


def later_returns(left: pd.DataFrame, trades: pd.DataFrame, nights: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """On the row of a signal: the residual returns after it, from its close or from the next open on."""
    found = {"night": nights.shift(-1), "day": (left - nights).shift(-1)}
    found |= {f"close {days}": left.rolling(days).sum().shift(-days) for days in HORIZONS}
    return found | {f"open {days}": trades.rolling(days).sum().shift(1 - days) for days in HORIZONS}


def judge(who: pd.DataFrame, left: pd.DataFrame, plain: pd.DataFrame, score: pd.DataFrame,
          later: dict[str, pd.DataFrame]) -> tuple[dict, pd.DataFrame]:
    """The measures of these stocks, and by day how well the signal ranks their later returns."""
    stocks = who.columns[who.any()]
    who = who[stocks].reindex(left.index, fill_value=False)

    def mine(table: pd.DataFrame) -> pd.DataFrame:
        return table[stocks].where(who).loc[FIRST:LAST]

    def shifted(table: pd.DataFrame, days: int) -> pd.DataFrame:
        return table[stocks].shift(days).loc[FIRST:LAST]
    held, fits, own, signal = positions(score[stocks], who, SETTINGS), mine(plain), mine(left), -mine(score.fillna(0))
    b, old = corrected(fits, SETTINGS), fits.where((fits > 0) & (fits < 1))
    count, days = fits.notna().sum().sum(), who.loc[FIRST:LAST].sum().sum()
    numbers = {
        "passing": mine(score).notna().sum().sum() / count,
        "endless": (b == 1).sum().sum() / count, "b": np.nanmedian(b),
        "old_share": old.notna().sum().sum() / count, "old_b": np.nanmedian(old),
        "held": (mine(held).abs() == 1).sum().sum() / days,
        "trades": (mine(held).abs() == 1).where(mine(held) != shifted(held, 1), False).sum().sum() / days * 252,
        "day_to_day": np.average(own.corrwith(shifted(left, 1)).fillna(0), weights=own.notna().sum()),
        "window_to_window": ranking(fits, shifted(plain, -WINDOW)).mean()}
    return numbers, pd.DataFrame({what: ranking(signal, shifted(returns, 0)) for what, returns in later.items()})


def ranking(one: pd.DataFrame, other: pd.DataFrame) -> pd.Series:
    """The rank correlation between two tables on each day."""
    both = one.notna() & other.notna()
    middle = (both.sum(axis=1).to_numpy()[:, None] + 1) / 2
    a, b = (np.nan_to_num(table.where(both).rank(axis=1).to_numpy() - middle) for table in (one, other))
    with np.errstate(invalid="ignore"):                             # on the last days, nothing is known yet
        return pd.Series((a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)), one.index)


def prepare(*market):
    toss.market = market


def toss(run: int) -> dict[str, dict]:
    """A noise run: for each day, a coin decides whether the returns of all stocks change their sign."""
    signals, trades, nights, *stocks = toss.market
    # A trade runs from one day into the next, so it has a coin of its own
    coin, other = np.random.default_rng([TESTS.seeds[0], run]).choice([-1.0, 1.0], (2, len(signals)))
    found = measure(signals.mul(coin, axis=0), trades.mul(other, axis=0), nights.mul(coin, axis=0), *stocks)
    return {name: numbers | by_day.mean().to_dict() for name, (numbers, by_day) in found.items()}


def interval(by_day: pd.Series) -> list[float]:
    """The average over the days, and its interval from blocks of days drawn at random."""
    days, block, samples = by_day.dropna().to_numpy(), TESTS.bootstrap_block_days, TESTS.bootstrap_samples
    size = (samples, -(-len(days) // block), 1)
    starts = np.random.default_rng(TESTS.seeds[0]).integers(0, len(days) - block + 1, size)
    drawn = days[(starts + np.arange(block)).reshape(samples, -1)[:, :len(days)]].mean(axis=1)
    return [days.mean(), *np.quantile(drawn, [(1 - TESTS.confidence) / 2, (1 + TESTS.confidence) / 2])]


def compare(*market) -> dict:
    """The real market beside the noise runs."""
    real, found = measure(*market), {"real": {}, "noise": {}, "ranking": {}}
    with ProcessPoolExecutor(8, initializer=prepare, initargs=market) as pool:
        noise = list(pool.map(toss, range(TESTS.noise_runs)))
    for name, (numbers, by_day) in real.items():
        runs = pd.DataFrame([run[name] for run in noise])
        found["real"][name] = numbers
        found["noise"][name] = {what: values.quantile([0.5, 0.05, 0.95]).tolist() for what, values in runs.items()}
        found["ranking"][name] = {what: interval(values) for what, values in by_day.items()}
    decides = real[INDEX][1][DECIDES]
    found["years"] = {str(year): interval(values) for year, values in decides.groupby(decides.index.year)}
    return found | {"noise_runs": sorted(run[INDEX]["passing"] for run in noise)}


def days_of(b: float) -> str:
    days = half_life(pd.DataFrame([b])).iloc[0, 0]
    return "endless" if b == 1 else "over a year" if days > 252 else f"{days:.3g} days"


MEASURES = {"passing": ("Fits that pass the speed filter", "{:.1%}".format),
            "endless": ("Fits without a half-life", "{:.1%}".format), "b": ("Half-life in the middle", days_of),
            "day_to_day": ("Residuals, from one day to the next", "{:+.3f}".format),
            "window_to_window": ("The speed of a stock, from one window to the next", "{:+.3f}".format),
            "held": ("Stock-days with a position", "{:.1%}".format),
            "trades": ("New positions of a stock in a year", "{:.1f}".format)}
RETURNS = {"night": "The first night, until the next open", "day": "The day after it, until its close",
           **{f"close {days}": f"{days} day{'s' * (days > 1)} from the close" for days in HORIZONS},
           **{f"open {days}": f"{days} day{'s' * (days > 1)} from the next open" for days in HORIZONS}}
RANK = "{:+.4f}".format


def in_words(found: dict, fits: bool, after: bool) -> str:
    """The result in a few sentences, whatever it is. fits, after: is that mark of the gate passed?"""
    more = 100 * (found["real"][INDEX]["passing"] - found["noise"][INDEX]["passing"][0])
    words = ["Residual prices do not return to their mean more than noise does."]
    if fits:
        words = [f"Residual prices return to their mean more than noise does: {more:.1f} more of 100 fits pass."]
    if after:
        words += ["The signal still ranks the returns after the next open, which we can trade."]
    elif found["ranking"][INDEX]["night"][1] > 0:
        words += ["But that is over by the next morning. The signal ranks the returns of the first night, and nobody",
                  "can trade at a closing price that is known only after the close.",
                  "From the next open on, it cannot be told from chance."]
    else:
        words += ["The signal does not rank later returns better than chance."]
    return " ".join(words)


def report(name: str, found: dict) -> str:
    real, noise, ranks, runs = found["real"], found["noise"], found["ranking"], found["noise_runs"]
    checks, share = mean_reversion(found, SETTINGS.gates), real[INDEX]["passing"]

    def pair(what: str, group: str, form) -> list[str]:
        middle, low, high = map(form, noise[group][what])
        return [form(real[group][what]), f"{middle} ({low} to {high})"]

    def ranked(numbers: list[float]) -> str:
        return "{} ({} to {})".format(*map(RANK, numbers))
    beside = [[words, *pair(what, INDEX, form), *pair(what, FEW, form)] for what, (words, form) in MEASURES.items()]
    later = [[f"**{words}**" if what == DECIDES else words, ranked(ranks[INDEX][what]), ranked(noise[INDEX][what]),
              ranked(ranks[FEW][what])] for what, words in RETURNS.items()]
    prices = ", ".join(f"{have:.2%} in {year}" for year, have in found["coverage"].items())
    low, high = np.floor(100 * min(*runs, share)), np.ceil(100 * max(*runs, share))
    rising, flat = (", ".join(f"{100 * value:.2f}" for value in line) for line in (runs, [share] * len(runs)))
    return f"""# Is the mean reversion real?

**{"Yes" if all(check.passed for check in checks) else "Not in a way that we could trade"}.** \
{in_words(found, *(check.passed for check in checks))}

Gate 4 asks for two things:

{markdown_table(["", "Result", "Passed?"], [[c.mark, c.result, "Yes" if c.passed else "**No**"] for c in checks])}

Measured on `{name}`, from {FIRST:%B %Y} to {LAST:%B %Y}, by [definitions](../docs/specification.md#gates) that were
fixed before. No profit was calculated. Share of index member-days with a price: {prices}.

## The real market beside noise

A noise run is the real market with a coin tossed for each day. On tails, the returns of all stocks change their sign.
Each day keeps its size and its common moves, but nothing links it to the next one, so nothing can revert. The table has
the middle of {len(runs)} noise runs, and in brackets the values between which 90% of them lie.

{markdown_table(["", "Index members", "Noise", "The 100", "Noise"], beside)}

The rising line shows the noise runs, from the lowest share of fits that pass to the highest. The flat line is the real
market:

```mermaid
xychart-beta
    title "Fits of index members that pass the speed filter (%)"
    x-axis "Noise runs" 1 --> {len(runs)}
    y-axis {low:.0f} --> {high:.0f}
    line [{rising}]
    line [{flat}]
```

## Does the signal predict later returns?

The rank correlation between the signals of a day and the residual returns after it. 0 is chance, and 1 would be
perfect. In brackets is the 95% interval, and for noise the range of 90% of the runs. We can only trade from the
next open on, so Gate 4 counts the bold line.

{markdown_table(["Return", "Index members", "Noise", "The 100"], later)}

The bold line, year by year:

{markdown_table(list(found["years"]), [[ranked(numbers) for numbers in found["years"].values()]])}

## Version 1's 8.6 days were no evidence

Version 1 reported that 95% of its fits revert, with a half-life of 8.6 days in the middle. Calculated like that, the
real market gives {real[INDEX]["old_share"]:.1%} and {days_of(real[INDEX]["old_b"])} here. But the noise runs give \
{noise[INDEX]["old_share"][0]:.1%} and {days_of(noise[INDEX]["old_b"][0])}, although nothing
reverts in them. In a window of 60 days, everything looks like this. After the
[correction](../docs/specification.md#the-ou-fit), {noise[INDEX]["endless"][0]:.0%} of the noise has no half-life."""


def main():
    name = sys.argv[1]
    market = load(name, INDEX_MEMBERS)
    prices, actions = (part[part["date"] <= LAST] for part in (market.data.prices, market.data.actions))
    chosen = choose(prices, POINT_IN_TIME, SETTINGS, before=WINDOW)
    chosen = chosen[chosen.index >= FIRST - pd.DateOffset(months=3)]                    # the first fit needs 60 days
    tables = [returns(prices, actions).loc[chosen.index[0] - pd.DateOffset(months=14):]         # and the first PCA 252
              for returns in (signal_returns, trade_returns, night_returns)]
    found = compare(*tables, chosen, {INDEX: market.chosen.loc[:LAST], FEW: chosen})
    years = coverage(prices, SETTINGS).loc[FIRST.year:]
    found["coverage"] = {str(year): round(share, 4) for year, share in years.items()}
    if "--log" not in sys.argv:
        print(report(name, found))
        return
    with new_run("check", model="mean-reversion", data=market, first=GATE.first_day, last=GATE.last_day,
                 seed=TESTS.seeds[0]) as run:
        run.metrics(**found)
        print(run.write_report("mean_reversion.md", report(name, found)))


if __name__ == "__main__":
    main()
