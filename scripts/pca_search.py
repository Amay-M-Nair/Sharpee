"""With another setting, does the signal last until we can trade? (The return to 3.3. The specification has the rule)

    python scripts/pca_search.py ID [--log]          # about two minutes
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise, product

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                  # one thread per worker process
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mean_reversion import FIRST, LAST, SETTINGS, TESTS, WINDOW, ranking  # noqa: E402
from pca import LATER, setting  # noqa: E402

from sharpee.features.ou_fit import s_score  # noqa: E402
from sharpee.features.pca_residuals import Factors, monthly_factors, overlap, residuals  # noqa: E402
from sharpee.preprocessing.returns import night_returns, signal_returns, trade_returns  # noqa: E402
from sharpee.preprocessing.universe import choose, coverage, load  # noqa: E402
from sharpee.registry import INDEX_MEMBERS, POINT_IN_TIME, markdown_table, new_run  # noqa: E402

GATE = SETTINGS.gates.factors
FACTORS, STOCKS, WINDOWS = (1, 2, 3, 4, 5, 8, 10), {"100 stocks": 100, "all stocks": 1000}, (252, 504)
PCAS = list(product(FACTORS, STOCKS, WINDOWS))
OURS, PAPERS = "", ", price of the paper"


def title(count: int, stocks: str, days: int, way: str = OURS) -> str:
    return f"{count} factor{'s' * (count > 1)}, {stocks}, {days} days{way}"


def papers_price(signals: pd.DataFrame, trades: pd.DataFrame, nights: pd.DataFrame, fits: dict[pd.Period, Factors],
                 members: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Every day a regression of the last 60 days on the factors, whose constant takes out the trend of each stock.

    Returns the s-scores, and the returns left of the same day, of the trade and of the next night.
    """
    index, companies = signals.index, signals.columns
    tables = [table.to_numpy() for table in (signals, trades, nights)]
    found = [np.full(tables[0].shape, np.nan) for _ in range(4)]
    inside = members.reindex(index=index, columns=companies, fill_value=False).to_numpy()
    slowest, filled = np.exp(-SETTINGS.strategies.ou.min_speed / 252), [np.nan_to_num(table) for table in tables]
    for month, days in pd.Series(range(len(index)), index).groupby(index.to_period("M")):
        if fit := fits.get(month):
            known, weights = companies.isin(fit.loadings.index), fit.weights.reindex(companies, fill_value=0).to_numpy()
            shared = [table @ weights for table in filled]
            for day in days:
                window = slice(day - WINDOW + 1, day + 1)
                design = np.column_stack([np.ones(WINDOW), shared[0][window]])
                slopes = np.linalg.pinv(design) @ np.where(known, tables[0][window], np.nan)
                price = (tables[0][window] - design @ slopes).cumsum(axis=0)
                before, after = price[:-1], price[1:]
                b = ((before - before.mean(axis=0)) * after).sum(axis=0) / before.var(axis=0) / len(before)
                b[~((b > 0) & (b < slowest))] = np.nan
                mean = (after.mean(axis=0) - b * before.mean(axis=0)) / (1 - b)
                usual = np.sqrt((after.var(axis=0, ddof=1) - b**2 * before.var(axis=0, ddof=1)) / (1 - b**2))
                found[0][day] = (np.nanmean(mean[inside[day]]) - mean) / usual                 # today's price is 0
                for place, source, row in ((1, 0, day + 1), (2, 1, day), (3, 2, day + 1)):
                    if row < len(index):
                        left = tables[source][row] - shared[source][row] @ slopes[1:]
                        found[place][row if place == 1 else day] = left
    return tuple(pd.DataFrame(table, index, companies) for table in found)


def judge(place: tuple[int, str, int]) -> dict[str, tuple[dict, pd.DataFrame]]:
    """For both residual prices: the numbers of Gate 3, and by day how well the signal ranks two later returns."""
    signals, trades, nights, chosen, members = judge.market
    count, stocks, days = place
    first, found = FIRST if days == 252 else LATER, {}              # until then, only survivors have 564 days
    fits = monthly_factors(signals, chosen[stocks, days].loc[first - pd.DateOffset(months=3):LAST],
                           setting(factors=count, window=days))     # the first score needs 60 days
    months = [fits[month] for month in pd.period_range(first, LAST, freq="M")]
    steady = np.mean([overlap(*pair) for pair in pairwise(months)])
    left, trade, night = (residuals(table, fits) for table in (signals, trades, nights))
    for way, (score, own, after, over) in {
            OURS: (s_score(left, SETTINGS), left, trade, night.shift(-1)),
            PAPERS: papers_price(signals, trades, nights, fits, members)}.items():
        signal, hundred = -score.fillna(0).where(members).loc[first:LAST], own.where(chosen["100 stocks", days])
        alike, known = (hundred.loc[first:LAST].corrwith(signals["SPY"]).abs(), hundred.loc[first:LAST].notna().sum())
        found[title(*place, way)] = (
            {"overlap": steady, "market": np.average(alike.dropna(), weights=known[alike.notna()])},
            pd.DataFrame({what: ranking(signal, table.loc[first:LAST]) for what, table in
                          (("night", over), ("after", after))}))
    return found


def prepare(*market):
    judge.market = market


def together(by_day: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """The averages with 95% intervals that hold for all settings at once, and how much wider that makes them."""
    days, block, samples = by_day.to_numpy(), TESTS.bootstrap_block_days, TESTS.bootstrap_samples
    size = (samples, -(-len(days) // block), 1)
    starts = np.random.default_rng(TESTS.seeds[0]).integers(0, len(days) - block + 1, size)
    rows = (starts + np.arange(block)).reshape(samples, -1)[:, :len(days)]
    times = np.array([np.bincount(row, minlength=len(days)) for row in rows], dtype=float)
    drawn, average = times @ np.nan_to_num(days) / (times @ np.isfinite(days)), np.nanmean(days, axis=0)
    low, high = np.quantile(drawn, [(1 - TESTS.confidence) / 2, (1 + TESTS.confidence) / 2], axis=0)
    farthest = np.maximum((average - drawn) / (average - low), (drawn - average) / (high - average)).max(axis=1)
    wider = np.quantile(farthest, TESTS.confidence)
    ends = {"average": average, "low": average - wider * (average - low), "high": average + wider * (high - average)}
    return wider, pd.DataFrame(ends, by_day.columns)


def decide(found: dict[str, tuple[dict, pd.DataFrame]]) -> dict:
    """The best setting is the one whose interval begins highest, among those that pass Gate 3."""
    settings = {name: numbers | {"night": by_day["night"].mean()} for name, (numbers, by_day) in found.items()}
    wider, ends = together(pd.DataFrame({name: by_day["after"] for name, (_, by_day) in found.items()}))
    for name, one in settings.items():
        one["after"] = ends.loc[name].tolist()
        one["stable"] = bool(one["overlap"] >= GATE.min_overlap and one["market"] < GATE.max_market_correlation)
    order = sorted(settings, key=lambda name: settings[name]["after"][1], reverse=True)
    best = next(name for name in order if settings[name]["stable"])
    return {"settings": settings, "wider": wider, "order": order, "best": best,
            "passed": bool(settings[best]["after"][1] > SETTINGS.gates.mean_reversion.min_signal)}


def grid(settings: dict, way: str, form) -> str:
    """One number for each PCA setting. Those that pass Gate 3 are bold."""
    def cell(name: str) -> str:
        return f"**{form(settings[name])}**" if settings[name]["stable"] else form(settings[name])
    columns = list(product(STOCKS, WINDOWS))
    return markdown_table(["Factors", *(f"{stocks.capitalize()}, {days} days" for stocks, days in columns)],
                          [[count, *(cell(title(count, *column, way)) for column in columns)] for count in FACTORS])


def report(name: str, found: dict) -> str:
    settings, best, top = found["settings"], found["best"], found["order"][0]

    def words(setting: str) -> str:
        return "{:+.4f}, with an interval from {:+.4f} to {:+.4f}".format(*settings[setting]["after"])
    prices = ", ".join(f"{share:.2%} in {year}" for year, share in found["coverage"].items())
    also = "" if top == best else f"\nWithout Gate 3, {top} would be the best: {words(top)}."
    stable, all_of_them = sum(one["stable"] for one in settings.values()), len(settings)
    nights, alike = ([one[what] for one in settings.values()] for what in ("night", "market"))
    return f"""# Does another setting help?

**{f"Yes: {best}" if found["passed"] else "No"}.** Gate 4 was not passed, because the signal does not rank
the returns after the next open. So {all_of_them} settings were tried, by a
[rule](../docs/specification.md#the-return-after-gate-4) that was fixed before: {len(PCAS)} PCA settings, each with two
ways to make the residual price. {stable} of the {all_of_them} pass Gate 3. The best of these is {best}:
{words(best)}.{also}

Measured on `{name}`, for all index members, from {FIRST:%B %Y} to {LAST:%B %Y}, and with 504 days from
{LATER:%B %Y} on. No profit was calculated. Share of index member-days with a price: {prices}.

## After the next open

This is what we could trade, and what Gate 4 counts: the rank correlation between the signals of a day and the residual
returns from the next open to the one after it. 0 is chance. The settings in bold pass Gate 3. With our residual price:

{grid(settings, OURS, lambda one: f"{one['after'][0]:+.4f}")}

With that of the original paper, which takes out each stock's own trend over the 60 days:

{grid(settings, PAPERS, lambda one: f"{one['after'][0]:+.4f}")}

The best of {all_of_them} looks good by luck alone. So the intervals have to hold for all of them at once, which makes
them {found["wider"]:.2f} times as wide as that of a single setting.

## In the first night

That is over before we can trade. Here the ranking is between {min(nights):+.4f} and {max(nights):+.4f}, depending on
the setting.

## Are the factors stable?

Gate 3 asks for an overlap of at least {GATE.min_overlap} from one month to the next:

{grid(settings, OURS, lambda one: f"{one['overlap']:.3f}")}

It also asks for an average correlation with SPY below {GATE.max_market_correlation:.2f}. Here that is between \
{min(alike):.3f} and {max(alike):.3f}."""


def main():
    name = sys.argv[1]
    market = load(name, INDEX_MEMBERS)
    prices, actions = (part[part["date"] <= LAST] for part in (market.data.prices, market.data.actions))
    tables = [returns(prices, actions).loc[LATER - pd.DateOffset(months=28):]                 # 564 days before
              for returns in (signal_returns, trade_returns, night_returns)]
    chosen = {(stocks, days): choose(prices, POINT_IN_TIME, setting(stocks=STOCKS[stocks], window=days))
              for stocks, days in product(STOCKS, WINDOWS)}
    with ProcessPoolExecutor(8, initializer=prepare, initargs=(*tables, chosen, market.chosen)) as pool:
        found = decide({key: value for part in pool.map(judge, PCAS) for key, value in part.items()})
    years = coverage(prices, SETTINGS).loc[FIRST.year:]
    found["coverage"] = {str(year): round(share, 4) for year, share in years.items()}
    if "--log" not in sys.argv:
        print(report(name, found))
        return
    with new_run("check", model="pca-search", data=market, first=FIRST.date(), last=LAST.date(),
                 seed=TESTS.seeds[0]) as run:
        run.metrics(**found)
        print(run.write_report("pca_search.md", report(name, found)))


if __name__ == "__main__":
    main()
