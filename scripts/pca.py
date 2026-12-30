"""Which PCA setting, and are its factors stable? (3.3 and Gate 3. The specification has the measures and the rule)

    python scripts/pca.py ID [--log]          # about a minute
"""

import sys
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pandas as pd

from sharpee.config import Pca, Settings, load_settings
from sharpee.features.pca_residuals import Factors, monthly_factors, overlap, residuals
from sharpee.preprocessing.returns import signal_returns
from sharpee.preprocessing.universe import choose, coverage, load
from sharpee.registry import INDEX_MEMBERS, POINT_IN_TIME, new_run

SETTINGS = load_settings()
GATE = SETTINGS.gates.factors
FIRST, LATER, LAST = (pd.Timestamp(day) for day in (GATE.first_day, "2018-04-01", GATE.last_day))
START, AGAIN = "5 factors", "252 days"                       # the second is the start again, beside 504 days
CHANGES = {START: {}, "3 factors": {"factors": 3}, "8 factors": {"factors": 8}, "10 factors": {"factors": 10},
           "60 stocks": {"stocks": 60}, "covariance": {"matrix": "covariance"}, "shrinkage": {"shrinkage": True},
           AGAIN: {}, "504 days": {"window": 504}}
LONG = (AGAIN, "504 days")


def setting(stocks: int = 100, **change) -> Settings:
    start = {"window": 252, "factors": 5, "matrix": "correlation", "shrinkage": False}
    return replace(SETTINGS, data=replace(SETTINGS.data, universe_size=stocks), pca=Pca(**start | change))


def compare(returns: pd.DataFrame, chosen: dict[str, pd.DataFrame], members: pd.DataFrame) -> dict[str, dict]:
    """chosen: the stocks in the PCA of each setting, by day and company."""
    fits = {name: monthly_factors(returns, chosen[name], setting(**change)) for name, change in CHANGES.items()}
    left, found = {name: residuals(returns, fit) for name, fit in fits.items()}, {}
    for first, names in ((FIRST, [name for name in CHANGES if name not in LONG]), (LATER, LONG)):
        stocks = chosen[names[0]].loc[first:LAST]
        days, months = stocks.index, stocks.index.to_period("M").unique()
        known = np.logical_and.reduce([left[name].loc[days].notna() for name in names])
        others = members.loc[days] & ~stocks & known
        for name in names:
            of_months = [fits[name][month] for month in months]
            found[name] = measure(returns.loc[days], left[name].loc[days], of_months, stocks, others)
    return found


def measure(returns: pd.DataFrame, left: pd.DataFrame, fits: list[Factors], stocks: pd.DataFrame,
            others: pd.DataFrame) -> dict:
    mine = left.where(stocks)
    days, overlaps = mine.notna().sum(), [overlap(*pair) for pair in pairwise(fits)]
    pairs = mine.corr(min_periods=252).to_numpy()[np.triu_indices(mine.shape[1], 1)]

    def average(by_stock: pd.Series) -> float:
        return np.average(by_stock.dropna(), weights=days[by_stock.notna()])
    return {
        "explained": explained(returns, left, others),
        "explained_inside": explained(returns, left, stocks & left.notna()),
        "overlap": np.mean(overlaps), "lowest_overlap": min(overlaps), "overlaps": np.round(overlaps, 3).tolist(),
        "market": average(mine.corrwith(returns["SPY"]).abs()), "between": np.nanmean(np.abs(pairs)),
        "autocorrelation": average(mine.corrwith(mine.shift())),
        "shares": np.mean([fit.shares[:10] for fit in fits], axis=0).tolist(),
        "behind": np.mean([1 / (fit.vectors**4).sum() for fit in fits], axis=0).tolist(),
        "largest": [largest(fits[-1].vectors[factor]) for factor in fits[-1].vectors]}


def explained(returns: pd.DataFrame, left: pd.DataFrame, who: pd.DataFrame) -> float:
    spread, month = returns.std(), who.index.to_period("M")
    before, after = (((table.where(who) / spread)**2).sum(axis=1).groupby(month).sum() for table in (returns, left))
    return (1 - after / before).mean()


def largest(vector: pd.Series) -> str:
    top = vector[vector.abs().nlargest(6).index]
    return " against ".join(", ".join(top[side].index) for side in (top > 0, top < 0) if side.any())


def decide(found: dict[str, dict]) -> dict:
    """The gains beyond what a change has to bring, in percentage points, and the setting that goes to Gate 3."""
    gains = {}
    for name, change in CHANGES.items():
        against = found[AGAIN if name in LONG else START]
        needed = change["factors"] - 5 if "factors" in change else len(change)
        gains[name] = 100 * (found[name]["explained"] - against["explained"]) - needed
    order = sorted([name for name in gains if name != AGAIN], key=gains.get, reverse=True)[:3]
    good = [name for name in order if found[name]["overlap"] >= GATE.min_overlap
            and found[name]["market"] < GATE.max_market_correlation]
    return {"gains": gains, "order": order, "chosen": [*good, order[-1]][0]}


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(f"| {' | '.join(map(str, line))} |" for line in [head, ["---"] * len(head), *rows])


def comparison(found: dict, names) -> str:
    rows = [[name, f"{r['explained']:.1%}", f"{found['gains'][name]:+.1f}", f"{r['explained_inside']:.1%}",
             f"{r['overlap']:.3f}", f"{r['market']:.3f}", f"{r['between']:.3f}", f"{r['autocorrelation']:+.3f}",
             round(np.mean(r["behind"]))] for name in names for r in [found["settings"][name]]]
    return table(["Setting", "Explained variance", "Gain", "The same for the 100", "Overlap", "With SPY",
                  "Between two stocks", "From day to day", "Stocks behind a factor"], rows)


def plot(title: str, axis: str, *series: str) -> str:
    return "\n    ".join(["```mermaid\nxychart-beta", f'title "{title}"', f"x-axis {axis}", *series]) + "\n```"


def report(name: str, found: dict) -> str:
    chosen, gains, order = found["chosen"], found["gains"], found["order"]
    best, second = found["settings"][chosen], [other for other in order if other != chosen][0]
    prices = ", ".join(f"{share:.2%} in {year}" for year, share in found["coverage"].items())
    sizes = plot("Share of the variance of the 100 stocks, by factor (%)", "[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]",
                 f"bar [{', '.join(f'{100 * share:.1f}' for share in best['shares'])}]")
    low, mark = np.floor(min(*best["overlaps"], GATE.min_overlap) * 20) / 20, [GATE.min_overlap] * len(best["overlaps"])
    steady = plot("Factor overlap with the month before", f"{FIRST.year + 0.4} --> {LAST.year + 1}",
                  f"y-axis {low:.2f} --> 1", f"line {best['overlaps']}", f"line {mark}")
    who = table(["Factor", "Share of the variance", "Stocks behind it", f"Largest weights in {LAST:%B %Y}"],
                [[n + 1, f"{best['shares'][n]:.1%}", round(behind), best["largest"][n]]
                 for n, behind in enumerate(best["behind"])])
    return f"""# Which PCA setting?

**{chosen}.** Its gain is {gains[chosen]:+.1f}, and the next one, {second}, has {gains[second]:+.1f}. The
[rule](../docs/specification.md#choosing-the-pca-setting) was fixed before anything was measured.

Measured on `{name}`, from {FIRST:%B %Y} to {LAST:%B %Y}, always on days after the fit. No profit was calculated.
Share of index member-days with a price: {prices}.

## The comparison

{comparison(found, [other for other in CHANGES if other not in LONG])}

With 504 days, fewer stocks have enough history. So both windows are compared on the same stocks, from {LATER:%B %Y} on:

{comparison(found, LONG)}

- **Explained variance** decides. It counts on index members that were not in the PCA. For the 100 that were in it,
  every factor seems to explain something, even a useless one.
- **Gain** is what a setting explains more than the start, minus what its change has to bring, in percentage points.
- **Overlap** says how much of the factors is the same one month later. 1 is everything.
- **With SPY, between two stocks, from day to day** are average correlations of the residuals. Good factors leave little
  of the first two. The last one decides nothing.

## How dominant the factors are

{sizes}

## Whether they change abruptly

With {chosen}, the overlap is {best["overlap"]:.3f} on average, and {best["lowest_overlap"]:.3f} in the lowest month.
The flat line is the pass mark of Gate 3, which is for the average.

{steady}

## Which stocks dominate them

{who}

100 stocks with the same weight would count as 100."""


def main():
    name = sys.argv[1]
    market = load(name, POINT_IN_TIME)
    prices, actions = (part[part["date"] <= LAST] for part in (market.data.prices, market.data.actions))
    usual, few, long = (choose(prices, POINT_IN_TIME, setting(**CHANGES[n])) for n in (START, "60 stocks", "504 days"))
    chosen = {**dict.fromkeys(CHANGES, usual), "60 stocks": few, **dict.fromkeys(LONG, long)}
    found = {"settings": compare(signal_returns(prices, actions), chosen, choose(prices, INDEX_MEMBERS, SETTINGS))}
    years = coverage(prices, SETTINGS).loc[FIRST.year:]
    found |= decide(found["settings"]) | {"coverage": {str(year): round(share, 4) for year, share in years.items()}}
    if "--log" not in sys.argv:
        print(report(name, found))
        return
    with new_run("check", model="pca", data=market, first=GATE.first_day, last=GATE.last_day) as run:
        run.metrics(**found)
        print(run.write_report("pca.md", report(name, found)))


if __name__ == "__main__":
    main()
